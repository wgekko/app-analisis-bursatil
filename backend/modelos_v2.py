"""
modelos_v2.py — Modelos multivariados de main_version_2.py (Ridge / Lasso / ElasticNet).

- Ridge:        forma cerrada por lotes (core_calculos.ridge_rodante), igual a sklearn.
- Lasso/ENet:   no tienen fórmula cerrada; se siguen ajustando con sklearn pero sobre
                arrays de NumPy (sin pandas dentro del bucle).
- Validación cruzada temporal y búsqueda de periodos: misma lógica que el original.
"""
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

import core_calculos as C

FEATURES = C.FEATURES_V2


def _features(df):
    return [f for f in FEATURES if f in df.columns]


def _crear_modelo(tipo, alpha):
    if tipo == "Ridge":
        return Ridge(alpha=alpha)
    if tipo == "Lasso":
        return Lasso(alpha=alpha)
    return ElasticNet(alpha=alpha, l1_ratio=0.5)


# ---------------------------------------------------------------------------
# Validación cruzada temporal (igual que el original)
# ---------------------------------------------------------------------------
def evaluar_timeseries_split(df, modelo_tipo, alpha_val, window_size):
    features = _features(df)
    X = df[features].astype(float)
    y = df["Close"].astype(float)

    tscv = TimeSeriesSplit(n_splits=3)
    maes, mses = [], []
    scaler = StandardScaler()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for train_index, test_index in tscv.split(X):
            if len(train_index) < window_size:
                continue
            X_tr, X_te = X.iloc[train_index], X.iloc[test_index]
            y_tr, y_te = y.iloc[train_index], y.iloc[test_index]

            X_tr_sc = scaler.fit_transform(X_tr)
            X_te_sc = scaler.transform(X_te)

            m = _crear_modelo(modelo_tipo, alpha_val)
            m.fit(X_tr_sc, y_tr)
            preds = m.predict(X_te_sc)

            maes.append(mean_absolute_error(y_te, preds))
            mses.append(mean_squared_error(y_te, preds))

    return (float(np.mean(maes)) if maes else 0.0), (float(np.mean(mses)) if mses else 0.0)


# ---------------------------------------------------------------------------
# Búsqueda de periodos SMA/EMA/RSI (igual que el original, grilla 3x3x3)
# ---------------------------------------------------------------------------
def optimizar_parametros_indicadores(datos_raw, window_size, modelo_tipo, alpha_val):
    mejores = {"SMA": 50, "EMA": 50, "RSI": 14}
    mejor_mae = float("inf")

    for p_sma in (20, 50, 100):
        for p_ema in (20, 50, 100):
            for p_rsi in (9, 14, 21):
                try:
                    df_t = C.calcular_indicadores(datos_raw, p_sma, p_ema, p_rsi)
                    if len(df_t) <= window_size:
                        continue
                    mae_cv, _ = evaluar_timeseries_split(df_t, modelo_tipo, alpha_val, window_size)
                    if 0 < mae_cv < mejor_mae:
                        mejor_mae = mae_cv
                        mejores = {"SMA": p_sma, "EMA": p_ema, "RSI": p_rsi}
                except Exception:
                    continue
    return mejores


# ---------------------------------------------------------------------------
# Modelo rodante
# ---------------------------------------------------------------------------
def _rolling_sklearn(df, window_size, modelo_tipo, alpha_val):
    """StandardScaler + Lasso/ElasticNet reajustados en cada ventana, sobre NumPy."""
    features = _features(df)
    X = df[features].to_numpy(dtype=float)
    y = df["Close"].to_numpy(dtype=float)
    n = len(df)
    fechas = df.index

    preds, actuals, dates = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(window_size, n):
            Xtr = X[i - window_size:i]
            ytr = y[i - window_size:i]
            if not (np.isfinite(Xtr).all() and np.isfinite(ytr).all()):
                continue
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0)
            sd[sd == 0] = 1.0                      # igual que StandardScaler
            modelo = _crear_modelo(modelo_tipo, alpha_val)
            try:
                modelo.fit((Xtr - mu) / sd, ytr)
                p = float(modelo.predict(((X[i] - mu) / sd).reshape(1, -1))[0])
            except Exception:
                continue
            if not np.isfinite(p):
                continue
            preds.append(p)
            actuals.append(float(y[i]))
            dates.append(fechas[i])

    a, p_ = np.asarray(actuals), np.asarray(preds)
    return {
        "dates": dates,
        "predictions": preds,
        "actual": actuals,
        "daily_mae": np.abs(a - p_).tolist(),
    }


def ejecutar_modelo_multivariado(df, window_size, modelo_tipo, alpha_val):
    if modelo_tipo == "Ridge":
        return C.ridge_rodante(df, window_size, alpha_val)
    return _rolling_sklearn(df, window_size, modelo_tipo, alpha_val)
