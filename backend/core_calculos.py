"""
core_calculos.py
================
Núcleo de cálculo optimizado, SIN dependencias de Streamlit.
Pensado para reutilizarse tal cual detrás de una API (FastAPI) o en la app actual.

Idea central: en lugar de ajustar un modelo con statsmodels/sklearn por cada día
(y por cada indicador) dentro de un bucle de Python, se construyen TODAS las
ventanas móviles como un tensor de NumPy y se resuelven todas las regresiones
en una sola llamada vectorizada.

Las funciones devuelven las mismas estructuras que las originales, de modo que
el código de presentación (tablas, gráficos, backtest) no necesita cambios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Mismo corte de valores singulares que usa statsmodels (OLS método "pinv").
_RCOND = 1e-15

INDICADORES_V1 = [
    "SMA", "EMA", "RSI", "MACD", "Signal_Line",
    "BB_Upper", "BB_Middle", "BB_Lower", "%K", "%D", "ATR", "Close_shifted",
]


# ---------------------------------------------------------------------------
# 1. INDICADORES TECNICOS (idéntico al original: ya estaba vectorizado en pandas)
# ---------------------------------------------------------------------------
def calcular_indicadores(df, p_sma=50, p_ema=50, p_rsi=14):
    df = df.copy()

    df["Previous_Close"] = df["Close"].shift(1)
    df["Close_shifted"] = df["Close"].shift(1)
    df["Open_shifted"] = df["Open"].shift(1)
    df["High_shifted"] = df["High"].shift(1)
    df["Low_shifted"] = df["Low"].shift(1)

    close = df["Close_shifted"]
    high = df["High_shifted"]
    low = df["Low_shifted"]

    df["SMA"] = close.rolling(window=p_sma, min_periods=p_sma).mean()
    df["EMA"] = close.ewm(span=p_ema, min_periods=p_ema, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / p_rsi, min_periods=p_rsi, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / p_rsi, min_periods=p_rsi, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    df["RSI"] = rsi

    ema12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal_Line"] = df["MACD"].ewm(span=9, min_periods=9, adjust=False).mean()

    bb_middle = close.rolling(window=20, min_periods=20).mean()
    bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    df["BB_Middle"] = bb_middle
    df["BB_Upper"] = bb_middle + 2 * bb_std
    df["BB_Lower"] = bb_middle - 2 * bb_std

    lowest_low = low.rolling(window=14, min_periods=14).min()
    highest_high = high.rolling(window=14, min_periods=14).max()
    rango = highest_high - lowest_low
    raw_k = 100 * (close - lowest_low) / rango
    raw_k = raw_k.mask(rango == 0, 0)
    df["%K"] = raw_k.rolling(window=3, min_periods=3).mean()
    df["%D"] = df["%K"].rolling(window=3, min_periods=3).mean()

    previous_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    return df


# ---------------------------------------------------------------------------
# 2. OLS RODANTE VECTORIZADO  (reemplaza a ejecutar_modelos / ejecutar_modelos_simple)
# ---------------------------------------------------------------------------
def ols_rodante(df, indicadores, window_size, regresor_fijo="Previous_Close"):
    """
    Para cada día i >= window_size y cada indicador j ajusta
        Close ~ const + indicador_j + Previous_Close
    usando solo las `window_size` filas anteriores, y predice el día i.

    Resuelve todas las regresiones a la vez con una pseudo-inversa por lotes
    (misma técnica numérica que statsmodels), así que el resultado coincide con
    el de sm.OLS fila por fila, también cuando las columnas son colineales
    (p. ej. Close_shifted == Previous_Close).

    Devuelve el mismo dict que ejecutar_modelos:
        {ind: {"predictions", "actual", "daily_mae", "dates"}}
    """
    n = len(df)
    nw = n - window_size                      # nº de predicciones
    if nw <= 0:
        return {ind: {"predictions": [], "actual": [], "daily_mae": [], "dates": []}
                for ind in indicadores}

    y = df["Close"].to_numpy(dtype=float)
    fijo = df[regresor_fijo].to_numpy(dtype=float)
    ind_mat = df[list(indicadores)].to_numpy(dtype=float)           # (n, k)

    # Matriz de diseño por indicador: (k, n, 3) = [1, indicador, Previous_Close]
    k = len(indicadores)
    X = np.empty((k, n, 3))
    X[:, :, 0] = 1.0
    X[:, :, 1] = ind_mat.T
    X[:, :, 2] = fijo

    # Ventanas de entrenamiento: filas [s, s+w) para s = 0..nw-1  -> (k, nw, w, 3)
    Xw = sliding_window_view(X, window_size, axis=1)[:, :nw]        # (k, nw, 3, w)
    Xw = Xw.transpose(0, 1, 3, 2)                                   # (k, nw, w, 3)
    yw = sliding_window_view(y, window_size)[:nw]                   # (nw, w)

    beta = np.linalg.pinv(Xw, rcond=_RCOND) @ yw[None, :, :, None]  # (k, nw, 3, 1)
    X_test = X[:, window_size:, :]                                  # (k, nw, 3)
    pred = np.einsum("kij,kij->ki", X_test, beta[..., 0])           # (k, nw)

    actual = y[window_size:]
    fechas = list(df.index[window_size:])

    # Misma política que el original: se descartan filas con datos/predicción no finitos.
    ventana_ok = np.isfinite(Xw).all(axis=(2, 3)) & np.isfinite(yw).all(axis=1)[None, :]
    ok_all = ventana_ok & np.isfinite(pred)

    resultados = {}
    for j, ind in enumerate(indicadores):
        ok = ok_all[j]
        p = pred[j][ok]
        a = actual[ok]
        resultados[ind] = {
            "predictions": p.tolist(),
            "actual": a.tolist(),
            "daily_mae": np.abs(a - p).tolist(),
            "dates": [f for f, o in zip(fechas, ok) if o],
        }
    return resultados


def ejecutar_modelos(df, window_size, indicadores=None):
    """Drop-in de ejecutar_modelos(df, window_size) -> (indicadores, resultados)."""
    indicadores = list(indicadores or INDICADORES_V1)
    indicadores = [i for i in indicadores if i in df.columns]
    return indicadores, ols_rodante(df, indicadores, window_size)


def _mae(res):
    a = np.asarray(res["actual"])
    p = np.asarray(res["predictions"])
    return float(np.abs(a - p).mean()) if len(a) else float("inf")


# ---------------------------------------------------------------------------
# 3. OPTIMIZACION DE PARAMETROS
# ---------------------------------------------------------------------------
def optimizar_parametros_legacy(datos_raw, window_size,
                                sma_vals=(20, 30, 50, 100),
                                ema_vals=(20, 30, 50, 100),
                                rsi_vals=(9, 14, 21)):
    """
    Misma lógica que la original (grilla completa 4x4x3 evaluando el modelo SMA),
    pero con el OLS vectorizado. Devuelve EXACTAMENTE los mismos parámetros.
    """
    mejores = {"SMA": 50, "EMA": 50, "RSI": 14}
    mejor_mae = float("inf")
    for p_sma in sma_vals:
        for p_ema in ema_vals:
            for p_rsi in rsi_vals:
                df_t = calcular_indicadores(datos_raw, p_sma, p_ema, p_rsi)
                if len(df_t) <= window_size:
                    continue
                res = ols_rodante(df_t, ["SMA"], window_size)["SMA"]
                if not res["predictions"]:
                    continue
                m = _mae(res)
                if m < mejor_mae:
                    mejor_mae = m
                    mejores = {"SMA": p_sma, "EMA": p_ema, "RSI": p_rsi}
    return mejores


def optimizar_parametros(datos_raw, window_size,
                         sma_vals=(20, 30, 50, 100),
                         ema_vals=(20, 30, 50, 100),
                         rsi_vals=(9, 14, 21)):
    """
    Versión corregida: cada periodo se evalúa con el modelo que realmente lo usa
    (SMA con el modelo SMA, EMA con el EMA, RSI con el RSI) y todos sobre la MISMA
    muestra de días, de modo que los MAE son comparables.

    Son 4 + 4 + 3 = 11 evaluaciones en lugar de 48, y ya no hay empates arbitrarios.
    """
    # Muestra común: la que queda con el mayor warm-up de todas las candidatas.
    base = calcular_indicadores(datos_raw, max(sma_vals), max(ema_vals), max(rsi_vals))
    idx_comun = base.index
    if len(idx_comun) <= window_size:
        return {"SMA": 50, "EMA": 50, "RSI": 14}

    def mejor_periodo(col, valores, armar_kwargs):
        mejor_p, mejor_m = None, float("inf")
        for p in valores:
            df_p = calcular_indicadores(datos_raw, **armar_kwargs(p)).loc[idx_comun]
            res = ols_rodante(df_p, [col], window_size)[col]
            if not res["predictions"]:
                continue
            m = _mae(res)
            if m < mejor_m:
                mejor_p, mejor_m = p, m
        return mejor_p

    sma = mejor_periodo("SMA", sma_vals, lambda p: dict(p_sma=p))
    ema = mejor_periodo("EMA", ema_vals, lambda p: dict(p_ema=p))
    rsi = mejor_periodo("RSI", rsi_vals, lambda p: dict(p_rsi=p))
    return {"SMA": sma or 50, "EMA": ema or 50, "RSI": rsi or 14}


# ---------------------------------------------------------------------------
# 4. RIDGE RODANTE EN FORMA CERRADA  (main_version_2)
# ---------------------------------------------------------------------------
FEATURES_V2 = [
    "SMA", "EMA", "RSI", "MACD", "Signal_Line",
    "BB_Upper", "BB_Middle", "BB_Lower", "%K", "%D", "ATR", "Previous_Close",
]


def ridge_rodante(df, window_size, alpha, features=None):
    """
    Equivalente a StandardScaler + sklearn.Ridge(alpha) reajustado en cada ventana,
    pero resuelto en lote con la fórmula cerrada (ZᵀZ + αI)β = Zᵀ(y - ȳ).
    Devuelve el dict de ejecutar_modelo_multivariado.
    """
    features = [f for f in (features or FEATURES_V2) if f in df.columns]
    n = len(df)
    nw = n - window_size
    if nw <= 0:
        return {"dates": [], "predictions": [], "actual": [], "daily_mae": []}

    X = df[features].to_numpy(dtype=float)               # (n, p)
    y = df["Close"].to_numpy(dtype=float)
    p = X.shape[1]

    Xw = sliding_window_view(X, window_size, axis=0)[:nw].transpose(0, 2, 1)  # (nw, w, p)
    yw = sliding_window_view(y, window_size)[:nw]                              # (nw, w)

    mu = Xw.mean(axis=1, keepdims=True)
    sd = Xw.std(axis=1, keepdims=True)                   # ddof=0, igual que StandardScaler
    sd = np.where(sd == 0, 1.0, sd)                      # StandardScaler: varianza 0 -> escala 1
    Z = (Xw - mu) / sd
    ym = yw.mean(axis=1, keepdims=True)
    yc = yw - ym

    A = np.einsum("nwi,nwj->nij", Z, Z) + alpha * np.eye(p)
    b = np.einsum("nwi,nw->ni", Z, yc)
    beta = np.linalg.solve(A, b[..., None])[..., 0]      # (nw, p)

    z_test = (X[window_size:] - mu[:, 0, :]) / sd[:, 0, :]
    pred = ym[:, 0] + np.einsum("ni,ni->n", z_test, beta)

    actual = y[window_size:]
    ok = np.isfinite(pred)
    return {
        "dates": [f for f, o in zip(df.index[window_size:], ok) if o],
        "predictions": pred[ok].tolist(),
        "actual": actual[ok].tolist(),
        "daily_mae": np.abs(actual[ok] - pred[ok]).tolist(),
    }


# ---------------------------------------------------------------------------
# 5. BACKTEST CON SL / TP (main_version_2) SIN pandas dentro del bucle
# ---------------------------------------------------------------------------
def ejecutar_backtest_sl_tp(df, resultados, sl_mult, tp_mult, comision,
                            capital_inicial=10000.0):
    """Misma lógica que la original; el bucle trabaja sobre arrays de NumPy."""
    fechas = resultados["dates"]
    if not fechas:
        return pd.DataFrame(), {}

    bt_df = pd.DataFrame({
        "Date": fechas,
        "Prediction": resultados["predictions"],
        "Actual": resultados["actual"],
    }).set_index("Date")
    bt_df = bt_df.join(df[["Open", "High", "Low", "Close", "ATR"]], how="inner")
    bt_df["Signal"] = np.where(bt_df["Prediction"] > bt_df["Close"].shift(1), 1, 0)

    O = bt_df["Open"].to_numpy(); H = bt_df["High"].to_numpy()
    L = bt_df["Low"].to_numpy();  C = bt_df["Close"].to_numpy()
    ATR = bt_df["ATR"].to_numpy(); SIG = bt_df["Signal"].to_numpy()

    cash, shares, in_pos = capital_inicial, 0.0, False
    sl_price = tp_price = 0.0
    valores = np.empty(len(bt_df) - 1)

    for i in range(1, len(bt_df)):
        atr, signal = ATR[i - 1], SIG[i - 1]
        if not in_pos and signal == 1:
            entry = O[i] * (1 + comision)
            shares = cash / entry
            cash = 0.0
            in_pos = True
            sl_price = entry - sl_mult * atr
            tp_price = entry + tp_mult * atr
        elif in_pos:
            exit_price = None
            if L[i] <= sl_price:
                exit_price = sl_price * (1 - comision)
            elif H[i] >= tp_price:
                exit_price = tp_price * (1 - comision)
            elif signal == 0:
                exit_price = O[i] * (1 - comision)
            if exit_price is not None:
                cash = shares * exit_price
                shares = 0.0
                in_pos = False
        valores[i - 1] = shares * C[i] if in_pos else cash

    bt_res = pd.DataFrame(
        {"Portfolio_Value": valores, "Close": C[1:]}, index=bt_df.index[1:]
    )
    bt_res.index.name = "Date"
    if bt_res.empty:
        return pd.DataFrame(), {}

    bt_res["Buy_Hold_Equity"] = capital_inicial * (bt_res["Close"] / bt_res["Close"].iloc[0])
    retorno_strat = bt_res["Portfolio_Value"].iloc[-1] / capital_inicial - 1
    retorno_bh = bt_res["Buy_Hold_Equity"].iloc[-1] / capital_inicial - 1
    rets = bt_res["Portfolio_Value"].pct_change().dropna()
    vol = rets.std() * np.sqrt(252)
    sharpe = (rets.mean() * 252) / vol if vol > 0 else 0.0
    rolling_max = bt_res["Portfolio_Value"].cummax()
    max_dd = ((bt_res["Portfolio_Value"] - rolling_max) / rolling_max).min()

    return bt_res, {
        "Retorno Estrategia": retorno_strat,
        "Retorno Buy & Hold": retorno_bh,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_dd,
    }
