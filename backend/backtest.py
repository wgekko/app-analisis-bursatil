"""
backtest.py — Backtest de la v1 (estrategia long/flat según la predicción del OLS).
Lógica idéntica a ejecutar_backtest de main_version_1.py. (El backtest con SL/TP de la
v2 está en core_calculos.ejecutar_backtest_sl_tp.)
"""
import numpy as np
import pandas as pd


def ejecutar_backtest_v1(df_base, resultados_mejor, capital_inicial=10000.0):
    """
    - Predicción de cierre > cierre anterior -> posición larga (1)
    - Predicción <= cierre anterior          -> liquidez (0)
    """
    fechas = resultados_mejor["dates"]
    if not fechas:
        return pd.DataFrame(), {}

    bt_df = pd.DataFrame({
        "Date": fechas,
        "Prediction": resultados_mejor["predictions"],
        "Actual": resultados_mejor["actual"],
    }).set_index("Date")

    bt_df = bt_df.join(df_base[["Close"]], how="inner")
    bt_df["Market_Return"] = bt_df["Close"].pct_change()
    bt_df["Signal"] = np.where(bt_df["Prediction"] > bt_df["Close"].shift(1), 1, 0)
    bt_df["Strategy_Return"] = bt_df["Signal"].shift(1) * bt_df["Market_Return"]
    bt_df = bt_df.dropna()
    if bt_df.empty:
        return pd.DataFrame(), {}

    bt_df["Buy_Hold_Equity"] = capital_inicial * (1 + bt_df["Market_Return"]).cumprod()
    bt_df["Strategy_Equity"] = capital_inicial * (1 + bt_df["Strategy_Return"]).cumprod()

    retorno_strat = bt_df["Strategy_Equity"].iloc[-1] / capital_inicial - 1
    retorno_bh = bt_df["Buy_Hold_Equity"].iloc[-1] / capital_inicial - 1

    vol = bt_df["Strategy_Return"].std() * np.sqrt(252)
    sharpe = (bt_df["Strategy_Return"].mean() * 252) / vol if vol > 0 else 0.0

    rolling_max = bt_df["Strategy_Equity"].cummax()
    max_dd = ((bt_df["Strategy_Equity"] - rolling_max) / rolling_max).min()

    trades = bt_df["Strategy_Return"][bt_df["Strategy_Return"] != 0]
    win_rate = (trades > 0).mean() if len(trades) > 0 else 0.0

    return bt_df, {
        "Retorno Estrategia": retorno_strat,
        "Retorno Buy & Hold": retorno_bh,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_dd,
        "Win Rate": win_rate,
        "Operaciones Realizadas": len(trades),
    }
