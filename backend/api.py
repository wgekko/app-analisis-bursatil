"""
api.py — API FastAPI que hace todo el cálculo. Solo escucha en localhost:
el servidor Bun es lo único expuesto y reenvía /api/* hacia aquí.

Endpoints
    GET  /api/health
    POST /api/analisis        -> v1: OLS por indicador + backtest long/flat
    POST /api/multivariado    -> v2: Ridge/Lasso/ElasticNet + backtest con SL/TP (ATR)
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from sklearn.metrics import mean_absolute_error, mean_squared_error

import backtest
import core_calculos as C
import datos
import modelos_v2

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_CONCURRENTES = int(os.getenv("MAX_CONCURRENTES", "2"))
MAX_ANIOS = int(os.getenv("MAX_ANIOS", "10"))
PARAMS_DEFECTO = {"SMA": 50, "EMA": 50, "RSI": 14}

app = FastAPI(
    title="Análisis bursátil",
    docs_url="/api/docs" if os.getenv("EXPOSE_DOCS") == "1" else None,
    redoc_url=None,
    openapi_url="/api/openapi.json" if os.getenv("EXPOSE_DOCS") == "1" else None,
)

_sem = threading.BoundedSemaphore(MAX_CONCURRENTES)


@contextmanager
def _turno():
    """Limita los análisis simultáneos para que no se acaparen CPU/RAM."""
    if not _sem.acquire(timeout=30):
        raise HTTPException(503, "Servidor ocupado. Intenta de nuevo en unos segundos.")
    try:
        yield
    finally:
        _sem.release()


# ---------------------------------------------------------------------------
# Esquemas de entrada
# ---------------------------------------------------------------------------
class Base(BaseModel):
    ticker: str = Field("NVDA", min_length=1, max_length=15)
    fecha_inicio: date = date(2022, 10, 25)
    fecha_fin: date = Field(default_factory=date.today)
    window_size: int = Field(30, ge=20, le=120)
    optimizar: bool = True

    @field_validator("ticker")
    @classmethod
    def _ticker(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", v):
            raise ValueError("Ticker inválido (solo letras, números y . - ^ =).")
        return v

    @model_validator(mode="after")
    def _fechas(self):
        if self.fecha_inicio >= self.fecha_fin:
            raise ValueError("La fecha de inicio debe ser anterior a la fecha de fin.")
        if (self.fecha_fin - self.fecha_inicio).days > 365 * MAX_ANIOS:
            raise ValueError(f"El rango máximo es de {MAX_ANIOS} años.")
        return self


class AnalisisReq(Base):
    window_size: int = Field(30, ge=20, le=120)
    # "indicador": cada periodo se evalúa con su propio modelo (recomendado).
    # "grilla":    grilla completa original de main_version_1 (mismos resultados que antes).
    metodo_optimizacion: Literal["indicador", "grilla"] = "indicador"


class MultivariadoReq(Base):
    window_size: int = Field(40, ge=20, le=120)
    modelo_tipo: Literal["Ridge", "Lasso", "ElasticNet"] = "Ridge"
    alpha: float = Field(1.0, ge=0.01, le=10.0)
    comision_pct: float = Field(0.1, ge=0.0, le=0.5)
    sl_mult: float = Field(2.0, ge=1.0, le=5.0)
    tp_mult: float = Field(3.0, ge=1.0, le=8.0)


# ---------------------------------------------------------------------------
# Utilidades de serialización (JSON no admite NaN)
# ---------------------------------------------------------------------------
def _n(x, dec=6):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, dec) if np.isfinite(x) else None


def _serie(valores, dec=4):
    a = np.asarray(valores, dtype=float)
    return [round(float(v), dec) if np.isfinite(v) else None for v in a]


def _fechas(idx):
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in idx]


def _precio(df, params):
    return {
        "fechas": _fechas(df.index),
        "close": _serie(df["Close"]),
        "sma": _serie(df["SMA"]),
        "ema": _serie(df["EMA"]),
        "bb_upper": _serie(df["BB_Upper"]),
        "bb_lower": _serie(df["BB_Lower"]),
        "macd": _serie(df["MACD"], 5),
        "signal": _serie(df["Signal_Line"], 5),
        "periodos": params,
    }


def _tabla(df):
    cols = ["Open", "High", "Low", "Close", "Volume"] + [
        c for c in df.columns if c not in ("Open", "High", "Low", "Close", "Volume")
    ]
    sub = df[cols].iloc[::-1]
    return {
        "columnas": ["Fecha"] + cols,
        "filas": [
            [f] + [_n(v, 4) for v in fila]
            for f, fila in zip(_fechas(sub.index), sub.to_numpy(dtype=float))
        ],
    }


def _cargar(req: Base) -> pd.DataFrame:
    try:
        return datos.descargar_datos(req.ticker, req.fecha_inicio, req.fecha_fin)
    except datos.SinDatos as e:
        raise HTTPException(404, str(e))
    except datos.ErrorProveedor as e:
        log.warning("Proveedor de datos: %s", e)
        raise HTTPException(502, str(e))


def _indicadores(datos_raw, params, window):
    df = C.calcular_indicadores(datos_raw, params["SMA"], params["EMA"], params["RSI"])
    if len(df) <= window:
        raise HTTPException(
            422,
            "Muy pocos datos para la ventana seleccionada. Amplía el rango de fechas o reduce la ventana.",
        )
    return df


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "demo": datos.DEMO}


@app.post("/api/analisis")
def analisis(req: AnalisisReq):
    with _turno():
        t0 = time.perf_counter()
        try:
            datos_raw = _cargar(req)

            if not req.optimizar:
                params = dict(PARAMS_DEFECTO)
            elif req.metodo_optimizacion == "grilla":
                params = C.optimizar_parametros_legacy(datos_raw, req.window_size)
            else:
                params = C.optimizar_parametros(datos_raw, req.window_size)

            df = _indicadores(datos_raw, params, req.window_size)
            indicadores, resultados = C.ejecutar_modelos(df, req.window_size)

            filas = []
            for ind in indicadores:
                r = resultados[ind]
                if not r["actual"]:
                    continue
                filas.append({
                    "indicador": ind,
                    "mae": _n(mean_absolute_error(r["actual"], r["predictions"])),
                    "mse": _n(mean_squared_error(r["actual"], r["predictions"])),
                    "predicciones": len(r["actual"]),
                })
            if not filas:
                raise HTTPException(422, "No se generaron predicciones. Revisa los datos y la ventana.")
            filas.sort(key=lambda f: f["mae"])
            mejor = filas[0]["indicador"]

            bt_df, m = backtest.ejecutar_backtest_v1(df, resultados[mejor])
            if bt_df.empty:
                raise HTTPException(422, "No se pudo simular el backtest con estos datos.")

            return {
                "ticker": req.ticker,
                "sesiones": len(df),
                "window_size": req.window_size,
                "params": params,
                "optimizado": req.optimizar,
                "mejor_indicador": mejor,
                "precision": filas,
                "metricas": {
                    "retorno_estrategia": _n(m["Retorno Estrategia"]),
                    "retorno_bh": _n(m["Retorno Buy & Hold"]),
                    "sharpe": _n(m["Sharpe Ratio"]),
                    "max_drawdown": _n(m["Maximum Drawdown"]),
                    "win_rate": _n(m["Win Rate"]),
                    "operaciones": int(m["Operaciones Realizadas"]),
                },
                "curva": {
                    "fechas": _fechas(bt_df.index),
                    "estrategia": _serie(bt_df["Strategy_Equity"], 2),
                    "buy_hold": _serie(bt_df["Buy_Hold_Equity"], 2),
                },
                "precio": _precio(df, params),
                "tabla": _tabla(df),
                "segundos": round(time.perf_counter() - t0, 2),
            }
        except HTTPException:
            raise
        except Exception:
            log.exception("Error en /api/analisis")
            raise HTTPException(500, "Error interno durante el análisis.")


@app.post("/api/multivariado")
def multivariado(req: MultivariadoReq):
    with _turno():
        t0 = time.perf_counter()
        try:
            datos_raw = _cargar(req)

            if req.optimizar:
                params = modelos_v2.optimizar_parametros_indicadores(
                    datos_raw, req.window_size, req.modelo_tipo, req.alpha
                )
            else:
                params = dict(PARAMS_DEFECTO)

            df = _indicadores(datos_raw, params, req.window_size)
            mae_cv, mse_cv = modelos_v2.evaluar_timeseries_split(
                df, req.modelo_tipo, req.alpha, req.window_size
            )
            res = modelos_v2.ejecutar_modelo_multivariado(
                df, req.window_size, req.modelo_tipo, req.alpha
            )
            if not res["predictions"]:
                raise HTTPException(422, "El modelo no generó predicciones válidas.")

            bt_res, m = C.ejecutar_backtest_sl_tp(
                df, res, req.sl_mult, req.tp_mult, req.comision_pct / 100.0
            )
            if bt_res.empty:
                raise HTTPException(422, "No se pudo simular el backtest con estos datos.")

            return {
                "ticker": req.ticker,
                "sesiones": len(df),
                "window_size": req.window_size,
                "modelo_tipo": req.modelo_tipo,
                "params": params,
                "optimizado": req.optimizar,
                "mae_cv": _n(mae_cv),
                "mse_cv": _n(mse_cv),
                "metricas": {
                    "retorno_estrategia": _n(m["Retorno Estrategia"]),
                    "retorno_bh": _n(m["Retorno Buy & Hold"]),
                    "sharpe": _n(m["Sharpe Ratio"]),
                    "max_drawdown": _n(m["Maximum Drawdown"]),
                },
                "curva": {
                    "fechas": _fechas(bt_res.index),
                    "estrategia": _serie(bt_res["Portfolio_Value"], 2),
                    "buy_hold": _serie(bt_res["Buy_Hold_Equity"], 2),
                },
                "errores": {"fechas": _fechas(res["dates"]), "valores": _serie(res["daily_mae"])},
                "precio": _precio(df, params),
                "tabla": _tabla(df),
                "segundos": round(time.perf_counter() - t0, 2),
            }
        except HTTPException:
            raise
        except Exception:
            log.exception("Error en /api/multivariado")
            raise HTTPException(500, "Error interno durante el análisis.")
