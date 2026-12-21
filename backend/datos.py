"""
datos.py — Descarga de datos de mercado (reemplaza a descargar_datos de Streamlit).

Misma lógica que tus scripts, con un caché en memoria con TTL en lugar de st.cache_data.
Con DEMO_DATA=1 genera precios sintéticos (útil para probar sin internet).
"""
from __future__ import annotations

import os
import threading
import time
import zlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

COLUMNAS = ["Open", "High", "Low", "Close", "Volume"]
TTL_SEGUNDOS = int(os.getenv("CACHE_TTL", "900"))
MAX_ENTRADAS = 64
DEMO = os.getenv("DEMO_DATA", "0") == "1"

_cache: dict[tuple, tuple[float, pd.DataFrame]] = {}
_lock = threading.Lock()


class SinDatos(ValueError):
    """El ticker o el rango de fechas no devolvió datos."""


class ErrorProveedor(RuntimeError):
    """Falló la descarga con el proveedor (red, límite de peticiones, etc.)."""


def _sinteticos(ticker: str, inicio: date, fin: date) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    idx = pd.bdate_range(inicio, fin)
    n = len(idx)
    if n == 0:
        return pd.DataFrame()
    close = 20 * np.exp(np.cumsum(rng.normal(0.0012, 0.028, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    vol = rng.integers(1_000_000, 10_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx
    )


def _descargar(ticker: str, inicio: date, fin: date) -> pd.DataFrame:
    if DEMO:
        return _sinteticos(ticker, inicio, fin)

    import yfinance as yf  # import perezoso: no hace falta en modo demo

    try:
        # En yfinance la fecha final es exclusiva.
        df = yf.download(
            ticker,
            start=inicio,
            end=fin + timedelta(days=1),
            auto_adjust=False,
            progress=False,
        )
    except Exception as e:  # red, rate limit, etc.
        raise ErrorProveedor(f"No se pudo descargar {ticker}: {e}") from e
    return df


def descargar_datos(ticker: str, inicio: date, fin: date) -> pd.DataFrame:
    clave = (ticker, inicio, fin, DEMO)
    ahora = time.time()

    with _lock:
        hit = _cache.get(clave)
        if hit and ahora - hit[0] < TTL_SEGUNDOS:
            return hit[1].copy()

    df = _descargar(ticker, inicio, fin)
    if df is None or df.empty:
        raise SinDatos(
            "No se encontraron datos. Comprueba el ticker y las fechas seleccionadas."
        )

    # Compatibilidad con columnas MultiIndex de yfinance.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    faltantes = [c for c in COLUMNAS if c not in df.columns]
    if faltantes:
        raise ErrorProveedor(f"Faltan columnas necesarias: {faltantes}")

    df = df[COLUMNAS].copy()
    for c in COLUMNAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=COLUMNAS)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if df.empty:
        raise SinDatos("Los datos descargados no contienen sesiones válidas.")

    with _lock:
        if len(_cache) >= MAX_ENTRADAS:
            _cache.pop(min(_cache, key=lambda k: _cache[k][0]))
        _cache[clave] = (ahora, df)
    return df.copy()
