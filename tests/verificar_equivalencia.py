"""
verificar_equivalencia.py
Compara core_calculos.py contra las funciones ORIGINALES de tus scripts
(las extrae tal cual del archivo con ast, sin ejecutar Streamlit).

Uso:
    python tests/verificar_equivalencia.py --v1 ruta/main_version_1.py --v2 ruta/main_version_2.py
    python tests/verificar_equivalencia.py --v1 ... --v2 ... --rapido   # omite la grilla original (~35 s)

Requiere: pip install -r backend/requirements-dev.txt

Usa datos sintéticos (no necesita internet). Para usar datos reales cambia `datos_sinteticos`
por tu descarga de yfinance.
"""
import argparse, ast, sys, time, types, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import core_calculos as C


def cargar(path, nombres):
    tree = ast.parse(open(path, encoding="utf-8").read())
    ns = dict(np=np, pd=pd, sm=sm, Ridge=Ridge, Lasso=Lasso, ElasticNet=ElasticNet,
              StandardScaler=StandardScaler, TimeSeriesSplit=TimeSeriesSplit,
              mean_absolute_error=mean_absolute_error, mean_squared_error=mean_squared_error)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in nombres:
            node.decorator_list = []
            exec(compile(ast.Module([node], []), path, "exec"), ns)
    return types.SimpleNamespace(**{n: ns[n] for n in nombres})


def datos_sinteticos(n=1000, seed=7):
    rng = np.random.default_rng(seed)
    close = 15 * np.exp(np.cumsum(rng.normal(0.0012, 0.03, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1e6, 1e7, n).astype(float)},
                        index=pd.bdate_range("2022-10-25", periods=n))


def cronometrar(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="main_version_1.py")
    ap.add_argument("--v2", default="main_version_2.py")
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()

    V1 = cargar(args.v1, ["calcular_indicadores", "optimizar_parametros", "ejecutar_modelos"])
    V2 = cargar(args.v2, ["calcular_indicadores", "ejecutar_modelo_multivariado", "ejecutar_backtest"])
    datos, w = datos_sinteticos(), 30

    print("== v1: OLS rodante (12 indicadores) ==")
    dfo = V1.calcular_indicadores(datos, 50, 50, 14)
    df = C.calcular_indicadores(datos, 50, 50, 14)
    assert df.equals(dfo), "los indicadores difieren"
    (ind, ro), to = cronometrar(V1.ejecutar_modelos, dfo, w)
    (_, rn), tn = cronometrar(C.ejecutar_modelos, df, w)
    dif = max(np.max(np.abs(np.array(ro[i]["predictions"]) - np.array(rn[i]["predictions"]))) for i in ind)
    assert all(ro[i]["dates"] == rn[i]["dates"] for i in ind)
    print(f"original {to:.2f}s | nuevo {tn:.3f}s | x{to/tn:,.0f} | max dif = {dif:.1e}")
    assert dif < 1e-8

    print("\n== v1: optimización de parámetros ==")
    pl, tl = cronometrar(C.optimizar_parametros_legacy, datos, w)
    pn, tnn = cronometrar(C.optimizar_parametros, datos, w)
    if not args.rapido:
        po, tpo = cronometrar(V1.optimizar_parametros, datos, w)
        print(f"original {tpo:.1f}s {po}")
        assert po == pl, "la versión legacy debería dar los mismos parámetros"
        print(f"legacy vectorizado {tl:.2f}s {pl}  -> idéntico al original")
    else:
        print(f"legacy vectorizado {tl:.2f}s {pl}")
    print(f"corregido (11 evaluaciones) {tnn:.2f}s {pn}")

    print("\n== v2: Ridge rodante + backtest SL/TP ==")
    df2 = V2.calcular_indicadores(datos, 50, 50, 14)
    ro2, to2 = cronometrar(V2.ejecutar_modelo_multivariado, df2, 40, "Ridge", 1.0)
    rn2, tn2 = cronometrar(C.ridge_rodante, df2, 40, 1.0)
    d2 = np.max(np.abs(np.array(ro2["predictions"]) - np.array(rn2["predictions"])))
    assert ro2["dates"] == rn2["dates"] and d2 < 1e-8
    print(f"original {to2:.2f}s | cerrado {tn2:.3f}s | x{to2/tn2:,.0f} | max dif = {d2:.1e}")
    bo, mo = V2.ejecutar_backtest(df2, ro2, 2.0, 3.0, 0.001)
    bn, mn = C.ejecutar_backtest_sl_tp(df2, ro2, 2.0, 3.0, 0.001)
    assert np.allclose(bo["Portfolio_Value"], bn["Portfolio_Value"], rtol=0, atol=1e-9)
    assert all(np.isclose(mo[k], mn[k], rtol=0, atol=1e-12) for k in mo)
    print("backtest SL/TP: curva de capital y métricas idénticas")
    print("\nTODO OK")


if __name__ == "__main__":
    main()
