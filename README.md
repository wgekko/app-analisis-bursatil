# Análisis, Optimización y Backtesting Bursátil — Bun + Python

Interfaz web servida por **Bun** y cálculo en **Python (FastAPI)**.
Con un solo comando Bun arranca el servicio Python y reenvía `/api/*` hacia él.

```
Navegador ──► Bun (puerto 3000: UI + proxy /api) ──► FastAPI (127.0.0.1:8000: cálculo)
```

## Estructura

```
backend/
  core_calculos.py    indicadores, OLS rodante vectorizado, optimización, Ridge cerrado, backtest SL/TP
  modelos_v2.py       Lasso/ElasticNet rodante (NumPy), CV temporal, búsqueda de periodos v2
  backtest.py         backtest long/flat de la v1
  datos.py            descarga con yfinance + caché con TTL (DEMO_DATA=1 -> datos sintéticos)
  api.py              FastAPI: /api/health, /api/analisis (v1), /api/multivariado (v2)
frontend/
  server.ts           servidor Bun (estáticos, gzip, proxy, arranque/apagado de Python)
  public/             index.html, app.js, styles.css (Plotly se sirve desde node_modules)
tests/verificar_equivalencia.py   compara el núcleo contra tus main_version_1/2.py originales
Dockerfile
```

## Ejecutar en local

Requisitos: Bun ≥ 1.3 (probado con 1.5.0) y Python ≥ 3.11.

```bash
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

cd frontend
bun install
PYTHON_BIN=../.venv/bin/python bun run start            # Windows: set PYTHON_BIN=..\.venv\Scripts\python.exe
# abre http://localhost:3000
```

Sin internet o para probar rápido: `DEMO_DATA=1 bun run start` (precios sintéticos).

## Desplegar con Docker

```bash
docker build -t analisis-bursatil .
docker run -p 3000:3000 --restart unless-stopped analisis-bursatil
```

- Si el proceso Python muere, Bun termina y Docker lo reinicia (`--restart`).
- Pon un proxy inverso con HTTPS (Caddy, nginx, el de tu plataforma) delante del puerto 3000.
- La app no tiene autenticación ni límite de peticiones por IP: si es pública, aplícalos en el proxy.
- Variables de entorno: ver `.env.example`.

## API

| Endpoint | Descripción |
|---|---|
| `GET /api/health` | estado del servicio |
| `POST /api/analisis` | v1: `ticker, fecha_inicio, fecha_fin, window_size, optimizar, metodo_optimizacion ("indicador" \| "grilla")` |
| `POST /api/multivariado` | v2: lo anterior + `modelo_tipo ("Ridge" \| "Lasso" \| "ElasticNet"), alpha, comision_pct, sl_mult, tp_mult` |

`EXPOSE_DOCS=1` publica la documentación interactiva en `/api/docs`.

## Verificar que los cálculos coinciden con tus scripts

```bash
pip install -r backend/requirements-dev.txt
python tests/verificar_equivalencia.py --v1 ruta/main_version_1.py --v2 ruta/main_version_2.py --rapido
```

## Notas

- **Optimización de parámetros (v1):** `metodo_optimizacion="indicador"` evalúa cada periodo con su propio
  modelo y sobre la misma muestra (11 evaluaciones). `"grilla"` reproduce la grilla original de 48
  combinaciones, en la que EMA y RSI no influían en el error y el desempate favorecía a los primeros valores.
- Rango máximo de fechas: 10 años (`MAX_ANIOS`), por consumo de memoria del OLS por lotes.
- Versiones probadas: numpy 2.5, pandas 3.0, scikit-learn 1.9, FastAPI 0.168, Bun 1.5.0, Python 3.12.



video demo




https://github.com/user-attachments/assets/1527e6e4-58bb-4541-83a2-63365c01af4e



