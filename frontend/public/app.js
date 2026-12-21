"use strict";

// ---------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (x, d = 2) => (x == null ? "—" : (x * 100).toFixed(d) + "%");
const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));

const SUBTITULOS = {
  v1: "Modelo de regresión OLS con optimización dinámica de indicadores técnicos, evaluación predictiva y simulación de backtesting.",
  v2: "Modelo de regresión penalizada (Ridge/Lasso/ElasticNet) con indicadores técnicos dinámicos, validación cruzada temporal y backtesting con Stop Loss/Take Profit basados en ATR.",
};

const metric = (label, valor) =>
  `<div class="metric"><div class="m-label">${esc(label)}</div><div class="m-value">${esc(valor)}</div></div>`;

function descargarCSV(nombre, columnas, filas) {
  const celda = (v) => {
    if (v == null) return "";
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const texto = [columnas, ...filas].map((f) => f.map(celda).join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([texto], { type: "text/csv;charset=utf-8" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: nombre });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------
// Gráficos (Plotly)
// ---------------------------------------------------------------------------
function graficar(id, trazas, titulo, extra = {}) {
  const layout = {
    title: { text: titulo, x: 0.01, font: { size: 14 } },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#e6e8ee", size: 12 },
    margin: { l: 64, r: 20, t: 48, b: 48 },
    hovermode: "x unified",
    legend: { orientation: "h", y: -0.18 },
    xaxis: { gridcolor: "#262a33", title: { text: "Fecha" } },
    yaxis: { gridcolor: "#262a33" },
    ...extra,
  };
  Plotly.newPlot(id, trazas, layout, { responsive: true, displaylogo: false });
}

function graficoCurva(id, curva, tituloEstrategia, titulo, colorEst) {
  graficar(
    id,
    [
      { x: curva.fechas, y: curva.estrategia, mode: "lines", name: tituloEstrategia, line: { color: colorEst, width: 2 } },
      { x: curva.fechas, y: curva.buy_hold, mode: "lines", name: "Buy & Hold (Activo)", line: { color: "#a9a9a9", dash: "dot" } },
    ],
    titulo,
    { yaxis: { gridcolor: "#262a33", title: { text: "Capital ($)" } } },
  );
}

function graficoPrecio(id, p, ticker) {
  const linea = (y, name, extra = {}) => ({ x: p.fechas, y, mode: "lines", name, connectgaps: false, ...extra });
  graficar(
    id,
    [
      linea(p.close, "Precio de cierre"),
      linea(p.sma, `SMA (${p.periodos.SMA})`),
      linea(p.ema, `EMA (${p.periodos.EMA})`),
      linea(p.bb_upper, "Banda superior", { line: { dash: "dot" } }),
      linea(p.bb_lower, "Banda inferior", { line: { dash: "dot" } }),
    ],
    `${ticker}: Precio e indicadores con parámetros ${p.optimizado ? "optimizados" : "por defecto"}`,
    { yaxis: { gridcolor: "#262a33", title: { text: "Precio" } } },
  );
}

function graficoMacd(id, p) {
  graficar(
    id,
    [
      { x: p.fechas, y: p.macd, mode: "lines", name: "MACD" },
      { x: p.fechas, y: p.signal, mode: "lines", name: "Línea de señal" },
    ],
    "MACD",
    { yaxis: { gridcolor: "#262a33", title: { text: "Valor" } } },
  );
}

// ---------------------------------------------------------------------------
// Render de resultados
// ---------------------------------------------------------------------------
function cajaParametros(d, extra = "") {
  const p = d.params;
  const etiqueta = d.optimizado ? "Parámetros óptimos encontrados" : "Parámetros usados (por defecto)";
  return `<div class="info">⚙️ <strong>${etiqueta}:</strong> SMA: ${p.SMA} | EMA: ${p.EMA} | RSI: ${p.RSI}${extra}</div>`;
}

function bloqueDatos() {
  return `
    <details id="det">
      <summary>Ver datos e indicadores calculados</summary>
      <p class="nota" id="nota-tabla"></p>
      <div class="tabla-scroll" id="tabla-datos"></div>
    </details>`;
}

function activarTablaDatos(tabla) {
  const det = $("#det");
  let hecho = false;
  det.addEventListener("toggle", () => {
    if (!det.open || hecho) return;
    hecho = true;
    const LIM = 300;
    const filas = tabla.filas.slice(0, LIM);
    $("#nota-tabla").textContent =
      tabla.filas.length > LIM
        ? `Mostrando las ${LIM} sesiones más recientes de ${tabla.filas.length}. El CSV incluye todas.`
        : `${tabla.filas.length} sesiones.`;
    const cab = tabla.columnas.map((c) => `<th>${esc(c)}</th>`).join("");
    const cuerpo = filas
      .map((f) => `<tr>${f.map((v, i) => `<td>${i === 0 ? esc(v) : v == null ? "—" : v}</td>`).join("")}</tr>`)
      .join("");
    $("#tabla-datos").innerHTML = `<table><thead><tr>${cab}</tr></thead><tbody>${cuerpo}</tbody></table>`;
  });
}

function renderV1(d) {
  const m = d.metricas;
  const filas = d.precision
    .map(
      (f, i) =>
        `<tr class="${i === 0 ? "mejor" : ""}"><td>${esc(f.indicador)}</td><td>${num(f.mae, 4)}</td><td>${num(f.mse, 4)}</td><td>${f.predicciones}</td></tr>`,
    )
    .join("");

  $("#resultados").innerHTML = `
    <h2 class="sec">Resultados de Análisis y Optimización — ${esc(d.ticker)}</h2>
    ${cajaParametros(d)}
    <div class="metrics">
      ${metric("Sesiones analizadas", d.sesiones)}
      ${metric("Mejor indicador (MAE)", d.mejor_indicador)}
      ${metric("Retorno Estrategia", pct(m.retorno_estrategia))}
      ${metric("Sharpe Ratio", num(m.sharpe))}
    </div>

    <h2 class="sec">1. Backtesting de la Estrategia vs. Buy & Hold</h2>
    <div class="metrics">
      ${metric("Retorno Buy & Hold", pct(m.retorno_bh))}
      ${metric("Máximo Drawdown", pct(m.max_drawdown))}
      ${metric("Win Rate", pct(m.win_rate, 1))}
    </div>
    <div id="g-curva" class="chart"></div>

    <h2 class="sec">2. Comparación de Precisión por Indicador</h2>
    <div class="tabla-scroll">
      <table><thead><tr><th>Indicador</th><th>MAE</th><th>MSE</th><th>Predicciones</th></tr></thead><tbody>${filas}</tbody></table>
    </div>

    <h2 class="sec">3. Precio de cierre e indicadores optimizados</h2>
    <div id="g-precio" class="chart"></div>

    <h2 class="sec">4. MACD y Línea de Señal</h2>
    <div id="g-macd" class="chart" style="min-height:340px"></div>

    ${bloqueDatos()}
    <button class="link" id="csv-metricas">Descargar métricas CSV</button>
    <button class="link" id="csv-datos">Descargar datos completos CSV</button>
    <p class="nota">Calculado en ${d.segundos} s.</p>`;

  graficoCurva("g-curva", d.curva, "Estrategia OLS", "Curva de capital acumulado (capital inicial: $10,000)", "#2ecc71");
  graficoPrecio("g-precio", { ...d.precio, optimizado: d.optimizado }, d.ticker);
  graficoMacd("g-macd", d.precio);
  activarTablaDatos(d.tabla);

  $("#csv-metricas").onclick = () =>
    descargarCSV(`${d.ticker}_metricas.csv`, ["Indicador", "MAE", "MSE", "Predicciones"],
      d.precision.map((f) => [f.indicador, f.mae, f.mse, f.predicciones]));
  $("#csv-datos").onclick = () => descargarCSV(`${d.ticker}_datos.csv`, d.tabla.columnas, d.tabla.filas);
}

function renderV2(d) {
  const m = d.metricas;
  $("#resultados").innerHTML = `
    <h2 class="sec">Resultados de Análisis Multivariado — ${esc(d.ticker)}</h2>
    ${cajaParametros(d, ` | <strong>Modelo:</strong> ${esc(d.modelo_tipo)} | <strong>MAE (CV temporal):</strong> ${num(d.mae_cv, 4)}`)}
    <div class="metrics">
      ${metric("Retorno Estrategia", pct(m.retorno_estrategia))}
      ${metric("Retorno Buy & Hold", pct(m.retorno_bh))}
      ${metric("Sharpe Ratio", num(m.sharpe))}
      ${metric("Máximo Drawdown", pct(m.max_drawdown))}
    </div>

    <h2 class="sec">1. Curva de capital: estrategia multivariada vs. Buy & Hold</h2>
    <div id="g-curva" class="chart"></div>

    <h2 class="sec">2. Evolución del error absoluto diario</h2>
    <div id="g-error" class="chart" style="min-height:340px"></div>

    <h2 class="sec">3. Precio de cierre e indicadores técnicos</h2>
    <div id="g-precio" class="chart"></div>

    ${bloqueDatos()}
    <button class="link" id="csv-bt">Descargar resultados del backtest CSV</button>
    <button class="link" id="csv-datos">Descargar datos completos CSV</button>
    <p class="nota">Calculado en ${d.segundos} s.</p>`;

  graficoCurva("g-curva", d.curva, "Estrategia con riesgo (ATR)",
    "Evolución del capital ($10,000 iniciales, con comisiones y SL/TP)", "#00ff7f");
  graficar("g-error",
    [{ x: d.errores.fechas, y: d.errores.valores, mode: "lines", name: "Error absoluto", line: { color: "#ff4500" } }],
    "Error absoluto diario (predicción vs. real)",
    { yaxis: { gridcolor: "#262a33", title: { text: "Error absoluto ($)" } } });
  graficoPrecio("g-precio", { ...d.precio, optimizado: d.optimizado }, d.ticker);
  activarTablaDatos(d.tabla);

  $("#csv-bt").onclick = () =>
    descargarCSV(`${d.ticker}_backtest_multivariado.csv`, ["Fecha", "Estrategia", "Buy & Hold"],
      d.curva.fechas.map((f, i) => [f, d.curva.estrategia[i], d.curva.buy_hold[i]]));
  $("#csv-datos").onclick = () => descargarCSV(`${d.ticker}_datos.csv`, d.tabla.columnas, d.tabla.filas);
}

// ---------------------------------------------------------------------------
// Formulario
// ---------------------------------------------------------------------------
const form = $("#form");
const modoActual = () => form.elements["modo"].value;

function hoyLocal() {
  const d = new Date();
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
}

function vincularSalida(idInput, idOutput, decimales) {
  const input = $(idInput);
  const out = $(idOutput);
  const f = () => (out.textContent = Number(input.value).toFixed(decimales));
  input.addEventListener("input", f);
  f();
}

function actualizarModo() {
  const v2 = modoActual() === "v2";
  $("#opts-v1").hidden = v2;
  $("#opts-v2").hidden = !v2;
  $("#subtitulo").textContent = SUBTITULOS[v2 ? "v2" : "v1"];
  const w = $("#window");
  w.value = v2 ? 40 : 30;
  w.dispatchEvent(new Event("input"));
  $("#resultados").innerHTML = "";
  $("#estado").innerHTML = "";
}

function mensajeError(cuerpo, status) {
  const det = cuerpo && cuerpo.detail;
  if (Array.isArray(det)) {
    return det.map((e) => String(e.msg || "").replace(/^Value error, /, "")).join(" ");
  }
  if (typeof det === "string") return det;
  return `Error del servidor (${status}).`;
}

async function ejecutar(e) {
  e.preventDefault();
  const v2 = modoActual() === "v2";
  const base = {
    ticker: $("#ticker").value.trim().toUpperCase(),
    fecha_inicio: $("#inicio").value,
    fecha_fin: $("#fin").value,
    window_size: Number($("#window").value),
    optimizar: $("#optimizar").checked,
  };
  const cuerpo = v2
    ? {
        ...base,
        modelo_tipo: $("#modelo").value,
        alpha: Number($("#alpha").value),
        comision_pct: Number($("#comision").value),
        sl_mult: Number($("#sl").value),
        tp_mult: Number($("#tp").value),
      }
    : { ...base, metodo_optimizacion: $("#metodo").value };

  const boton = $("#run");
  const estado = $("#estado");
  boton.disabled = true;
  $("#resultados").innerHTML = "";
  let seg = 0;
  const pintar = () =>
    (estado.innerHTML = `<div class="cargando"><div class="spinner"></div><span>Calculando… ${seg} s</span></div>`);
  pintar();
  const reloj = setInterval(() => { seg += 1; pintar(); }, 1000);

  try {
    const r = await fetch(v2 ? "/api/multivariado" : "/api/analisis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cuerpo),
      signal: AbortSignal.timeout(270000),
    });
    const datos = await r.json().catch(() => null);
    if (!r.ok) throw new Error(mensajeError(datos, r.status));
    estado.innerHTML = "";
    (v2 ? renderV2 : renderV1)(datos);
  } catch (err) {
    const texto = err && err.name === "TimeoutError" ? "El cálculo tardó demasiado." : (err && err.message) || "Error inesperado.";
    estado.innerHTML = `<div class="error">${esc(texto)}</div>`;
  } finally {
    clearInterval(reloj);
    boton.disabled = false;
  }
}

$("#fin").value = hoyLocal();
vincularSalida("#window", "#window-val", 0);
vincularSalida("#alpha", "#alpha-val", 2);
vincularSalida("#comision", "#comision-val", 2);
vincularSalida("#sl", "#sl-val", 1);
vincularSalida("#tp", "#tp-val", 1);
form.querySelectorAll('input[name="modo"]').forEach((r) => r.addEventListener("change", actualizarModo));
form.addEventListener("submit", ejecutar);
actualizarModo();
