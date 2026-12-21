/**
 * server.ts — Servidor web en Bun.
 *
 *  - Sirve la interfaz (public/) y Plotly desde node_modules.
 *  - Reenvía /api/* al servicio de cálculo en Python (FastAPI).
 *  - Por defecto arranca Python como proceso hijo, así que con `bun run start`
 *    se levanta todo. Si defines PY_API_URL (o START_PYTHON=0) no lo arranca y
 *    usa un servicio Python que ya esté corriendo.
 */
import { join, resolve, sep } from "node:path";
import type { Subprocess } from "bun";

const ROOT = import.meta.dir;
const PUBLIC_DIR = join(ROOT, "public");
const BACKEND_DIR = resolve(ROOT, "..", "backend");
const PLOTLY_FILE = join(ROOT, "node_modules", "plotly.js-dist-min", "plotly.min.js");

const PORT = Number(process.env.PORT ?? 3000);
const API_PORT = Number(process.env.API_PORT ?? 8000);
const API_URL = process.env.PY_API_URL ?? `http://127.0.0.1:${API_PORT}`;
const SPAWN_PYTHON = process.env.START_PYTHON !== "0" && !process.env.PY_API_URL;
const PYTHON = process.env.PYTHON_BIN ?? (process.platform === "win32" ? "python" : "python3");
const API_TIMEOUT_MS = 240_000;

// ---------------------------------------------------------------------------
// Proceso Python
// ---------------------------------------------------------------------------
let py: Subprocess | null = null;
let apagando = false;

function apagar(code = 0) {
  if (apagando) return;
  apagando = true;
  try {
    py?.kill();
  } catch {}
  process.exit(code);
}
process.on("SIGINT", () => apagar(0));
process.on("SIGTERM", () => apagar(0));

if (SPAWN_PYTHON) {
  console.log(`[bun] Iniciando servicio Python: ${PYTHON} -m uvicorn api:app (puerto ${API_PORT})`);
  py = Bun.spawn(
    [PYTHON, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", String(API_PORT), "--no-access-log"],
    { cwd: BACKEND_DIR, stdout: "inherit", stderr: "inherit", env: process.env },
  );
  py.exited.then((code) => {
    if (!apagando) {
      console.error(`[bun] El servicio Python terminó inesperadamente (código ${code}).`);
      apagar(1);
    }
  });
}

async function esperarApi(maxSegundos = 90) {
  const limite = Date.now() + maxSegundos * 1000;
  while (Date.now() < limite) {
    try {
      const r = await fetch(`${API_URL}/api/health`, { signal: AbortSignal.timeout(2000) });
      if (r.ok) return;
    } catch {}
    await Bun.sleep(500);
  }
  console.error(`[bun] El servicio de cálculo no respondió en ${maxSegundos}s (${API_URL}).`);
  apagar(1);
}
await esperarApi();

// ---------------------------------------------------------------------------
// Utilidades de respuesta
// ---------------------------------------------------------------------------
const SEGURIDAD: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "same-origin",
};

const COMPRIMIBLE = /^(text\/|application\/(javascript|json))/;
const gzCache = new Map<string, Uint8Array>();

function aceptaGzip(req: Request) {
  return (req.headers.get("accept-encoding") ?? "").includes("gzip");
}

async function servirArchivo(req: Request, ruta: string, cache: string): Promise<Response> {
  const file = Bun.file(ruta);
  if (!(await file.exists())) return new Response("No encontrado", { status: 404, headers: SEGURIDAD });

  const tipo = file.type.split(";")[0];
  const headers: Record<string, string> = { ...SEGURIDAD, "Content-Type": file.type, "Cache-Control": cache, Vary: "Accept-Encoding" };

  if (aceptaGzip(req) && COMPRIMIBLE.test(tipo)) {
    const clave = `${ruta}:${file.lastModified}`;
    let gz = gzCache.get(clave);
    if (!gz) {
      gz = Bun.gzipSync(new Uint8Array(await file.arrayBuffer()));
      gzCache.set(clave, gz);
    }
    return new Response(gz, { headers: { ...headers, "Content-Encoding": "gzip" } });
  }
  return new Response(file, { headers });
}

async function estatico(req: Request, pathname: string): Promise<Response> {
  if (pathname === "/vendor/plotly.min.js") {
    return servirArchivo(req, PLOTLY_FILE, "public, max-age=86400");
  }
  let rel: string;
  try {
    rel = decodeURIComponent(pathname === "/" ? "/index.html" : pathname);
  } catch {
    return new Response("Solicitud inválida", { status: 400, headers: SEGURIDAD });
  }
  const completa = resolve(PUBLIC_DIR, "." + rel);
  if (!completa.startsWith(PUBLIC_DIR + sep)) {
    return new Response("No encontrado", { status: 404, headers: SEGURIDAD });
  }
  return servirArchivo(req, completa, "no-cache");
}

async function proxyApi(req: Request, url: URL): Promise<Response> {
  if (req.method !== "GET" && req.method !== "POST") {
    return Response.json({ detail: "Método no permitido." }, { status: 405, headers: SEGURIDAD });
  }
  try {
    const cuerpo = req.method === "POST" ? await req.arrayBuffer() : undefined;
    const r = await fetch(API_URL + url.pathname + url.search, {
      method: req.method,
      headers: { "content-type": req.headers.get("content-type") ?? "application/json" },
      body: cuerpo,
      signal: AbortSignal.timeout(API_TIMEOUT_MS),
    });
    const datos = new Uint8Array(await r.arrayBuffer());
    const headers: Record<string, string> = {
      ...SEGURIDAD,
      "Content-Type": r.headers.get("content-type") ?? "application/json",
      "Cache-Control": "no-store",
    };
    if (aceptaGzip(req) && datos.length > 1024) {
      return new Response(Bun.gzipSync(datos), { status: r.status, headers: { ...headers, "Content-Encoding": "gzip" } });
    }
    return new Response(datos, { status: r.status, headers });
  } catch (e) {
    const timeout = e instanceof Error && e.name === "TimeoutError";
    console.error("[bun] Error al contactar la API:", e);
    return Response.json(
      { detail: timeout ? "El cálculo tardó demasiado." : "No se pudo contactar al servicio de cálculo." },
      { status: timeout ? 504 : 502, headers: SEGURIDAD },
    );
  }
}

// ---------------------------------------------------------------------------
// Servidor
// ---------------------------------------------------------------------------
const server = Bun.serve({
  port: PORT,
  idleTimeout: 240, // por defecto Bun corta a los 10 s; un análisis puede tardar más
  maxRequestBodySize: 64 * 1024,
  async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname.startsWith("/api/")) return proxyApi(req, url);
    if (req.method !== "GET" && req.method !== "HEAD") {
      return new Response("Método no permitido", { status: 405, headers: SEGURIDAD });
    }
    return estatico(req, url.pathname);
  },
  error(e) {
    console.error("[bun] Error no controlado:", e);
    return new Response("Error interno", { status: 500, headers: SEGURIDAD });
  },
});

console.log(`[bun] App disponible en http://localhost:${server.port}`);
