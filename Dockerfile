# Una sola imagen con Bun (servidor web) + Python (cálculo). Bun arranca Python como proceso hijo.
FROM oven/bun:1-debian

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHON_BIN=/opt/venv/bin/python PORT=3000 API_PORT=8000
WORKDIR /app

# Dependencias primero (mejor uso de la caché de capas)
COPY backend/requirements.txt backend/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r backend/requirements.txt

COPY frontend/package.json frontend/bun.lock* frontend/
RUN cd frontend && bun install --production

COPY backend backend
COPY frontend frontend

USER bun
WORKDIR /app/frontend
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD bun -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/api/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["bun", "run", "server.ts"]
