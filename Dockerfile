# =============================================================================
# Dockerfile del contenedor `agent-kit` (FastAPI + LLM multi-provider + pgvector)
# Microservicio autónomo "Agent Kit": su propia BD, sus propias keys, su
# propio contrato de tools.
# =============================================================================

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_DIR=/app

# Dependencias del sistema mínimas (psycopg-binary no requiere libpq, pero httpx/uvicorn sí)
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates \
        build-essential \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR ${APP_DIR}

# Instalar dependencias Python (cacheada en layer separada)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copiar el código (en dev se sobreescribe con mount del volumen)
COPY . .

RUN chmod +x docker-entrypoint.sh

# La API key de respaldo (GEMINI_API_KEY) es opcional: el Agent Kit resuelve
# las claves desde su propio registro de proveedores.
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

# Migraciones idempotentes + uvicorn sin reload (estable bajo carga).
ENTRYPOINT ["sh", "docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
