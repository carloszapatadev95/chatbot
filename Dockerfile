# =============================================================================
# Dockerfile del contenedor `agent` (FastAPI + Gemini + pgvector client)
# ADR-02: contenedor aparte para el agente IA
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

# Instalar dependencias Python (cacheada en layer separado)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copiar el código (en dev se sobreescribe con mount del volumen)
COPY . .

# Crear carpeta donde se montará el código del skill
RUN mkdir -p ${APP_DIR}/app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

# uvicorn sin reload (estable bajo carga). Para dev local usar `uvicorn --reload`
# fuera del contenedor, montando ./agent-python como volumen.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
