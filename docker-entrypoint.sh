#!/bin/sh
# Agent Kit — punto de entrada del contenedor.
#
# 1) Aplica las migraciones del esquema PROPIO (idempotente) contra la BD del
#    Agent Kit: la base siempre queda lista antes de aceptar tráfico.
# 2) Arranca el proceso indicado (uvicorn en el Dockerfile).
set -e

echo "[agent-kit] aplicando migraciones del esquema propio..."
python -m app.migrate

exec "$@"
