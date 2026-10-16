#!/usr/bin/env bash
# =============================================================================
# db-shell.sh — Consola para inspeccionar la BD PROPIA del Agent Kit
# =============================================================================
# Abre psql contra el contenedor agent-kit-db sin necesitar psql en el host.
#
# Uso:
#   ./db-shell.sh                     # sesión psql interactiva
#   ./db-shell.sh -c "SELECT ..."     # ejecuta una consulta y sale
#   ./db-shell.sh -f backup.sql       # ejecuta un archivo SQL
#   ./db-shell.sh --tables            # solo lista las tablas
#   ./db-shell.sh --counts            # conteo de filas por tabla
#   ./db-shell.sh --dbeaver           # imprime datos de conexión para DBeaver
#   ./db-shell.sh --dump > out.sql    # vuelca el esquema+datos (pg_dump)
#
# Variables (se leen de .env si existe, o del entorno):
#   AGENT_DB_USER, AGENT_DB_PASSWORD, AGENT_DB_NAME, AGENT_DB_CONTAINER
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Cargar .env (solo las claves AGENT_DB_*, sin exportar secretos ajenos) ---
if [[ -f "$ROOT/.env" ]]; then
  while IFS='=' read -r key val; do
    case "$key" in
      AGENT_DB_USER|AGENT_DB_PASSWORD|AGENT_DB_NAME|AGENT_DB_PORT)
        export "$key=${val%$'\r'}"
        ;;
    esac
  done < <(grep -E '^AGENT_DB_(USER|PASSWORD|NAME|PORT)=' "$ROOT/.env" || true)
fi

DB_USER="${AGENT_DB_USER:-agentkit}"
DB_PASS="${AGENT_DB_PASSWORD:-agentkit}"
DB_NAME="${AGENT_DB_NAME:-agentkit}"
DB_PORT="${AGENT_DB_PORT:-5439}"
CONTAINER="${AGENT_DB_CONTAINER:-agent-kit-db}"

psql_in() { docker exec -i -e PGPASSWORD="$DB_PASS" "$CONTAINER" psql -U "$DB_USER" -d "$DB_NAME" "$@"; }

# --- Comprobaciones rápidas ---
if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "ERROR: el contenedor '$CONTAINER' no existe." >&2
  echo "       Levántalo con: docker compose -f \"$ROOT/docker-compose.yml\" up -d" >&2
  exit 1
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != "true" ]]; then
  echo "ERROR: el contenedor '$CONTAINER' está detenido." >&2
  exit 1
fi

case "${1:-}" in
  --tables)
    psql_in -c '\dt'
    ;;
  --counts)
    psql_in -c "
      SELECT relname AS tabla, n_live_tup AS filas
      FROM pg_stat_user_tables
      ORDER BY relname;"
    ;;
  --dbeaver)
    cat <<EOF
Datos de conexión para DBeaver (PostgreSQL):

  Host      : 127.0.0.1
  Port      : ${DB_PORT}
  Database  : ${DB_NAME}
  Username  : ${DB_USER}
  Password  : ${DB_PASS}

(Solo escucha en loopback del host: nunca queda expuesta a la red.)
EOF
    ;;
  --dump)
    docker exec -e PGPASSWORD="$DB_PASS" "$CONTAINER" pg_dump -U "$DB_USER" -d "$DB_NAME"
    ;;
  --help|-h)
    sed -n '3,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    ;;
  "")
    echo "Conectando a $CONTAINER ($DB_NAME) como $DB_USER…" >&2
    psql_in
    ;;
  *)
    psql_in "$@"
    ;;
esac
