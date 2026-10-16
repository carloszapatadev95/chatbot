"""Runner de migraciones del Agent Kit.

Aplica, en orden alfabético, los archivos ``app/migrations/*.sql`` que aún no
figuren en ``schema_migrations``. Idempotente: se puede ejecutar en cada
arranque del contenedor.

Uso:
    python -m app.migrate            # usa AGENT_DB_DSN / DB_DSN
    python -m app.migrate --dsn ...  # DSN explícito
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import logging
import os

import psycopg

from .config import Settings

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = os.path.join(os.path.dirname(__file__), "migrations")

_BOOTSTRAP = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


async def run_migrations(dsn: str | None = None) -> list[str]:
    """Aplica migraciones pendientes. Devuelve la lista de versiones aplicadas."""
    settings = Settings()
    dsn = dsn or settings.db_dsn
    applied: list[str] = []

    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        await conn.execute(_BOOTSTRAP)
        cur = await conn.execute("SELECT version FROM schema_migrations")
        done = {row[0] for row in await cur.fetchall()}

        for path in sorted(glob.glob(os.path.join(MIGRATIONS_DIR, "*.sql"))):
            version = os.path.basename(path)
            if version in done:
                continue
            with open(path, "r", encoding="utf-8") as fh:
                sql = fh.read()
            logger.info("Aplicando migración %s", version)
            await conn.execute(sql)
            await conn.execute(
                "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
            )
            applied.append(version)

    return applied


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Migraciones del Agent Kit")
    parser.add_argument("--dsn", default=None, help="DSN de la BD del Agent Kit")
    args = parser.parse_args()
    applied = asyncio.run(run_migrations(args.dsn))
    if applied:
        print(f"Migraciones aplicadas: {', '.join(applied)}")
    else:
        print("Sin migraciones pendientes.")


if __name__ == "__main__":
    main()
