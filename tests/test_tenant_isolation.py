"""Fase 4a — aislamiento de datos: el Agent Kit no lee ninguna BD ajena.

Reglas que este archivo congela:
  * el SQL de /chat solo toca tablas del propio agente (nada de `tenants`,
    `products` ni el esquema del anfitrión);
  * el contexto del tenant viene del request (`TenantContext`);
  * el esquema propio usa `vector(768)` + HNSW y NO declara FK hacia el
    anfitrión (database-per-service).
"""

from __future__ import annotations

import glob
import os

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import Settings


# ---------------------------------------------------------------------------
# Aislamiento de datos en /chat
# ---------------------------------------------------------------------------

def _settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://agentkit:agentkit@localhost:5432/agentkit",
        tool_base_url="http://localhost:8080/api/v1",
    )


def _fake_pg(captured_sql: list[str]):
    """psycopg falso que registra cada SQL ejecutado y devuelve filas útiles."""
    conn = AsyncMock()

    async def _execute(sql, *args, **kwargs):
        captured_sql.append(sql)
        cur = AsyncMock()
        # Primera consulta: config del agente (sin fila → defaults).
        cur.fetchone = AsyncMock(return_value=None)
        cur.fetchall = AsyncMock(return_value=[])
        cur.description = []
        return cur

    conn.execute = AsyncMock(side_effect=_execute)
    conn_ctx = AsyncMock()
    conn_ctx.__aenter__ = AsyncMock(return_value=conn)
    conn_ctx.__aexit__ = AsyncMock(return_value=False)

    fake = MagicMock()
    fake.AsyncConnection.connect = AsyncMock(return_value=conn_ctx)
    return fake


@pytest.mark.asyncio
async def test_chat_never_queries_host_tables(client, auth_headers):
    """Ningún SQL de /chat toca `tenants`, `products` ni `services` del host."""
    sql: list[str] = []

    with patch("app.main.agent_process", new_callable=AsyncMock) as mock_agent, \
         patch("app.main.generate_embedding", new_callable=AsyncMock, return_value=[0.1] * 768), \
         patch("app.main.insert_message", new_callable=AsyncMock), \
         patch("app.main.psycopg", _fake_pg(sql)):
        mock_agent.return_value = {
            "reply": "hola",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": "c-1",
            "urgency_level": "NORMAL",
        }

        resp = await client.post(
            "/chat",
            json={"tenant_id": "t-1", "message": "hola"},
            headers=auth_headers,
        )

    assert resp.status_code == 200
    joined = "\n".join(sql).lower()
    for forbidden in ("from tenants", "from products", "from services", "from orders"):
        assert forbidden not in joined, f"SQL del agente tocó una tabla ajena: {forbidden}"
    # Sí debe usar su propia tabla de configuración.
    assert "from ai_agent_configs" in joined


@pytest.mark.asyncio
async def test_chat_uses_tenant_context_from_request(client, auth_headers):
    """El contexto del tenant viaja en el request: timezone, modelo de
    negocio, vitrina y conteo de catálogo."""
    with patch("app.main.agent_process", new_callable=AsyncMock) as mock_agent, \
         patch("app.main.generate_embedding", new_callable=AsyncMock, return_value=[0.1] * 768), \
         patch("app.main.insert_message", new_callable=AsyncMock), \
         patch("app.main.psycopg", _fake_pg([])):
        mock_agent.return_value = {
            "reply": "hola",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": "c-1",
            "urgency_level": "NORMAL",
        }

        resp = await client.post(
            "/chat",
            json={
                "tenant_id": "t-1",
                "message": "agenda cita",
                "tenant": {
                    "timezone": "America/Bogota",
                    "business_model": "retail",
                    "slug": "mi-negocio",
                    "active_products_count": 120,
                },
            },
            headers=auth_headers,
        )

    assert resp.status_code == 200
    config = mock_agent.call_args.kwargs["config"]
    assert config["tenant_timezone"] == "America/Bogota"
    assert config["business_model"] == "retail"
    assert config["active_products_count"] == 120
    assert "/t/mi-negocio" in config["catalog_landing_url"]


@pytest.mark.asyncio
async def test_chat_business_model_defaults_to_services(client, auth_headers):
    with patch("app.main.agent_process", new_callable=AsyncMock) as mock_agent, \
         patch("app.main.generate_embedding", new_callable=AsyncMock, return_value=[0.1] * 768), \
         patch("app.main.insert_message", new_callable=AsyncMock), \
         patch("app.main.psycopg", _fake_pg([])):
        mock_agent.return_value = {
            "reply": "hola",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": "c-1",
            "urgency_level": "NORMAL",
        }

        await client.post(
            "/chat",
            json={"tenant_id": "t-1", "message": "hola"},
            headers=auth_headers,
        )

    assert mock_agent.call_args.kwargs["config"]["business_model"] == "services"


# ---------------------------------------------------------------------------
# Config del agente: propiedad del Agent Kit (alta implícita)
# ---------------------------------------------------------------------------

def _fake_pg_scripted(fetchone_sequence, description_cols):
    from types import SimpleNamespace

    conn = AsyncMock()
    cur = AsyncMock()
    cur.fetchone = AsyncMock(side_effect=list(fetchone_sequence))
    cur.fetchall = AsyncMock(return_value=[])
    cur.description = [SimpleNamespace(name=c) for c in description_cols]
    conn.execute = AsyncMock(return_value=cur)

    conn_ctx = AsyncMock()
    conn_ctx.__aenter__ = AsyncMock(return_value=conn)
    conn_ctx.__aexit__ = AsyncMock(return_value=False)

    fake = MagicMock()
    fake.AsyncConnection.connect = AsyncMock(return_value=conn_ctx)
    return fake, conn


@pytest.mark.asyncio
async def test_put_config_requires_admin_source(client, auth_headers):
    resp = await client.put(
        "/config/t-1",
        json={"agent_name": "Valeria"},
        headers=auth_headers,  # sin X-Source
    )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_put_config_creates_own_row_when_missing(client, auth_headers):
    """Un tenant nuevo no depende de que el anfitrión haya insertado la fila:
    el Agent Kit da de alta su propia configuración."""
    from types import SimpleNamespace

    cols = [
        "tenant_id", "agent_name", "tone", "model_name", "llm_model_id",
        "temperature", "max_output_tokens", "top_p", "embedding_model",
        "system_prompt_override", "updated_at",
    ]
    row = ("t-new", "Valeria", "Empático, profesional y formal", "gemini-3.6-flash",
           1, 0.7, 1024, 0.95, "gemini-embedding-2", None, None)
    fake, conn = _fake_pg_scripted([None, row], cols)

    with patch("app.main.psycopg", fake):
        resp = await client.put(
            "/config/t-new",
            json={"agent_name": "Valeria", "llm_model_id": 1},
            headers={**auth_headers, "X-Source": "agent-kit-admin"},
        )

    assert resp.status_code == 200
    assert resp.json()["tenant_id"] == "t-new"
    sqls = " ".join(call[0][0] for call in conn.execute.call_args_list)
    assert "INSERT INTO ai_agent_configs" in sqls


# ---------------------------------------------------------------------------
# Esquema propio (estático): database-per-service real
# ---------------------------------------------------------------------------

def _schema() -> str:
    from app import migrate

    files = sorted(glob.glob(os.path.join(os.path.dirname(migrate.__file__), "migrations", "*.sql")))
    assert files, "El Agent Kit debe tener al menos una migración propia"
    with open(files[0], "r", encoding="utf-8") as fh:
        return fh.read()


def test_schema_keeps_vector768_and_hnsw():
    sql = _schema().lower()
    assert "vector(768)" in sql
    assert "using hnsw" in sql
    assert "vector_cosine_ops" in sql


def test_schema_has_no_foreign_keys_to_host():
    """Sin FK hacia tablas del anfitrión: `tenant_id` es lógico (string)."""
    sql = _schema()
    assert "references tenants" not in sql.lower()
    assert "tenant_id" in sql


def test_schema_defines_agent_owned_tables():
    sql = _schema().lower()
    for table in ("ai_agent_configs", "llm_providers", "llm_models",
                  "message_embeddings", "faq_entries", "faq_embeddings"):
        assert table in sql, f"Falta la tabla propia {table}"
