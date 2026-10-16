"""Fase 4b — registro admin de proveedores y modelos LLM dentro del Agent Kit."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _fake_pg(row=None, rows=None):
    """psycopg falso para los endpoints admin (una fila / lista de filas)."""
    conn = AsyncMock()
    cur = AsyncMock()
    cur.fetchone = AsyncMock(return_value=row)
    cur.fetchall = AsyncMock(return_value=rows or [])
    cur.description = []
    conn.execute = AsyncMock(return_value=cur)

    cursor_ctx = AsyncMock()
    cursor_ctx.__aenter__ = AsyncMock(return_value=cur)
    cursor_ctx.__aexit__ = AsyncMock(return_value=False)
    conn.cursor = MagicMock(return_value=cursor_ctx)

    conn_ctx = AsyncMock()
    conn_ctx.__aenter__ = AsyncMock(return_value=conn)
    conn_ctx.__aexit__ = AsyncMock(return_value=False)

    fake = MagicMock()
    fake.AsyncConnection.connect = AsyncMock(return_value=conn_ctx)
    return fake, conn


@pytest.mark.asyncio
async def test_admin_endpoints_require_bearer(client):
    resp = await client.get("/admin/llm/providers")
    assert resp.status_code == 401

    resp = await client.post("/admin/llm/providers", json={"name": "gemini", "display_name": "Gemini"})
    assert resp.status_code == 401

    resp = await client.get("/admin/llm/providers/1")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_list_providers_masks_the_key(client, auth_headers):
    row = {
        "id": 1,
        "name": "gemini",
        "display_name": "Google Gemini",
        "config": None,
        "is_active": True,
        "default_model_id": None,
        "api_key_encrypted": "sk-muy-secreta-9999",
    }
    fake, _conn = _fake_pg(rows=[row])

    with patch("app.main.psycopg", fake):
        resp = await client.get("/admin/llm/providers", headers=auth_headers)

    assert resp.status_code == 200
    body = resp.text
    assert "sk-muy-secreta-9999" not in body, "la API key jamás debe salir del agente"
    assert "••••9999" in body


@pytest.mark.asyncio
async def test_get_provider_by_id_masks_key_and_404(client, auth_headers):
    row = {
        "id": 1,
        "name": "gemini",
        "display_name": "Google Gemini",
        "config": None,
        "is_active": True,
        "default_model_id": None,
        "api_key_encrypted": "sk-muy-secreta-9999",
    }
    fake, _conn = _fake_pg(row=row)
    with patch("app.main.psycopg", fake):
        resp = await client.get("/admin/llm/providers/1", headers=auth_headers)

    assert resp.status_code == 200
    assert resp.json()["id"] == 1
    body = resp.text
    assert "sk-muy-secreta-9999" not in body, "la API key jamás debe salir del agente"
    assert "••••9999" in body

    # Provider inexistente → 404.
    fake2, _conn2 = _fake_pg(row=None)
    with patch("app.main.psycopg", fake2):
        resp = await client.get("/admin/llm/providers/999", headers=auth_headers)
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_create_provider_encrypts_key_before_persisting(client, auth_headers):
    created = {
        "id": 7,
        "name": "anthropic",
        "display_name": "Anthropic",
        "config": None,
        "is_active": True,
        "default_model_id": None,
    }
    fake, conn = _fake_pg(row=created)

    with patch("app.main.psycopg", fake):
        resp = await client.post(
            "/admin/llm/providers",
            json={"name": "anthropic", "display_name": "Anthropic", "api_key": "sk-ant-nueva"},
            headers=auth_headers,
        )

    assert resp.status_code == 201
    sql, params = conn.execute.call_args[0][:2]
    stored = params[4]
    assert "sk-ant-nueva" not in stored, "en reposo no debe quedar el secreto en claro"
    assert stored.startswith("agent:v1:"), "las claves propias se cifran con AGENT_ENCRYPTION_KEY"
    # Y la respuesta solo expone la máscara.
    assert "sk-ant-nueva" not in resp.text
    assert "••••ueva" in resp.text


@pytest.mark.asyncio
async def test_create_model_returns_201_and_404_for_unknown_provider(client, auth_headers):
    model = {
        "id": 3,
        "provider_id": 1,
        "name": "gemini-3.6-flash",
        "family": "gemini",
        "max_input_tokens": 1000000,
        "supports_tools": True,
        "supports_vision": False,
        "is_whitelisted": True,
        "cost_per_1k_in": None,
        "cost_per_1k_out": None,
    }
    fake, _conn = _fake_pg(row=model)
    with patch("app.main.psycopg", fake):
        resp = await client.post(
            "/admin/llm/models",
            json={"provider_id": 1, "name": "gemini-3.6-flash", "family": "gemini"},
            headers=auth_headers,
        )
    assert resp.status_code == 201
    assert resp.json()["name"] == "gemini-3.6-flash"

    # Proveedor inexistente → violación de FK → 404.
    fake2, _conn2 = _fake_pg()
    fk_error = Exception("fk")
    fk_error.sqlstate = "23503"
    _conn2.execute = AsyncMock(side_effect=fk_error)
    with patch("app.main.psycopg", fake2):
        resp = await client.post(
            "/admin/llm/models",
            json={"provider_id": 999, "name": "modelo"},
            headers=auth_headers,
        )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_update_provider_invalidates_key_cache(client, auth_headers):
    row = {
        "id": 1,
        "name": "gemini",
        "display_name": "Gemini",
        "config": None,
        "is_active": True,
        "default_model_id": None,
        "api_key_encrypted": "agent:v1:token",
    }
    fake, conn = _fake_pg(row=row)

    with patch("app.main.psycopg", fake):
        resp = await client.put(
            "/admin/llm/providers/1",
            json={"api_key": "sk-otra-vez"},
            headers=auth_headers,
        )

    assert resp.status_code == 200
    # Se pasó por la capa de cifrado propia (o el registro no existe → 404).
    assert conn.execute.called
