from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_chat_requires_auth(client):
    resp = await client.post(
        "/chat",
        json={"tenant_id": "test", "message": "hola"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_chat_missing_tenant_id(client, auth_headers):
    resp = await client.post(
        "/chat",
        json={"message": "hola"},
        headers=auth_headers,
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_chat_no_gemini_key(client, auth_headers):
    """Without a real Gemini key, /chat returns 503."""
    resp = await client.post(
        "/chat",
        json={"tenant_id": "clinic_dent_01", "message": "hola"},
        headers=auth_headers,
    )
    assert resp.status_code == 503
    data = resp.json()
    assert "Gemini" in data.get("detail", "") or "unavailable" in data.get("detail", "")


@pytest.mark.asyncio
async def test_chat_with_mocked_gemini(client, auth_headers):
    """Test full /chat flow with mocked Gemini and DB."""
    mock_config_row = {
        "tenant_id": "test",
        "agent_name": "Valeria",
        "tone": "amable",
        "model_name": "gemini-2.0-flash-exp",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
        "system_prompt_override": None,
    }

    mock_part = MagicMock()
    mock_part.text = "Hola, bienvenido a la clinica"
    mock_part.function_call = None

    mock_candidate = MagicMock()
    mock_candidate.content.parts = [mock_part]

    mock_response = MagicMock()
    mock_response.candidates = [mock_candidate]

    mock_chat = AsyncMock()
    mock_chat.send_message_async = AsyncMock(return_value=mock_response)

    mock_gen_model = MagicMock()
    mock_gen_model.start_chat.return_value = mock_chat

    mock_conn = AsyncMock()
    mock_cur = AsyncMock()
    mock_cur.fetchone = AsyncMock(return_value=mock_config_row)
    mock_conn.execute = AsyncMock(return_value=mock_cur)

    with patch("app.main.agent_process", new_callable=AsyncMock) as mock_agent, \
         patch("app.main.generate_embedding", new_callable=AsyncMock) as mock_embed, \
         patch("app.main.insert_message", new_callable=AsyncMock), \
         patch("app.main.psycopg") as mock_psycopg:

        mock_conn_ctx = AsyncMock()
        mock_conn_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_conn_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_psycopg.AsyncConnection.connect = AsyncMock(return_value=mock_conn_ctx)

        mock_agent.return_value = {
            "reply": "Hola, bienvenido a la clinica. En que puedo ayudarte?",
            "tool_calls": [],
            "assistant_embedding": [0.1] * 768,
            "conversation_id": None,
            "urgency_level": "NORMAL",
        }

        mock_embed.return_value = [0.1] * 768

        resp = await client.post(
            "/chat",
            json={"tenant_id": "test", "message": "hola"},
            headers=auth_headers,
        )

        assert resp.status_code == 200
        data = resp.json()
        assert "reply" in data
        assert "tool_calls" in data
        assert "urgency_level" in data
        assert data["urgency_level"] == "NORMAL"
        assert len(data["reply"]) > 0
