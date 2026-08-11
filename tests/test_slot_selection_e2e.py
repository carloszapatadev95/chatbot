from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import process
from app.tools import store_slots


@pytest.mark.asyncio
async def test_process_direct_book_from_slot_selection():
    """Flujo E2E de confirmación interactiva:
    1. Cliente envía '1' tras haber visto slots numerados
    2. process() detecta selección, directamente llama create_appointment
    3. LLM nunca se invoca (no alucinacion posible)
    4. Reply incluye ID de cita y hora
    """
    # Pre-poblar cache de slots para esta conversación
    store_slots(
        conversation_id="conv-e2e",
        tenant_id="clinic_dent_01",
        service_id="svc-uuid-1",
        staff_id="stf-uuid-1",
        slots=[
            {"index": 1, "staff_id": "stf-uuid-1", "start_time": "2026-08-05T15:00:00+00:00"},
            {"index": 2, "staff_id": "stf-uuid-1", "start_time": "2026-08-05T16:00:00+00:00"},
        ],
    )

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    appt_resp = MagicMock()
    appt_resp.status_code = 201
    appt_resp.json.return_value = {"id": "appt-direct-123", "status": "CONFIRMED"}
    mock_http.post = AsyncMock(return_value=appt_resp)

    # Mock del provider para asegurar que NUNCA se invoca el LLM
    mock_provider = AsyncMock()
    settings = MagicMock()
    settings.gemini_api_key = "fake"
    settings.gemini_model = "gemini-2.0-flash"
    config = {
        "agent_name": "Valeria",
        "tone": "amable",
        "system_prompt_override": None,
        "model_name": "gemini-2.0-flash",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
    }

    with patch("app.agent.provider_factory", return_value=mock_provider):
        result = await process(
            message="1",
            tenant_id="clinic_dent_01",
            customer_id="cust-1",
            customer_phone="+584245791021",
            context=[{"role": "user", "content": "Hola, me llamo Carlos Zapata"}],
            conversation_id="conv-e2e",
            reminder_pending=False,
            config=config,
            settings=settings,
            http_client=mock_http,
        )

    # LLM nunca se invoca
    mock_provider.generate.assert_not_called()

    # Tool call registrado
    assert len(result["tool_calls"]) == 1
    tc = result["tool_calls"][0]
    assert tc["tool"] == "create_appointment"
    res = tc["result"]

    # Cita creada con slot correcto (index 1 = 15:00 UTC)
    assert res["id"] == "appt-direct-123"

    # Reply tiene ID y hora
    reply = result["reply"]
    assert "appt-direct-123" in reply
    assert "15:00" in reply
    # Indica estado pendiente de pago
    assert "Pendiente de pago" in reply


@pytest.mark.asyncio
async def test_process_falls_back_to_llm_when_no_slots_cached():
    """Si no hay slots cacheados, '1' se pasa al LLM (no hay atajo)."""
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    mock_provider = AsyncMock()
    # El LLM responde con texto simple
    mock_response = MagicMock()
    mock_response.text = "¿A qué hora querés agendar?"
    mock_response.tool_calls = []
    mock_provider.generate = AsyncMock(return_value=mock_response)

    settings = MagicMock()
    settings.gemini_api_key = "fake"
    settings.gemini_model = "gemini-2.0-flash"
    config = {
        "agent_name": "Valeria",
        "tone": "amable",
        "system_prompt_override": None,
        "model_name": "gemini-2.0-flash",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
    }

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.generate_embedding", AsyncMock(return_value=None)):
            result = await process(
                message="1",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="+584245791021",
                context=None,
                conversation_id="conv-no-slots",
                reminder_pending=False,
                config=config,
                settings=settings,
                http_client=mock_http,
            )

    # LLM sí se invoca (no había atajo disponible)
    mock_provider.generate.assert_called()
    # No hubo create_appointment
    tool_names = [tc["tool"] for tc in result["tool_calls"]]
    assert "create_appointment" not in tool_names
