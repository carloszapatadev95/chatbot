"""Test E2E del guard anti-alucinación de slots en el loop LLM.

Escenario del bug 10-ago-2026: hay slots cacheados (grilla real de
check_availability) pero el modelo inventa un datetime_start fuera de esa
grilla al llamar create_appointment. El guard debe:
1. No ejecutar la tool call inventada.
2. Inyectar la lista real de slots en el historial como mensaje de usuario.
3. Continuar el loop para que el modelo reintente con un slot válido.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import process
from app.providers.base import ProviderResponse
from app.tools import store_slots

SLOTS_REALES = [
    {"index": 1, "staff_id": "stf-uuid-1", "start_time": "2026-08-10T17:00:00+00:00"},
    {"index": 2, "staff_id": "stf-uuid-1", "start_time": "2026-08-10T20:45:00+00:00"},
]


def _config() -> dict:
    return {
        "agent_name": "Valeria",
        "tone": "amable",
        "system_prompt_override": None,
        "model_name": "gemini-2.0-flash",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
    }


@pytest.mark.asyncio
async def test_llm_route_rejects_invented_datetime_and_injects_real_slots():
    """El modelo alucina 21:45 UTC (5:45pm) cuando la grilla real llega hasta
    20:45 UTC. La tool call debe descartarse y el modelo reintentar con un
    slot real."""
    store_slots(
        conversation_id="conv-guard-e2e",
        tenant_id="clinic_dent_01",
        service_id="svc-uuid-1",
        staff_id="stf-uuid-1",
        slots=SLOTS_REALES,
    )

    # Iteración 1: modelo inventa hora (rechazada por el guard).
    # Iteración 2: usa un slot real (se ejecuta create_appointment).
    # Iteración 3: respuesta de confirmación final sin tools.
    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = [
        ProviderResponse(
            text="",
            tool_calls=[{
                "name": "create_appointment",
                "arguments": {
                    "customer_name": "Carlos Zapata",
                    "customer_phone": "584245791021",
                    "service_id": "svc-uuid-1",
                    "staff_id": "stf-uuid-1",
                    "datetime_start": "2026-08-10T21:45:00+00:00",
                },
            }],
        ),
        ProviderResponse(
            text="",
            tool_calls=[{
                "name": "create_appointment",
                "arguments": {
                    "customer_name": "Carlos Zapata",
                    "customer_phone": "584245791021",
                    "service_id": "svc-uuid-1",
                    "staff_id": "stf-uuid-1",
                    "datetime_start": "2026-08-10T20:45:00+00:00",
                },
            }],
        ),
        ProviderResponse(
            text="¡Listo! Tu cita quedó agendada para las 4:45 pm. ID: appt-ok-1",
        ),
    ]

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    appt_resp = MagicMock()
    appt_resp.status_code = 201
    appt_resp.json.return_value = {"id": "appt-ok-1", "status": "CONFIRMED"}
    mock_http.post = AsyncMock(return_value=appt_resp)

    settings = MagicMock()
    settings.gemini_api_key = "fake"
    settings.gemini_model = "gemini-2.0-flash"

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {"id": "appt-ok-1", "status": "CONFIRMED"},
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="quiero el horario de las 5:45pm",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[{"role": "user", "content": "Hola, me llamo Carlos Zapata"}],
                conversation_id="conv-guard-e2e",
                reminder_pending=False,
                config=_config(),
                settings=settings,
                http_client=mock_http,
            )

    # La hora inventada NO se ejecutó jamás; solo se ejecutó la del slot real.
    assert mock_exec.await_count == 1
    executed_args = mock_exec.await_args.args[1]
    assert executed_args["datetime_start"] == "2026-08-10T20:45:00+00:00"

    # El reply es la confirmación del modelo con el slot real.
    reply = result["reply"]
    assert "agendada" in reply.lower()
    assert "appt-ok-1" in reply
    assert result["empty_response"] is False
