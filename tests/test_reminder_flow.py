"""Tests E2E CASO-04: flujo de confirmación/reagendamiento/cancelación al
responder a un recordatorio 24h/2h.

- "1"/confirmación: el agente responde CONFIRM sin llamar tools y reporta
  reminder_action="CONFIRM" para que Laravel actualice confirmed_at.
- "3"/cancelación: el agente llama reschedule_or_cancel_appointment (CANCEL)
  y reporta reminder_action="CANCEL".
- Mensaje ambiguo en contexto de recordatorio: el agente NO agrega otra cita
  (el atajo direct-book se omite con reminder_pending=True).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import process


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


def _settings() -> MagicMock:
    settings = MagicMock()
    settings.gemini_api_key = "fake"
    settings.gemini_model = "gemini-2.0-flash"
    return settings


@pytest.mark.asyncio
async def test_reminder_confirm_returns_without_tools():
    """Respuesta '1' a un recordatorio: CONFIRM, sin tools, sin LLM."""
    mock_provider = AsyncMock()
    mock_http = AsyncMock(spec=httpx.AsyncClient)

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock()) as mock_exec:
            result = await process(
                message="1",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-1",
                reminder_pending=True,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    assert result["reminder_action"] == "CONFIRM"
    assert result["reply"]
    assert "confirmada" in result["reply"].lower()
    assert result["tool_calls"] == []
    # El LLM nunca se invocó para una confirmación simple.
    mock_provider.generate.assert_not_awaited()
    mock_exec.assert_not_awaited()


@pytest.mark.asyncio
async def test_reminder_cancel_delegates_to_llm_with_appointment_id():
    """Respuesta '3' a un recordatorio: el agente delega al LLM y este llama
    reschedule_or_cancel_appointment(action=CANCEL) con el appointment_id."""
    mock_provider = AsyncMock()
    mock_provider.generate.return_value = MagicMock(
        text="Tu cita ha sido cancelada correctamente.",
        tool_calls=[{
            "name": "reschedule_or_cancel_appointment",
            "arguments": {
                "appointment_id": "appt-rem-1",
                "action": "CANCEL",
                "reason": "el cliente respondió 3 al recordatorio",
            },
        }],
        reasoning_content=None,
    )

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "CANCEL",
                "done": True,
                "appointment_id": "appt-rem-1",
                "status": "CANCELLED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="3",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-2",
                reminder_pending=True,
                config=_config(),
                settings=settings,
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    assert result["reminder_action"] == "CANCEL"
    # La tool se ejecutó con CANCEL + el appointment_id del recordatorio.
    assert mock_exec.await_count >= 1
    executed_args = mock_exec.await_args.args[1]
    assert executed_args["action"] == "CANCEL"
    assert executed_args["appointment_id"] == "appt-rem-1"


@pytest.mark.asyncio
async def test_reminder_reschedule_delegates_to_llm():
    """Respuesta '2' a un recordatorio: el agente delega al LLM y este llama
    reschedule_or_cancel_appointment(action=RESCHEDULE)."""
    mock_provider = AsyncMock()
    mock_provider.generate.return_value = MagicMock(
        text="Vamos a reprogramar tu cita.",
        tool_calls=[{
            "name": "reschedule_or_cancel_appointment",
            "arguments": {
                "appointment_id": "appt-rem-1",
                "action": "RESCHEDULE",
                "new_datetime_start": "2026-08-20T15:00:00+00:00",
            },
        }],
        reasoning_content=None,
    )

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "RESCHEDULE",
                "done": True,
                "appointment_id": "appt-rem-1",
                "new_start_time": "2026-08-20T15:00:00+00:00",
                "status": "CONFIRMED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="2",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-3",
                reminder_pending=True,
                config=_config(),
                settings=settings,
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    assert result["reminder_action"] == "RESCHEDULE"
    assert mock_exec.await_count >= 1
    executed_args = mock_exec.await_args.args[1]
    assert executed_args["action"] == "RESCHEDULE"
    assert executed_args["appointment_id"] == "appt-rem-1"


@pytest.mark.asyncio
async def test_reminder_does_not_trigger_direct_book_shortcut():
    """Con reminder_pending=True el atajo direct-book (agendar cita nueva por
    '1/2/3') NO debe dispararse aunque haya slots cacheados."""
    from app.tools import store_slots

    store_slots(
        conversation_id="conv-rem-4",
        tenant_id="clinic_dent_01",
        service_id="svc-uuid-1",
        staff_id="stf-uuid-1",
        slots=[{
            "index": 1,
            "staff_id": "stf-uuid-1",
            "start_time": "2026-08-10T17:00:00+00:00",
        }],
    )

    mock_provider = AsyncMock()
    mock_provider.generate.return_value = MagicMock(
        text="¡Perfecto! Tu cita ha sido confirmada con éxito.",
        tool_calls=[],
        reasoning_content=None,
    )
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {"id": "appt-nueva-1", "status": "CONFIRMED"},
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="1",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-4",
                reminder_pending=True,
                config=_config(),
                settings=settings,
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    # No se creó ninguna cita nueva.
    assert result["reminder_action"] == "CONFIRM"
    mock_exec.assert_not_awaited()


@pytest.mark.asyncio
async def test_reminder_cancel_hallucination_forced_to_tool():
    """El modelo afirma 'cita cancelada' sin llamar la tool: el guard debe
    forzar iteración correctiva y solo reportar CANCEL si la tool se ejecuta."""
    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = [
        # Iteración 1: alucina la cancelación (sin tool call).
        MagicMock(text="Tu cita ha sido cancelada correctamente.", tool_calls=[], reasoning_content=None),
        # Iteración 2: tras la corrección, llama la tool CANCEL.
        MagicMock(
            text="",
            tool_calls=[{
                "name": "reschedule_or_cancel_appointment",
                "arguments": {"appointment_id": "appt-rem-1", "action": "CANCEL"},
            }],
            reasoning_content=None,
        ),
        # Iteración 3: confirmación final.
        MagicMock(text="Listo, tu cita quedó cancelada.", tool_calls=[], reasoning_content=None),
    ]

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "CANCEL",
                "done": True,
                "appointment_id": "appt-rem-1",
                "status": "CANCELLED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="3",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-5",
                reminder_pending=True,
                config=_config(),
                settings=settings,
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    assert result["reminder_action"] == "CANCEL"
    assert mock_exec.await_count == 1
    assert mock_exec.await_args.args[1]["action"] == "CANCEL"


@pytest.mark.asyncio
async def test_reminder_cancel_hallucination_fallback_when_tool_never_called():
    """El modelo insiste en alucinar la cancelación sin llamar la tool: el
    guard final debe reemplazar con fallback honesto y NO reportar la acción."""
    mock_provider = AsyncMock()
    mock_provider.generate.return_value = MagicMock(
        text="Tu cita ha sido cancelada correctamente. Que tengas buen día.",
        tool_calls=[],
        reasoning_content=None,
    )

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock()) as mock_exec:
            result = await process(
                message="3",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-rem-6",
                reminder_pending=True,
                config=_config(),
                settings=settings,
                http_client=mock_http,
                reminder_appointment_id="appt-rem-1",
            )

    assert result["reminder_action"] is None
    assert "No pude procesar" in result["reply"]
    mock_exec.assert_not_awaited()
