"""Tests del CRUD espontáneo de citas (reagendar/cancelar desde chat libre).

Cubre:
- _detect_manage_intent: LIST/RESCHEDULE/CANCEL/None + sticky con contexto.
- Flujo CANCEL en turnos separados (listar -> confirmar -> ejecutar tool).
- Flujo RESCHEDULE con slot-guard: la hora inventada se rechaza y se obliga
  a usar un slot real de check_availability.
- Listado sin citas: respuesta amable sin ejecutar tools de gestión.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import _detect_manage_intent, process
from app.providers.base import ProviderResponse
from app.tools import store_slots, store_appointments, store_manage
from app.tools import get_manage_pending, clear_stored_appointments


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


class TestDetectManageIntent:
    def test_list_intent(self):
        assert _detect_manage_intent("¿qué citas tengo?") == "LIST"

    def test_reschedule_intent(self):
        assert _detect_manage_intent("quiero reagendar mi cita") == "RESCHEDULE"

    def test_cancel_intent(self):
        assert _detect_manage_intent("quiero cancelar mi cita") == "CANCEL"

    def test_cancel_spoken(self):
        assert _detect_manage_intent("no voy a poder ir el viernes") == "CANCEL"

    def test_none_for_generic(self):
        assert _detect_manage_intent("hola, ¿cómo estás?") is None

    def test_none_for_booking(self):
        assert _detect_manage_intent("quiero agendar una cita") is None

    def test_sticky_from_context(self):
        ctx = [{"role": "user", "content": "quiero cancelar mi cita"}]
        assert _detect_manage_intent("si", ctx) == "CANCEL"

    def test_short_confirmation_keeps_context_intent(self):
        ctx = [{"role": "user", "content": "quisiera reprogramar"}]
        assert _detect_manage_intent("sí, dale", ctx) == "RESCHEDULE"

    def test_sticky_wins_over_later_generic(self):
        ctx = [
            {"role": "user", "content": "hola"},
            {"role": "user", "content": "quiero ver mis citas"},
        ]
        assert _detect_manage_intent("ok", ctx) == "LIST"


@pytest.mark.asyncio
async def test_manage_cancel_turn1_lists_appointments_and_asks_confirmation():
    """Turno 1: 'quiero cancelar mi cita' con rubro generico. El atajo
    determinista lista las citas con get_customer_appointments (sin depender del
    LLM) y, con un solo match, pide confirmación (no ejecuta CANCEL todavía)."""
    mock_provider = AsyncMock()

    mock_http = AsyncMock(spec=httpx.AsyncClient)

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "appointments": [{
                    "id": "appt-1",
                    "service": "Depilación",
                    "staff_name": "Est. Carolina",
                    "start_time": "2026-08-14T16:00:00+00:00",
                    "status": "CONFIRMED",
                }],
                "total": 1,
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="quiero cancelar mi cita",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-crud-1",
                reminder_pending=False,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
            )

    # get_customer_appointments se ejecutó con el customer_id del request.
    assert mock_exec.await_count == 1
    assert mock_exec.await_args.args[0] == "get_customer_appointments"
    assert mock_exec.await_args.args[5] == "cust-1"
    # El atajo pide confirmación, no ejecutó CANCEL todavía.
    assert "confirm" in result["reply"].lower()
    assert "cancel" in result["reply"].lower()
    # El LLM no participó en este turno.
    mock_provider.generate.assert_not_called()
    clear_stored_appointments("conv-crud-1")
    store_manage("conv-crud-1", None)


@pytest.mark.asyncio
async def test_manage_cancel_turn2_executes_tool_and_confirms():
    """Turno 2: el cliente confirma la cancelación. Con sticky intent (contexto
    previo de gestión) el atajo determinista ejecuta la tool CANCEL y confirma
    solo con done:true. El LLM no participa."""
    store_appointments("conv-crud-2", "clinic_dent_01", [{
        "id": "appt-1",
        "service": "Depilación",
        "staff_name": "Est. Carolina",
        "start_time": "2026-08-14T16:00:00+00:00",
        "status": "CONFIRMED",
    }])
    store_manage("conv-crud-2", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-1",
        "label": "Depilación",
        "tenant_id": "clinic_dent_01",
    })

    mock_provider = AsyncMock()
    mock_http = AsyncMock(spec=httpx.AsyncClient)

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "CANCEL",
                "done": True,
                "appointment_id": "appt-1",
                "status": "CANCELLED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="sí",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[{"role": "user", "content": "quiero cancelar mi cita"}],
                conversation_id="conv-crud-2",
                reminder_pending=False,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
            )

    assert mock_exec.await_count == 1
    executed_args = mock_exec.await_args.args[1]
    assert executed_args["action"] == "CANCEL"
    assert executed_args["appointment_id"] == "appt-1"
    assert "cancelada" in result["reply"].lower()
    assert get_manage_pending("conv-crud-2") is None
    store_manage("conv-crud-2", None)


@pytest.mark.asyncio
async def test_manage_cancel_tool_error_reports_detail():
    """Si la tool devuelve error de negocio (ej: ventana de cancelación), el
    agente no confirma la cancelación y muestra el detail."""
    store_appointments("conv-crud-3", "clinic_dent_01", [{
        "id": "appt-1",
        "service": "Depilación",
        "staff_name": "Est. Carolina",
        "start_time": "2026-08-14T16:00:00+00:00",
        "status": "CONFIRMED",
    }])
    store_manage("conv-crud-3", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-1",
        "label": "Depilación",
        "tenant_id": "clinic_dent_01",
    })

    mock_http = AsyncMock(spec=httpx.AsyncClient)

    with patch("app.agent.execute_tool", new=AsyncMock(return_value={
        "result": {
            "action": "CANCEL",
            "done": False,
            "appointment_id": "appt-1",
            "error": {
                "code": "cancellation_window",
                "detail": "Tu cita está a menos de 12 horas.",
            },
        },
        "duration_ms": 5,
        "error": None,
    })) as mock_exec:
        result = await process(
            message="sí",
            tenant_id="clinic_dent_01",
            customer_id="cust-1",
            customer_phone="584245791021",
            context=[{"role": "user", "content": "quiero cancelar mi cita"}],
            conversation_id="conv-crud-3",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=mock_http,
        )

    assert mock_exec.await_count == 1
    assert "12 horas" in result["reply"]
    assert "cancelada." not in result["reply"].lower() or "no pude" in result["reply"].lower()
    store_manage("conv-crud-3", None)


@pytest.mark.asyncio
async def test_manage_reschedule_slot_guard_rejects_invented_time():
    """RESCHEDULE en chat libre: si hay slots cacheados, new_datetime_start
    debe ser un slot real. La hora inventada se rechaza y se fuerza usar el
    slot real (extensión del guard del bug 10-ago-2026)."""
    store_slots(
        conversation_id="conv-crud-4",
        tenant_id="clinic_dent_01",
        service_id="svc-uuid-1",
        staff_id="stf-uuid-1",
        slots=[
            {"index": 1, "staff_id": "stf-uuid-1", "start_time": "2026-08-10T17:00:00+00:00"},
            {"index": 2, "staff_id": "stf-uuid-1", "start_time": "2026-08-10T20:45:00+00:00"},
        ],
    )

    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = [
        # Iteración 1: inventa una hora que NO está en la grilla.
        ProviderResponse(
            text="",
            tool_calls=[{
                "name": "reschedule_or_cancel_appointment",
                "arguments": {
                    "appointment_id": "appt-1",
                    "action": "RESCHEDULE",
                    "new_datetime_start": "2026-08-10T21:45:00+00:00",
                },
            }],
        ),
        # Iteración 2: usa el slot real.
        ProviderResponse(
            text="",
            tool_calls=[{
                "name": "reschedule_or_cancel_appointment",
                "arguments": {
                    "appointment_id": "appt-1",
                    "action": "RESCHEDULE",
                    "new_datetime_start": "2026-08-10T20:45:00+00:00",
                },
            }],
        ),
        ProviderResponse(
            text="✅ Tu cita fue reagendada para el lunes 4:45 pm.",
        ),
    ]

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "RESCHEDULE",
                "done": True,
                "appointment_id": "appt-1",
                "new_start_time": "2026-08-10T20:45:00+00:00",
                "status": "CONFIRMED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="reagenda mi cita para el lunes en la tarde",
                tenant_id="clinic_dent_01",
                customer_id=None,
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-crud-4",
                reminder_pending=False,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
            )

    # Solo se ejecutó la tool una vez, con el slot REAL (no el inventado).
    assert mock_exec.await_count == 1
    executed_args = mock_exec.await_args.args[1]
    assert executed_args["new_datetime_start"] == "2026-08-10T20:45:00+00:00"
    assert "reagendada" in result["reply"].lower()


@pytest.mark.asyncio
async def test_manage_list_empty_appointments_friendly():
    """Si el cliente no tiene citas, el agente responde amable y no intenta
    gestionar ninguna (get_customer_appointments devuelve lista vacía)."""
    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = [
        ProviderResponse(
            text="",
            tool_calls=[{"name": "get_customer_appointments", "arguments": {}}],
        ),
        ProviderResponse(
            text="No tienes citas agendadas. ¿Quieres agendar una?",
        ),
    ]

    mock_http = AsyncMock(spec=httpx.AsyncClient)

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "appointments": [],
                "total": 0,
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="¿qué citas tengo?",
                tenant_id="clinic_dent_01",
                customer_id="cust-1",
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-crud-5",
                reminder_pending=False,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
            )

    # El atajo determinista lista con get_customer_appointments y, al estar
    # vacía, responde amable sin pasar por el LLM.
    assert mock_exec.await_count == 1
    assert mock_exec.await_args.args[0] == "get_customer_appointments"
    assert "no tienes citas" in result["reply"].lower()
    mock_provider.generate.assert_not_called()
    clear_stored_appointments("conv-crud-5")


@pytest.mark.asyncio
async def test_manage_hallucination_cancel_forces_tool():
    """Anti-alucinación en chat libre: el modelo afirma 'cita cancelada' sin
    ejecutar la tool -> se fuerza iteración correctiva; solo confirma si la
    tool devuelve done:true."""
    mock_provider = AsyncMock()
    mock_provider.generate.side_effect = [
        # Iteración 1: alucina la cancelación sin tool.
        ProviderResponse(text="Tu cita ha sido cancelada correctamente."),
        # Iteración 2: tras la corrección, ejecuta la tool.
        ProviderResponse(
            text="",
            tool_calls=[{
                "name": "reschedule_or_cancel_appointment",
                "arguments": {"appointment_id": "appt-1", "action": "CANCEL"},
            }],
        ),
        # Iteración 3: confirmación final.
        ProviderResponse(text="Listo, tu cita quedó cancelada."),
    ]

    mock_http = AsyncMock(spec=httpx.AsyncClient)
    settings = _settings()

    with patch("app.agent.provider_factory", return_value=mock_provider):
        with patch("app.agent.execute_tool", new=AsyncMock(return_value={
            "result": {
                "action": "CANCEL",
                "done": True,
                "appointment_id": "appt-1",
                "status": "CANCELLED",
            },
            "duration_ms": 5,
            "error": None,
        })) as mock_exec:
            result = await process(
                message="cancela mi cita",
                tenant_id="clinic_dent_01",
                customer_id=None,
                customer_phone="584245791021",
                context=[],
                conversation_id="conv-crud-6",
                reminder_pending=False,
                config=_config(),
                settings=_settings(),
                http_client=mock_http,
            )

    assert mock_exec.await_count == 1
    assert mock_exec.await_args.args[1]["action"] == "CANCEL"
    assert "cancelada" in result["reply"].lower()
