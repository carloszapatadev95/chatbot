from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.agent import (
    _detect_confirmation,
    _detect_manage_intent,
    _detect_negation,
    _future_appointments,
    _is_booking_request,
    _is_greeting_or_smalltalk,
    _try_direct_manage,
    _try_direct_book,
)
from app.tools import (
    store_manage,
    store_appointments,
    get_manage_pending,
    store_slots,
)


APPT_LIST = [
    {
        "id": "appt-1",
        "service": "Consulta General",
        "staff_name": "Dr. Pérez",
        "start_time": "2026-08-12T10:00:00+00:00",
    },
    {
        "id": "appt-2",
        "service": "Revisión General",
        "staff_name": "Mec. Torres",
        "start_time": "2026-08-03T12:00:00+00:00",
    },
]


def ctx_with_intent():
    return [{"role": "user", "content": "Hola, quiero cancelar mi cita"}]


@pytest.mark.asyncio
async def test_manage_shortcut_selects_appointment_for_cancel():
    store_appointments("conv-m1", "tenant-1", APPT_LIST)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_manage(
        message="1",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=ctx_with_intent(),
        conversation_id="conv-m1",
        http_client=mock_client,
    )

    assert result is not None
    assert "¿Confirmas que deseas cancelar" in result["reply"]
    assert "Consulta General" in result["reply"]
    pending = get_manage_pending("conv-m1")
    assert pending is not None
    assert pending["type"] == "CANCEL_CONFIRM"
    assert pending["appointment_id"] == "appt-1"
    mock_client.post.assert_not_called()
    store_manage("conv-m1", None)


@pytest.mark.asyncio
async def test_manage_shortcut_cancel_confirmation_executes_tool():
    store_appointments("conv-m2", "tenant-1", APPT_LIST)
    store_manage("conv-m2", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-2",
        "label": "Revisión General",
        "tenant_id": "tenant-1",
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    done = {"action": "CANCEL", "done": True, "appointment_id": "appt-2", "status": "CANCELLED"}
    with patch("app.agent.execute_tool", new=AsyncMock(return_value={"result": done, "duration_ms": 12})):
        result = await _try_direct_manage(
            message="sí",
            tenant_id="tenant-1",
            customer_phone="+525512345678",
            customer_id="cust-1",
            context=ctx_with_intent(),
            conversation_id="conv-m2",
            http_client=mock_client,
        )

    assert result is not None
    assert "cancelada" in result["reply"].lower()
    assert get_manage_pending("conv-m2") is None
    store_manage("conv-m2", None)


@pytest.mark.asyncio
async def test_manage_shortcut_reschedule_selects_appointment_and_asks_date():
    store_appointments("conv-m3", "tenant-1", APPT_LIST)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    ctx = [{"role": "user", "content": "quiero reagendar mi cita"}]
    result = await _try_direct_manage(
        message="1",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=ctx,
        conversation_id="conv-m3",
        http_client=mock_client,
    )

    assert result is not None
    assert "quiere" in result["reply"].lower()
    assert "fecha" in result["reply"].lower()
    pending = get_manage_pending("conv-m3")
    assert pending is not None
    assert pending["type"] == "RESCHEDULE_DATE"
    assert pending["appointment_id"] == "appt-1"
    assert pending["service_id"] is None  # no se pasan service_id si no vienen
    store_manage("conv-m3", None)


@pytest.mark.asyncio
async def test_manage_shortcut_reschedule_slot_selection_executes_tool():
    store_appointments("conv-m4", "tenant-1", APPT_LIST)
    store_manage("conv-m4", {
        "type": "RESCHEDULE_DATE",
        "appointment_id": "appt-1",
        "service_id": "svc-1",
        "staff_id": "stf-1",
        "label": "Consulta General",
        "tenant_id": "tenant-1",
    })
    store_slots(
        conversation_id="conv-m4",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[
            {"index": 1, "start_time": "2026-08-15T15:00:00+00:00"},
            {"index": 2, "start_time": "2026-08-15T16:00:00+00:00"},
        ],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    done = {
        "action": "RESCHEDULE", "done": True,
        "appointment_id": "appt-1",
        "new_start_time": "2026-08-15T15:00:00+00:00",
        "status": "CONFIRMED",
    }
    with patch("app.agent.execute_tool", new=AsyncMock(return_value={"result": done, "duration_ms": 12})) as m:
        ctx = [{"role": "user", "content": "quiero reagendar mi cita"}]
        result = await _try_direct_manage(
            message="1",
            tenant_id="tenant-1",
            customer_phone="+525512345678",
            customer_id="cust-1",
            context=ctx,
            conversation_id="conv-m4",
            http_client=mock_client,
        )

    assert result is not None
    assert "reprogramada" in result["reply"].lower()
    # La tool debe haberse llamado con el appointment_id y el slot real.
    args = m.call_args[0]
    assert args[0] == "reschedule_or_cancel_appointment"
    assert args[1] == {
        "action": "RESCHEDULE",
        "appointment_id": "appt-1",
        "new_datetime_start": "2026-08-15T15:00:00+00:00",
    }
    assert get_manage_pending("conv-m4") is None
    store_manage("conv-m4", None)


@pytest.mark.asyncio
async def test_manage_shortcut_negation_keeps_appointment():
    store_appointments("conv-m5", "tenant-1", APPT_LIST)
    store_manage("conv-m5", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-2",
        "label": "Revisión General",
        "tenant_id": "tenant-1",
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_manage(
        message="no",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=ctx_with_intent(),
        conversation_id="conv-m5",
        http_client=mock_client,
    )

    assert result is not None
    assert "ningún cambio" in result["reply"]
    assert get_manage_pending("conv-m5") is None
    store_manage("conv-m5", None)


@pytest.mark.asyncio
async def test_manage_shortcut_reschedule_rejects_booked_slot_via_tool_error():
    """Si la tool devuelve error (slot ya ocupado), el atajo NO confirma la
    reprogramación: muestra el detail y no marca done."""
    store_appointments("conv-m6", "tenant-1", APPT_LIST)
    store_manage("conv-m6", {
        "type": "RESCHEDULE_DATE",
        "appointment_id": "appt-1",
        "service_id": "svc-1",
        "staff_id": "stf-1",
        "label": "Consulta General",
        "tenant_id": "tenant-1",
    })
    store_slots(
        conversation_id="conv-m6",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[{"index": 1, "start_time": "2026-08-15T15:00:00+00:00"}],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    err = {
        "action": "RESCHEDULE", "done": False, "appointment_id": "appt-1",
        "error": {"code": "booking-conflict", "detail": "Ese horario ya está ocupado."},
    }
    with patch("app.agent.execute_tool", new=AsyncMock(return_value={"result": err, "duration_ms": 12})):
        ctx = [{"role": "user", "content": "quiero reagendar mi cita"}]
        result = await _try_direct_manage(
            message="1",
            tenant_id="tenant-1",
            customer_phone="+525512345678",
            customer_id="cust-1",
            context=ctx,
            conversation_id="conv-m6",
            http_client=mock_client,
        )

    assert result is not None
    assert "ocupado" in result["reply"]
    assert "reprogramada" not in result["reply"].lower()
    store_manage("conv-m6", None)


@pytest.mark.parametrize("msg,expected", [
    ("sí", True), ("si", True), ("confirmo", True), ("ok", True), ("dale", True),
    ("claro que sí", True), ("sí, cancela", True), ("no", False), ("hola", False),
    ("sí por favor", False), ("", False), ("quiero otra fecha", False),
])
def test_detect_confirmation(msg, expected):
    assert _detect_confirmation(msg) is expected


@pytest.mark.parametrize("msg,expected", [
    ("no", True), ("no quiero", True), ("mejor no", True), ("no canceles", True),
    ("sí", False), ("no puedo ir", False), ("", False),
])
def test_detect_negation(msg, expected):
    assert _detect_negation(msg) is expected


@pytest.mark.asyncio
async def test_direct_book_skipped_when_manage_intent_active():
    """En un flujo de gestión de citas el '1/2/3' NO dispara create_appointment."""
    store_slots(
        conversation_id="conv-b1",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[{"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"}],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_book(
        message="1",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[{"role": "user", "content": "quiero cancelar mi cita"}],
        conversation_id="conv-b1",
        http_client=mock_client,
    )
    assert result is None
    mock_client.post.assert_not_called()


def test_greeting_breaks_sticky_manage_intent():
    """'hola' tras una gestión previa NO debe re-listar las citas."""
    assert _detect_manage_intent(
        "hola", [{"role": "user", "content": "quiero cancelar mi cita"}]
    ) is None
    assert _detect_manage_intent(
        "buenas, que tal", [{"role": "user", "content": "quiero reagendar"}]
    ) is None
    assert _detect_manage_intent(
        "gracias", [{"role": "user", "content": "quiero ver mis citas"}]
    ) is None


def test_greeting_with_manage_phrase_still_detected():
    """'hola quiero cancelar' es gestión (frase explícita), no un saludo."""
    assert _detect_manage_intent(
        "hola quiero cancelar mi cita", []
    ) == "CANCEL"
    assert _detect_manage_intent(
        "hola, puedo reagendar mi cita?", []
    ) == "RESCHEDULE"


def test_confirmations_survive_greeting_filter():
    """'ok'/'sí' como respuesta a confirmación no se tratan como saludo."""
    assert _detect_manage_intent(
        "ok", [{"role": "user", "content": "quiero cancelar mi cita"}]
    ) == "CANCEL"
    assert _detect_manage_intent(
        "sí", [{"role": "user", "content": "quiero cancelar mi cita"}]
    ) == "CANCEL"
    assert _detect_manage_intent(
        "1", [{"role": "user", "content": "quiero reagendar"}]
    ) == "RESCHEDULE"


@pytest.mark.parametrize("msg,expected", [
    ("hola", True), ("hola!", True), ("buenas tardes", True), ("que tal", True),
    ("gracias", True), ("ok", True), ("", False), ("quiero cancelar mi cita", False),
    ("2", False), ("sí", False),
])
def test_is_greeting_or_smalltalk(msg, expected):
    assert _is_greeting_or_smalltalk(msg) is expected


def test_future_appointments_filtra_citas_pasadas():
    future = [
        {"id": "a-f", "start_time": "2099-01-01T10:00:00+00:00"},
        {"id": "a-f2", "start_time": "2099-06-01T15:00:00+00:00"},
    ]
    past = [
        {"id": "a-p1", "start_time": "2020-01-01T10:00:00+00:00"},
        {"id": "a-p2", "start_time": "2026-08-03T12:00:00+00:00"},
    ]
    assert [a["id"] for a in _future_appointments(future)] == ["a-f", "a-f2"]
    assert [a["id"] for a in _future_appointments(past)] == []
    assert [a["id"] for a in _future_appointments(future + past)] == ["a-f", "a-f2"]


@pytest.mark.asyncio
async def test_manage_shortcut_solo_ofrece_citas_futuras_para_cancelar():
    mixed = [
        {"id": "appt-f1", "service": "Consulta General", "staff_name": "Dr. Pérez",
         "start_time": "2026-08-12T10:00:00+00:00"},
        {"id": "appt-f2", "service": "Limpieza", "staff_name": "Dra. López",
         "start_time": "2026-08-20T09:00:00+00:00"},
        {"id": "appt-p1", "service": "Revisión General", "staff_name": "Mec. Torres",
         "start_time": "2026-08-03T12:00:00+00:00"},
    ]
    store_appointments("conv-m7", "tenant-1", mixed)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_manage(
        message="quiero cancelar mi cita",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[],
        conversation_id="conv-m7",
        http_client=mock_client,
    )

    assert result is not None
    assert "1. Consulta General" in result["reply"]
    assert "2. Limpieza" in result["reply"]
    assert "Revisión General" not in result["reply"]
    assert "3." not in result["reply"]
    store_manage("conv-m7", None)


@pytest.mark.asyncio
async def test_manage_shortcut_no_ofrece_pasada_seleccionada_para_reagendar():
    store_appointments("conv-m8", "tenant-1", APPT_LIST)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_manage(
        message="2",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[{"role": "user", "content": "quiero reagendar mi cita"}],
        conversation_id="conv-m8",
        http_client=mock_client,
    )

    assert result is None
    assert get_manage_pending("conv-m8") is None
    store_manage("conv-m8", None)


@pytest.mark.asyncio
async def test_manage_shortcut_todas_pasadas_responde_sin_futuras():
    only_past = [{"id": "appt-9", "service": "Consulta", "staff_name": "Dr. Pérez",
                  "start_time": "2026-08-03T12:00:00+00:00"}]
    store_appointments("conv-m9", "tenant-1", only_past)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    result = await _try_direct_manage(
        message="quiero cancelar mi cita",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[],
        conversation_id="conv-m9",
        http_client=mock_client,
    )

    assert result is not None
    assert "No tienes citas futuras" in result["reply"]
    store_manage("conv-m9", None)


@pytest.mark.parametrize("msg,expected", [
    ("sí", True), ("si", True), ("sí, agenda una cita", True), ("si agenda una cita", True),
    ("dale, agenda", True), ("quiero agendar una cita", True), ("agenda", True),
    ("reserva", True), ("no", False), ("hola", False), ("2", False),
    ("", False), ("quiero cancelar", False),
])
def test_is_booking_request(msg, expected):
    assert _is_booking_request(msg) is expected


def test_no_future_breaks_sticky_manage_intent():
    """Tras 'no tienes citas futuras' (pending NO_FUTURE), 'sí' NO retoma la
    gestión por sticky: es la confirmación de agendar una cita nueva."""
    store_manage("conv-nf1", {"type": "NO_FUTURE"})
    assert _detect_manage_intent(
        "sí", [{"role": "user", "content": "quiero cancelar mi cita"}], "conv-nf1"
    ) is None
    assert _detect_manage_intent(
        "si agenda una cita", [{"role": "user", "content": "quiero cancelar mi cita"}], "conv-nf1"
    ) is None
    store_manage("conv-nf1", None)


def test_no_future_explicit_manage_restarts_flow():
    """Tras NO_FUTURE, una gestión explícita nueva ('quiero cancelar') limpia el
    marcador y retoma la gestión normalmente."""
    store_manage("conv-nf2", {"type": "NO_FUTURE"})
    assert _detect_manage_intent(
        "quiero cancelar mi cita", [], "conv-nf2"
    ) == "CANCEL"
    assert get_manage_pending("conv-nf2") is None
    store_manage("conv-nf2", None)


def test_negation_without_pending_breaks_sticky_manage_intent():
    """'no' tras ver la lista de citas (LIST o multi-cita, sin pending) NO
    retoma la gestión por sticky: significa 'no, ya no quiero verlas'."""
    assert _detect_manage_intent(
        "no", [{"role": "user", "content": "quiero ver mis citas"}], "conv-neg1"
    ) is None
    assert _detect_manage_intent(
        "no quiero", [{"role": "user", "content": "quiero cancelar mi cita"}], "conv-neg1"
    ) is None
    assert _detect_manage_intent(
        "mejor no", [{"role": "user", "content": "quiero reagendar"}], "conv-neg1"
    ) is None
    store_manage("conv-neg1", None)


def test_negation_with_pending_keeps_manage_flow():
    """'no' como respuesta a una confirmación pendiente (CANCEL_CONFIRM) SÍ es
    parte del flujo de gestión: no se rompe el sticky."""
    store_manage("conv-neg2", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-1",
        "label": "Consulta General",
        "tenant_id": "tenant-1",
    })
    assert _detect_manage_intent(
        "no", [{"role": "user", "content": "quiero cancelar mi cita"}], "conv-neg2"
    ) == "CANCEL"
    store_manage("conv-neg2", None)


def test_explicit_booking_breaks_sticky_manage_intent():
    """Un pedido de RESERVA ('quiero agendar', 'agendar una cita', 'qué
    servicios tienen') NO retoma la gestión previa por sticky: no debe
    re-listar las citas aunque el contexto haya hablado de verlas."""
    ctx = [{"role": "user", "content": "quiero ver mis citas"}]
    assert _detect_manage_intent(
        "una cita quiero agendar que servicios tienes", ctx, "conv-book1"
    ) is None
    assert _detect_manage_intent(
        "quiero agendar una cita", ctx, "conv-book1"
    ) is None
    assert _detect_manage_intent(
        "agenda una cita para el viernes", ctx, "conv-book1"
    ) is None
    assert _detect_manage_intent(
        "qué servicios tienen", ctx, "conv-book1"
    ) is None
    assert _detect_manage_intent(
        "sacar una cita por favor", ctx, "conv-book1"
    ) is None
    store_manage("conv-book1", None)


def test_explicit_manage_still_beats_booking():
    """Una gestión explícita ('quiero cancelar mi cita') SÍ gana sobre una
    intención de reserva: el sticky no debe ocultarla ni la reserva taparla."""
    ctx = [{"role": "user", "content": "quiero agendar una cita"}]
    assert _detect_manage_intent(
        "quiero cancelar mi cita", ctx, "conv-book2"
    ) == "CANCEL"
    store_manage("conv-book2", None)


def test_confirmation_shortcut_not_treated_as_booking_in_manage_detector():
    """'sí'/'ok' (confirmación corta) NO son una reserva explícita para el
    detector de gestión: siguen siendo candidatas al sticky de gestión."""
    ctx = [{"role": "user", "content": "quiero cancelar mi cita"}]
    assert _detect_manage_intent(
        "sí", ctx, "conv-book3"
    ) == "CANCEL"
    store_manage("conv-book3", None)


def test_rubro_answer_breaks_sticky_manage_intent():
    """Una respuesta con RUBRO ("Taller", "dental", "estética", "compraventa")
    contesta al 'dime el rubro' del flujo de reserva: no debe re-listar las
    citas por sticky aunque el contexto previo listara citas."""
    ctx = [{"role": "user", "content": "quiero ver mis citas"}]
    assert _detect_manage_intent("Taller", ctx, "conv-rub1") is None
    assert _detect_manage_intent("taller", ctx, "conv-rub1") is None
    assert _detect_manage_intent("dental", ctx, "conv-rub1") is None
    assert _detect_manage_intent("estética", ctx, "conv-rub1") is None
    assert _detect_manage_intent("compraventa", ctx, "conv-rub1") is None
    assert _detect_manage_intent("quiero una cita en el taller", ctx, "conv-rub1") is None
    store_manage("conv-rub1", None)


def test_rubro_with_pending_keeps_manage_flow():
    """Un rubro como respuesta a un flujo de gestión PENDIENTE (CANCEL_CONFIRM)
    NO rompe el sticky: el flujo de confirmación sigue su curso."""
    store_manage("conv-rub2", {
        "type": "CANCEL_CONFIRM",
        "appointment_id": "appt-1",
        "label": "Consulta General",
        "tenant_id": "tenant-1",
    })
    assert _detect_manage_intent(
        "taller", [{"role": "user", "content": "quiero cancelar mi cita"}], "conv-rub2"
    ) == "CANCEL"
    store_manage("conv-rub2", None)


def test_explicit_manage_still_beats_rubro():
    """Una gestión explícita ('quiero cancelar mi cita') gana sobre un rubro:
    'cancelar mi cita en el taller' es gestión, no reserva."""
    ctx = [{"role": "user", "content": "taller"}]
    assert _detect_manage_intent(
        "quiero cancelar mi cita", ctx, "conv-rub3"
    ) == "CANCEL"
    assert _detect_manage_intent(
        "ver mis citas", ctx, "conv-rub3"
    ) == "LIST"
    store_manage("conv-rub3", None)


@pytest.mark.asyncio
async def test_manage_shortcut_todas_pasadas_confirma_agendar_pasa_a_reserva():
    """El flujo completo: todas las citas pasadas → mensaje NO_FUTURE → 'sí' →
    el atajo de gestión devuelve None (el flujo de reserva lo toma)."""
    only_past = [{"id": "appt-10", "service": "Consulta", "staff_name": "Dr. Pérez",
                  "start_time": "2026-08-03T12:00:00+00:00"}]
    store_appointments("conv-nf3", "tenant-1", only_past)
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    first = await _try_direct_manage(
        message="quiero cancelar mi cita",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[],
        conversation_id="conv-nf3",
        http_client=mock_client,
    )
    assert first is not None
    assert "No tienes citas futuras" in first["reply"]
    assert get_manage_pending("conv-nf3") is not None
    assert get_manage_pending("conv-nf3")["type"] == "NO_FUTURE"

    second = await _try_direct_manage(
        message="sí",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[{"role": "assistant", "content": first["reply"]}],
        conversation_id="conv-nf3",
        http_client=mock_client,
    )
    assert second is None
    assert get_manage_pending("conv-nf3") is None
    store_manage("conv-nf3", None)