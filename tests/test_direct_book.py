from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.agent import _parse_slot_selection
from app.tools import get_stored_slots, store_slots

TENANT = "clinic_dent_01"
CONV = "conv-direct-book-test"
SERVICE = "svc-111"
STAFF = "stf-222"


def test_store_slots_sorts_chronologically_interleaved_staff() -> None:
    """El cache debe ordenar los slots cronológicamente (ASC UTC) aunque la API
    los devuelva agrupados por staff. Regresión 11-sep-2026: el LLM muestra una
    lista intercalada ('08:40 T., 08:55 R., 09:40 T., 09:55 R., 10:55 R.') pero
    el cache preservaba el orden de la API (6 de Torres + 8 de Ríos) → la
    selección '5' agendaba el 5º slot de la agrupación (otra hora/staff)."""
    store_slots(
        CONV,
        TENANT,
        SERVICE,
        None,
        "2026-09-12",
        [
            {"staff_id": "stf-rios", "start_time": "2026-09-12T12:55:00+00:00"},
            {"staff_id": "stf-torres", "start_time": "2026-09-12T12:40:00+00:00"},
            {"staff_id": "stf-torres", "start_time": "2026-09-12T13:40:00+00:00"},
            {"staff_id": "stf-rios", "start_time": "2026-09-12T13:55:00+00:00"},
            {"staff_id": "stf-rios", "start_time": "2026-09-12T14:55:00+00:00"},
        ],
    )
    entry = get_stored_slots(CONV)
    start_times = [s["start_time"] for s in entry["slots"]]
    assert start_times == [
        "2026-09-12T12:40:00Z",
        "2026-09-12T12:55:00Z",
        "2026-09-12T13:40:00Z",
        "2026-09-12T13:55:00Z",
        "2026-09-12T14:55:00Z",
    ]
    # La selección '5' ahora mapea EXACTO al 5º cronológico (Ríos 14:55Z, que es
    # el '10:55 AM' que el humano vio), no al 4º slot de la agrupación.
    assert entry["slots"][4]["staff_id"] == "stf-rios"
    assert entry["slots"][4]["start_time"] == "2026-09-12T14:55:00Z"


def _seed_slots(conversation_id: str = CONV, tenant_id: str = TENANT) -> None:
    store_slots(
        conversation_id,
        tenant_id,
        SERVICE,
        STAFF,
        "2026-09-11",
        [
            {"staff_id": STAFF, "start_time": "2026-09-11T14:00:00+00:00"},
            {"start_time": "2026-09-11T15:00:00+00:00"},
        ],
    )


@pytest.mark.parametrize(
    "message,expected",
    [
        ("1", (1, "")),
        ("el 2", (2, "")),
        ("opción 2", (2, "")),
        ("opcion 3", (3, "")),
        ("la primera", (1, "")),
        ("segundo", (2, "")),
        ("1 Carlos Zapata", (1, "Carlos Zapata")),
        ("el 1 carlos", (1, "carlos")),
        ("num 4", (4, "")),
        ("5", (5, "")),
        # A prueba de balas: puntuación, saltos de línea y basura tras el
        # número NUNCA abortan el atajo — el número inicial manda.
        ("1.", (1, "")),
        ("1-", (1, "")),
        ("1 .", (1, "")),
        ("opción 2.", (2, "")),
        ("1. \nCarlos Zapata", (1, "Carlos Zapata")),
        ("1\ncarlos zapata", (1, "carlos zapata")),
        ("1 mecnico rios carlos zapata", (1, "")),
        ("1 con el mecanico rios", (1, "")),
        ("1 de 3", (1, "")),
        ("1 carlos, ellos", (1, "carlos")),
        ("2, por favor", (2, "")),
        ("¿3?", (3, "")),
        ("1 - carlos zapata", (1, "carlos zapata")),
    ],
)
def test_parse_slot_selection_true_positives(message: str, expected):
    assert _parse_slot_selection(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "las 2 pm",
        "hora 2",
        "2 am",
        "12:30",
        "a las 3",
        "turno 2",
        "2007",
        "quiero la 2",
        "40",
        "hola",
        "",
        "   ",
        "quiero cambiar el aceite",
    ],
)
def test_parse_slot_selection_false_positives(message: str):
    assert _parse_slot_selection(message) is None


def test_direct_book_uses_exact_cached_slot(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(
        tool_name, arguments, tenant_id, http_client, customer_phone=None,
        customer_id=None, conversation_id=None, tenant_tz=None,
    ):
        executed["args"] = dict(arguments)
        return {
            "result": {
                "done": True,
                "appointment_id": "appt-999",
                "booking_code": "483920",
                "appointment": {"id": "appt-999", "status": "PENDING_PAYMENT"},
            },
            "duration_ms": 12,
            "error": None,
        }

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)

    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone="584245791021",
        customer_id="cust-1",
        context=[{"role": "user", "content": "quiero agendar una cita"}],
        conversation_id=CONV,
        business_model="services",
        tenant_tz="America/Caracas",
        http_client=None,
    ))

    assert out is not None
    assert out["booking_success"] is True
    assert "Código de cita: 483920" in out["reply"]
    assert "appt-999" not in out["reply"]
    assert out["tool_calls"][0]["tool"] == "create_appointment"
    # El datetime_start debe ser EXACTO al slot 1 normalizado del cache (ocurre
    # sin LLM, imposible una hora inventada).
    assert executed["args"]["datetime_start"] == "2026-09-11T14:00:00Z"
    assert executed["args"]["service_id"] == SERVICE
    assert executed["args"]["staff_id"] == STAFF
    assert executed["args"]["customer_phone"] == "584245791021"
    assert executed["args"]["customer_name"] == "Cliente WhatsApp"


def test_direct_book_name_from_message(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="el 1 carlos zapata",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert executed["args"]["customer_name"] == "Carlos Zapata"
    assert "appt-1" not in out["reply"]


def test_direct_book_name_from_context(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="2",
        tenant_id=TENANT,
        customer_phone="584245791021",
        customer_id=None,
        context=[{"role": "user", "content": "me llamo maria perez"}],
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert executed["args"]["datetime_start"] == "2026-09-11T15:00:00Z"
    assert executed["args"]["customer_name"] == "Maria Perez"


def test_direct_book_junk_tail_uses_context_name(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    # Basura tras el número: el atajo NO aborta; el nombre sale de "me llamo".
    out = asyncio.run(agent._try_direct_book(
        message="1 mecnico rios carlos zapata.",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=[{"role": "user", "content": "me llamo maria perez"}],
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert out["booking_success"] is True
    assert executed["args"]["customer_name"] == "Maria Perez"


def test_direct_book_message_with_newline_and_period(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="2. \nCarlos Zapata",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=[{"role": "user", "content": "quiero agendar"}],
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert out["booking_success"] is True
    assert executed["args"]["datetime_start"] == "2026-09-11T15:00:00Z"
    assert executed["args"]["customer_name"] == "Carlos Zapata"


def test_direct_book_booked_slot_via_shortcut(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {"result": {"done": True}, "duration_ms": 1, "error": None}

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    # "1 carlos, ellos" era un falso positivo antes; ahora se captura (1, "carlos").
    out = asyncio.run(agent._try_direct_book(
        message="1 carlos, ellos",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert out["booking_success"] is True
    assert executed["args"]["customer_name"] == "Carlos"


def test_direct_book_booking_conflict(monkeypatch):
    _seed_slots()
    from app import agent

    async def fake_execute(*args, **kwargs):
        return {
            "result": {"error": {"code": "booking_conflict", "detail": "ya ocupado"}},
            "duration_ms": 3,
            "error": None,
        }

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert out["booking_success"] is False
    assert "ocupado" in out["reply"]


def test_direct_book_tool_error(monkeypatch):
    _seed_slots()
    from app import agent

    async def fake_execute(*args, **kwargs):
        return {"result": None, "duration_ms": 3, "error": "connection refused"}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is not None
    assert out["booking_success"] is False


def test_direct_book_skips_when_retail(monkeypatch):
    _seed_slots()
    from app import agent

    async def fake_execute(*a, **kw):
        raise AssertionError("execute_tool no debió llamarse")

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="retail",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is None


def test_direct_book_reminder_pending_skips(monkeypatch):
    _seed_slots()
    from app import agent

    async def fake_execute(*a, **kw):
        raise AssertionError("execute_tool no debió llamarse en recordatorio")

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
        reminder_pending=True,
    ))
    assert out is None


def test_direct_book_skips_without_cache_or_wrong_tenant(monkeypatch):
    from app import agent

    async def fake_execute(*a, **kw):
        raise AssertionError("execute_tool no debió llamarse")

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    assert asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id="conv-sin-cache",
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    )) is None

    _seed_slots()
    assert asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id="otro_tenant",
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    )) is None


def test_direct_book_out_of_range_index_skips(monkeypatch):
    _seed_slots()
    from app import agent

    async def fake_execute(*a, **kw):
        raise AssertionError("execute_tool no debió llamarse")

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    # cache tiene 2 slots; pedir el 9 no es reservable directo
    assert asyncio.run(agent._try_direct_book(
        message="9",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    )) is None


# ---------------------------------------------------------------------------
# CASO-06 Fase 2 — seña ONLINE (Stripe): la cita queda PENDING_PAYMENT y el
# reply de éxito entrega el payment_link del checkout (nunca UUIDs). La
# confirmación llega después por webhook, sin intervención del agente.
# ---------------------------------------------------------------------------


def test_direct_book_online_pending_payment_entrega_link(monkeypatch):
    _seed_slots()
    executed: dict = {}

    async def fake_execute(*args, **kwargs):
        executed["args"] = dict(args[1])
        return {
            "result": {
                "done": True,
                "appointment_id": "appt-online-1",
                "booking_code": "112233",
                "appointment": {
                    "id": "appt-online-1",
                    "status": "PENDING_PAYMENT",
                    "payment_link": "https://checkout.stripe.com/pay/cs_test_abc",
                    "payment": {
                        "status": "PENDING",
                        "amount": 15.0,
                        "currency": "USD",
                        "instructions": None,
                    },
                },
            },
            "duration_ms": 12,
            "error": None,
        }

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)

    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone="584245791021",
        customer_id="cust-1",
        context=[{"role": "user", "content": "quiero agendar una cita"}],
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))

    assert out is not None
    assert out["booking_success"] is True
    # El enlace del checkout se entrega VERBATIM (es el que generó Laravel).
    assert "https://checkout.stripe.com/pay/cs_test_abc" in out["reply"]
    assert "Código de cita: 112233" in out["reply"]
    assert "seña de 15.0 USD" in out["reply"]
    assert "se confirma automáticamente" in out["reply"]
    # Jamás se expone el UUID de la cita.
    assert "appt-online-1" not in out["reply"]
    # La confirmación NO se reporta como hecha (booking_success es solo la
    # reserva; el pago queda en curso y el webhook la confirmará).
    assert out["booking_success"] is True


def test_direct_book_online_sin_payment_link_falla_a_local(monkeypatch):
    """PENDING_PAYMENT sin payment_link (checkout online falló en Laravel y el
    provider local tampoco dio instrucciones) → el reply NO inventa un enlace:
    cae al texto genérico de éxito."""

    _seed_slots()

    async def fake_execute(*args, **kwargs):
        return {
            "result": {
                "done": True,
                "appointment_id": "appt-2",
                "booking_code": "445566",
                "appointment": {
                    "id": "appt-2",
                    "status": "PENDING_PAYMENT",
                    "payment_link": None,
                    "payment": None,
                },
            },
            "duration_ms": 12,
            "error": None,
        }

    from app import agent

    monkeypatch.setattr(agent, "execute_tool", fake_execute)

    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone="584245791021",
        customer_id="cust-1",
        context=None,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))

    assert out is not None
    assert "checkout.stripe.com" not in out["reply"]
    assert "seña" not in out["reply"]
    assert "Código de cita: 445566" in out["reply"]

# ---------------------------------------------------------------------------
# Regresión 14-nov-2026: el número de una PREGUNTA DE GESTIÓN no es un slot
# ---------------------------------------------------------------------------
# En vivo: el asistente preguntó "indícame el número de la opción para
# REAGENDAR tu cita" y el cliente respondió "1". _try_direct_book lo interpretó
# como selección de slot del cache y CREÓ UNA CITA NUEVA (código 290997) en vez
# de mover la existente, que quedó intacta.

_MANAGE_CTX = [
    {"role": "user", "content": "903954 reagendar para el 17 a las 9am"},
    {
        "role": "model",
        "content": "1️⃣ 02:00 PM\n2️⃣ 03:00 PM\n\n"
                   "Por favor, indícame el número de la opción que prefieres "
                   "para realizar el cambio de tu cita.",
    },
]


def test_last_assistant_asks_manage_detecta_reagendamiento() -> None:
    from app.agent import _last_assistant_asks_manage

    assert _last_assistant_asks_manage(_MANAGE_CTX) is True
    # Laravel manda los turnos del bot como role="model"
    assert _last_assistant_asks_manage(
        [{"role": "model", "content": "¿Deseas reagendarla o cancelarla?"}]
    ) is True
    # Una lista de slots normal NO es gestión
    assert _last_assistant_asks_manage(
        [{"role": "model", "content": "1️⃣ 09:00 AM — Dr. Pérez\n2️⃣ 10:00 AM — Dra. Ríos"}]
    ) is False
    assert _last_assistant_asks_manage(None) is False


def test_direct_book_skips_when_last_turn_is_reschedule_question(monkeypatch):
    """Un '1' tras una pregunta de reagendamiento NO reserva: debe continuar el
    LLM con reschedule_or_cancel_appointment."""
    _seed_slots()
    from app import agent

    async def fake_execute(*a, **kw):
        raise AssertionError("execute_tool no debió llamarse: no es una reserva nueva")

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = asyncio.run(agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=_MANAGE_CTX,
        conversation_id=CONV,
        business_model="services",
        tenant_tz="UTC",
        http_client=None,
    ))
    assert out is None


def test_slot_selection_pending_false_tras_pregunta_de_gestion(monkeypatch):
    """El estado 'slot pending' es un falso positivo en flujo de gestión: si no,
    fuerza la reserva (force_slot=True) y se salta el guard."""
    _seed_slots()
    from app import agent

    assert agent._slot_selection_pending(
        "services", CONV, TENANT, "1", False, context=_MANAGE_CTX
    ) is False
    # Sin la pregunta de gestión, el mismo "1" sí es slot pendiente
    assert agent._slot_selection_pending(
        "services", CONV, TENANT, "1", False, context=None
    ) is True
