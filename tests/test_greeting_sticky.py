from __future__ import annotations

import asyncio

import pytest

from app.agent import _is_clean_greeting
from app.config import Settings
from app.tools import get_stored_slots, store_slots

TENANT = "taller_01"
CONV = "conv-greeting-sticky-test"
SERVICE = "svc-111"
STAFF = "stf-222"


def _seed_slots(conversation_id: str = CONV) -> None:
    store_slots(
        conversation_id,
        TENANT,
        SERVICE,
        STAFF,
        "2026-09-12",
        [{"staff_id": STAFF, "start_time": "2026-09-12T14:00:00+00:00"}],
    )


@pytest.mark.parametrize(
    "message",
    [
        "hola",
        "HOLA",
        "hola!",
        "hola ?",
        "buenos días",
        "buenos dias",
        "buenas tardes",
        "buenas noches",
        "buenas",
        "buen día",
        "hola qué tal",
        "hola que tal",
        "qué tal",
        "que tal",
        "saludos",
        "¿hola cómo estás?",
        "hola como estas",
        "hola, todo bien",
        "hello",
        "holi",
        "   hola  ",
    ],
)
def test_clean_greeting_true_positives(message: str):
    assert _is_clean_greeting(message), f"'{message}' debería ser un saludo limpio"


@pytest.mark.parametrize(
    "message",
    [
        "hola quiero agendar una cita",
        "hola, quiero ver mis citas",
        "hola quiero comprar un filtro",
        "buenos días, me interesa un cambio de aceite",
        "hola quiero cancelar mi cita",
        "quiero agendar",
        "quiero ver mis citas",
        "1",
        "",
        "   ",
        "que precio tienen los frenos",
        "hola me llamo carlos y quiero agendar el cambio de aceite",
        "como estas de precio",
        "buenas tardes, necesito una reparación urgente",
    ],
)
def test_clean_greeting_false_positives(message: str):
    assert not _is_clean_greeting(message), f"'{message}' NO es un saludo limpio"


def test_greeting_shortcircuits_and_clears_sticky(monkeypatch):
    _seed_slots()
    from app import agent

    async def boom(*args, **kwargs):
        raise AssertionError("un saludo limpio no debe llegar al slot direct/LLM")

    monkeypatch.setattr(agent, "provider_factory", boom)
    monkeypatch.setattr(agent, "_try_direct_book", boom)

    out = asyncio.run(agent.process(
        message="hola",
        tenant_id=TENANT,
        customer_id="cust-1",
        customer_phone="584245791021",
        context=[],
        conversation_id=CONV,
        reminder_pending=False,
        config={"tenant_id": TENANT, "business_model": "hybrid"},
        settings=Settings(),
        http_client=None,
    ))

    assert out["reply"] == "¡Hola! ¿En qué puedo ayudarte?"
    # El sticky de reserva (slots/carrito) quedó limpio para el siguiente turno.
    assert get_stored_slots(CONV) is None


def test_greeting_with_intent_goes_through_normal_flow(monkeypatch):
    """"hola quiero agendar una cita" NO es saludo limpio → sigue el flujo."""
    from app import agent

    def boom(*args, **kwargs):
        raise AssertionError("proveedor LLM no debe alcanzarse en este test")

    monkeypatch.setattr(agent, "provider_factory", boom)

    with pytest.raises(AssertionError):
        asyncio.run(agent.process(
            message="hola quiero agendar una cita",
            tenant_id=TENANT,
            customer_id="cust-1",
            customer_phone="584245791021",
            context=[],
            conversation_id=CONV,
            reminder_pending=False,
            config={"tenant_id": TENANT, "business_model": "hybrid",
                    "llm_model_id": 15, "provider_name": "openai",
                    "llm_model_name": "google/gemini-3.6-flash",
                    "resolved_api_key": "test-key"},
            settings=Settings(),
            http_client=None,
        ))


def test_greeting_does_not_break_reminder_pending(monkeypatch):
    """En flujo de recordatorio el saludo NO corta ni limpia el estado."""
    _seed_slots()
    from app import agent

    def boom(*args, **kwargs):
        raise AssertionError("aquí NO aplica el atajo de saludo: reminder activo")

    monkeypatch.setattr(agent, "provider_factory", boom)

    with pytest.raises(AssertionError):
        asyncio.run(agent.process(
            message="hola",
            tenant_id=TENANT,
            customer_id="cust-1",
            customer_phone="584245791021",
            context=[],
            conversation_id=CONV,
            reminder_pending=True,
            config={"tenant_id": TENANT, "business_model": "hybrid"},
            settings=Settings(),
            http_client=None,
        ))
    # El sticky sigue intacto (no se limpió).
    assert get_stored_slots(CONV) is not None