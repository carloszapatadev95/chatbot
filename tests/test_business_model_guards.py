from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.agent import (
    _business_model,
    _claims_success_without_tool,
    _missing_required_args,
    _slot_guard_rejects,
)
from app.providers.base import ProviderResponse
from app.tools import (
    _datetime_start_matches_stored_slots,
    store_slots,
    schemas_for_business_model,
    _CART_CACHE,
    _SLOT_CACHE,
)

AGENT_NAMES = {
    "services": 6,
    "retail": 6,
    "hybrid": 12,
}

ALL_NAMES = {
    "get_services_and_staff",
    "check_availability",
    "create_appointment",
    "get_customer_appointments",
    "reschedule_or_cancel_appointment",
    "confirm_payment",
    "search_catalog",
    "add_to_cart",
    "checkout_order",
    "get_order",
    "modify_order",
    "cancel_order",
    "get_customer_orders",
    "change_appointment_service",
}


def _decl_names(tools):
    return {fn["name"] for group in tools for fn in group["function_declarations"]}


def test_schemas_for_business_model_services_only_citas():
    tools = schemas_for_business_model("services")
    names = _decl_names(tools)
    assert names == {
        "get_services_and_staff",
        "check_availability",
        "create_appointment",
        "get_customer_appointments",
        "reschedule_or_cancel_appointment",
        "confirm_payment",
        "change_appointment_service",
    }
    assert "search_catalog" not in names


def test_schemas_for_business_model_retail_only_ecommerce():
    names = _decl_names(schemas_for_business_model("retail"))
    assert names == {"search_catalog", "add_to_cart", "checkout_order", "get_order", "modify_order", "cancel_order", "get_customer_orders"}
    assert "create_appointment" not in names


def test_schemas_for_business_model_hybrid_all():
    names = _decl_names(schemas_for_business_model("hybrid"))
    assert names == ALL_NAMES


def test_schemas_for_business_model_unknown_falls_back_services():
    names = _decl_names(schemas_for_business_model("comida"))
    assert names == _decl_names(schemas_for_business_model("services"))


def test_business_model_resolution():
    assert _business_model({}) == "services"
    assert _business_model({"business_model": "retail"}) == "retail"
    assert _business_model({"business_model": "HYBRID"}) == "hybrid"
    assert _business_model({"business_model": "nonsense"}) == "services"


def test_missing_required_args_create_appointment():
    missing = _missing_required_args("create_appointment", {"customer_name": "A"})
    assert "service_id" in missing and "datetime_start" in missing
    assert _missing_required_args(
        "create_appointment",
        {"customer_name": "A", "service_id": "s", "staff_id": "st", "datetime_start": "2026-09-10T14:00:00Z"},
    ) == []


# ---------------------------------------------------------------------------
# Slot Guard (unidad)
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clean_caches():
    _CART_CACHE.clear()
    _SLOT_CACHE.clear()
    yield
    _CART_CACHE.clear()
    _SLOT_CACHE.clear()


def test_slot_cache_rejects_invented_datetime():
    store_slots(
        "conv-s1", "t-1", "svc-1", "stf-1", "2026-09-10",
        [{"staff_id": "stf-1", "staff_name": "Dra", "start_time": "2026-09-10T14:00:00Z",
          "end_time": "2026-09-10T14:45:00Z"}],
    )
    assert _datetime_start_matches_stored_slots(
        "conv-s1", "svc-1", "stf-1", "2026-09-10T14:00:00Z"
    )
    # Hora inventada: no está en los slots reales
    assert not _datetime_start_matches_stored_slots(
        "conv-s1", "svc-1", "stf-1", "2026-09-10T17:45:00Z"
    )
    # Otro servicio no matchea
    assert not _datetime_start_matches_stored_slots(
        "conv-s1", "svc-999", "stf-1", "2026-09-10T14:00:00Z"
    )
    # Sin slots cacheados: rechaza
    assert not _datetime_start_matches_stored_slots(
        "conv-empty", "svc-1", "stf-1", "2026-09-10T14:00:00Z"
    )


def test_slot_cache_accepts_offset_iso():
    store_slots(
        "conv-s2", "t-1", "svc-1", None, "2026-09-10",
        [{"staff_id": "stf-1", "staff_name": "Dr", "start_time": "2026-09-10T10:00:00-04:00",
          "end_time": "2026-09-10T10:45:00-04:00"}],
    )
    # 10:00 -04:00 == 14:00Z (tolerancia 90s)
    assert _datetime_start_matches_stored_slots(
        "conv-s2", "svc-1", None, "2026-09-10T14:00:00Z"
    )
    assert not _datetime_start_matches_stored_slots(
        "conv-s2", "svc-1", None, "2026-09-10T15:00:00Z"
    )


def test_slot_guard_rejects_function():
    store_slots(
        "conv-s3", "t-1", "svc-1", "stf-1", "2026-09-10",
        [{"staff_id": "stf-1", "staff_name": "Dr", "start_time": "2026-09-10T14:00:00Z",
          "end_time": "2026-09-10T14:30:00Z"}],
    )
    ok = {"service_id": "svc-1", "staff_id": "stf-1", "datetime_start": "2026-09-10T14:00:00Z"}
    bad = {"service_id": "svc-1", "staff_id": "stf-1", "datetime_start": "2026-09-10T18:00:00Z"}
    assert not _slot_guard_rejects("conv-s3", "create_appointment", ok)
    assert _slot_guard_rejects("conv-s3", "create_appointment", bad)

    # reschedule con hora inventada
    assert _slot_guard_rejects(
        "conv-s3", "reschedule_or_cancel_appointment",
        {"appointment_id": "x", "action": "RESCHEDULE", "new_datetime_start": "2026-09-11T09:00:00Z"},
    )
    # cancel no requiere slots
    assert not _slot_guard_rejects(
        "conv-s3", "reschedule_or_cancel_appointment",
        {"appointment_id": "x", "action": "CANCEL"},
    )


# ---------------------------------------------------------------------------
# Confirmation Guard (unidad)
# ---------------------------------------------------------------------------
def test_claims_success_services():
    assert _claims_success_without_tool("Tu cita quedó agendada para el jueves.", "services")
    assert _claims_success_without_tool("Perfecto, ya quedó agendada la cita.", "services")
    assert not _claims_success_without_tool("¿Quieres que agende tu cita?", "services")
    assert not _claims_success_without_tool("Claro, te muestro los servicios.", "services")


def test_claims_success_retail():
    assert _claims_success_without_tool("Tu pedido fue confirmado, gracias.", "retail")
    assert _claims_success_without_tool("Listo, tu pedido está creado.", "retail")
    assert not _claims_success_without_tool("Hola, buenas.", "retail")


def test_claims_success_hybrid_matches_both():
    assert _claims_success_without_tool("Tu cita quedó agendada.", "hybrid")
    assert _claims_success_without_tool("Tu pedido fue confirmado.", "hybrid")


# ---------------------------------------------------------------------------
# Integration: agent.process con guards (modelo mockeado, sin LLM real)
# ---------------------------------------------------------------------------
class FakeProvider:
    """Proveedor fake que devuelve respuestas preprogramadas y captura las
    llamadas (system_prompt, tools, history)."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self._responses.pop(0)


def _min_settings():
    from app.config import Settings

    return Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )


def _config(**overrides):
    cfg = {
        "agent_name": "Valeria",
        "tone": "amable",
        "llm_model_id": 1,
        "provider_name": "gemini",
        "model_name": "gemini-2.0-flash-exp",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
    }
    cfg.update(overrides)
    return cfg


async def _run_process(message, config, provider):
    http_client = AsyncMock(spec=httpx.AsyncClient)
    settings = _min_settings()
    with patch("app.agent.provider_factory", return_value=provider), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock, return_value=[0.1] * 4):
        return await _process_impl(
            message=message,
            tenant_id="t-1",
            customer_id=None,
            customer_phone="+584245791021",
            context=[],
            conversation_id="conv-g",
            reminder_pending=False,
            config=config,
            settings=settings,
            http_client=http_client,
        )


from app.agent import process as _process_impl


@pytest.mark.asyncio
async def test_slot_guard_blocks_hallucinated_hour_in_process():
    store_slots(
        "conv-g", "t-1", "svc-1", "stf-1", "2026-09-10",
        [{"staff_id": "stf-1", "staff_name": "Dra", "start_time": "2026-09-10T14:00:00Z",
          "end_time": "2026-09-10T14:45:00Z"}],
    )
    provider = FakeProvider([
        ProviderResponse(text="", tool_calls=[{
            "name": "create_appointment",
            "arguments": {
                "customer_name": "Ana",
                "service_id": "svc-1",
                "staff_id": "stf-1",
                "datetime_start": "2026-09-10T18:00:00Z",  # inventada
            },
        }]),
        ProviderResponse(text="Claro, te muestro los horarios disponibles."),
    ])

    with patch("app.agent.execute_tool", new_callable=AsyncMock) as mock_exec:
        result = await _run_process("quiero agendar", _config(), provider)
        # La tool alucinada jamás se ejecutó
        mock_exec.assert_not_called()

    assert result["reply"] == "Claro, te muestro los horarios disponibles."
    # El correctivo del slot guard llegó al historial del modelo
    corrective = [c["content"] for c in provider.calls[-1]["history"]]
    joined = " ".join(str(c) for c in corrective)
    assert "no puedes agendar" in joined or "check_availability" in joined


@pytest.mark.asyncio
async def test_confirmation_guard_blocks_false_confirmation():
    provider = FakeProvider([
        ProviderResponse(text="Listo, tu cita quedó agendada para el jueves a las 3 pm."),
        ProviderResponse(text="Dime, ¿qué día te conviene para agendar?"),
    ])

    with patch("app.agent.execute_tool", new_callable=AsyncMock) as mock_exec:
        result = await _run_process("quiero agendar", _config(), provider)
        mock_exec.assert_not_called()

    assert "agendada" not in result["reply"]
    corrective = " ".join(
        str(c["content"]) for c in provider.calls[-1]["history"]
    )
    assert "create_appointment" in corrective


@pytest.mark.asyncio
async def test_retail_schema_only_passed_when_retail_model():
    provider = FakeProvider([ProviderResponse(text="Hola")])
    cfg = _config(business_model="retail")
    await _run_process("tienen filtros?", cfg, provider)

    tools = provider.calls[0]["tools"]
    names = _decl_names(tools)
    assert names == {"search_catalog", "add_to_cart", "checkout_order", "get_order", "modify_order", "cancel_order", "get_customer_orders"}
    assert "create_appointment" not in names
    system = provider.calls[0]["system_prompt"]
    assert "VENTA DE PRODUCTOS" in system


@pytest.mark.asyncio
async def test_services_schema_only_passed_when_services_model():
    provider = FakeProvider([ProviderResponse(text="¿Para qué servicio quieres tu cita?")])
    cfg = _config(business_model="services")
    await _run_process("quiero agendar una cita", cfg, provider)

    tools = provider.calls[0]["tools"]
    names = _decl_names(tools)
    assert names == {
        "get_services_and_staff",
        "check_availability",
        "create_appointment",
        "get_customer_appointments",
        "reschedule_or_cancel_appointment",
        "confirm_payment",
        "change_appointment_service",
    }
    assert "search_catalog" not in names
    system = provider.calls[0]["system_prompt"]
    assert "RECEPCIONISTA" in system


@pytest.mark.asyncio
async def test_hybrid_schema_passes_all_tools():
    provider = FakeProvider([ProviderResponse(text="¿Agendas una cita o buscas un producto?")])
    await _run_process("hola, quiero agendar un cambio de aceite", _config(business_model="hybrid"), provider)

    names = _decl_names(provider.calls[0]["tools"])
    assert names == ALL_NAMES