from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import _detect_slot_selection
from app.tools import store_slots, get_stored_slots


@pytest.mark.parametrize("msg,expected", [
    ("1", 1),
    ("2", 2),
    ("3", 3),
    ("el 1", 1),
    ("la 2", 2),
    ("opción 3", 3),
    ("opcion 1", 1),
    ("primera", 1),
    ("segunda", 2),
    ("tercera", 3),
    ("primer", 1),
    ("segundo", 2),
    ("la primera", 1),
    ("el segundo", 2),
    ("1 am", 1),
    ("2 pm", 2),
    ("  3  ", 3),
    ("turno 1", 1),
    ("n° 2", 2),
    ("numero 3", 3),
])
def test_detect_slot_selection_valid(msg, expected):
    assert _detect_slot_selection(msg) == expected


@pytest.mark.parametrize("msg", [
    "",
    None,
    "hola",
    "agendar cita",
    "9:00 am por favor",
    "el primer viernes del mes",
    "mi nombre es Carlos",
    "quiero cancelar",
    "0",
    "21",  # fuera de rango permitido (1-20)
    "abc 1 def",
    "1 y 2",
])
def test_detect_slot_selection_invalid(msg):
    assert _detect_slot_selection(msg) is None


@pytest.mark.asyncio
async def test_direct_book_uses_cached_slot():
    """Si hay slots cacheados y el cliente responde '1', el agente dispara
    create_appointment con el primer slot sin pasar por el LLM."""
    from app.agent import _try_direct_book

    store_slots(
        conversation_id="conv-1",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[
            {"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"},
            {"index": 2, "staff_id": "stf-1", "start_time": "2026-08-03T16:00:00+00:00"},
        ],
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    appt_resp = MagicMock()
    appt_resp.status_code = 201
    appt_resp.json.return_value = {"id": "appt-xyz", "status": "CONFIRMED"}
    mock_client.post = AsyncMock(return_value=appt_resp)

    result = await _try_direct_book(
        message="1",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=[{"role": "user", "content": "Hola, me llamo Carlos"}],
        conversation_id="conv-1",
        http_client=mock_client,
    )

    assert result is not None
    assert result["error"] is None
    res = result["result"]
    assert res["id"] == "appt-xyz"
    # Verificar que el phone y lang blade datetime_start pasados son los del slot
    call_args = mock_client.post.call_args
    payload = call_args.kwargs.get("json") or call_args[1].get("json")
    assert payload["datetime_start"] == "2026-08-03T15:00:00+00:00"
    assert payload["staff_id"] == "stf-1"
    assert payload["service_id"] == "svc-1"
    # El nombre del cliente se infiere del contexto
    assert payload["customer_name"] == "Carlos"


@pytest.mark.asyncio
async def test_direct_book_returns_none_when_no_cache():
    from app.agent import _try_direct_book
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await _try_direct_book(
        message="1",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=None,
        conversation_id="conv-no-cache",
        http_client=mock_client,
    )
    assert result is None
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_direct_book_returns_none_when_message_is_not_selection():
    from app.agent import _try_direct_book
    store_slots(
        conversation_id="conv-2",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[{"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"}],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await _try_direct_book(
        message="hola, quiero agendar",
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=None,
        conversation_id="conv-2",
        http_client=mock_client,
    )
    assert result is None
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_direct_book_returns_none_when_index_out_of_range():
    from app.agent import _try_direct_book
    store_slots(
        conversation_id="conv-3",
        tenant_id="tenant-1",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[{"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"}],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await _try_direct_book(
        message="5",  # solo hay 1 slot
        tenant_id="tenant-1",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=None,
        conversation_id="conv-3",
        http_client=mock_client,
    )
    assert result is None
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_direct_book_returns_none_when_tenant_mismatch():
    from app.agent import _try_direct_book
    store_slots(
        conversation_id="conv-4",
        tenant_id="tenant-A",
        service_id="svc-1",
        staff_id="stf-1",
        slots=[{"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"}],
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await _try_direct_book(
        message="1",
        tenant_id="tenant-B",
        customer_phone="+525512345678",
        customer_id="cust-1",
        context=None,
        conversation_id="conv-4",
        http_client=mock_client,
    )
    assert result is None
    mock_client.post.assert_not_called()


def test_store_and_get_slots():
    """Cachea y recupera slots por conversation_id."""
    slots = [{"index": 1, "staff_id": "stf-1", "start_time": "2026-08-03T15:00:00+00:00"}]
    store_slots(
        conversation_id="test-store",
        tenant_id="t1",
        service_id="s1",
        staff_id="stf-1",
        slots=slots,
    )
    stored = get_stored_slots("test-store")
    assert stored is not None
    assert stored["tenant_id"] == "t1"
    assert stored["service_id"] == "s1"
    assert stored["staff_id"] == "stf-1"
    assert stored["slots"] == slots


def test_get_stored_slots_returns_none_without_conversation_id():
    assert get_stored_slots(None) is None
