from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.tools import execute_tool


@pytest.mark.asyncio
async def test_execute_tool_get_services_and_staff():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    svc_resp = MagicMock()
    svc_resp.status_code = 200
    svc_resp.json.return_value = [
        {"id": "svc-1", "name": "Limpieza", "duration_minutes": 45, "price": 45.0}
    ]

    staff_resp = MagicMock()
    staff_resp.status_code = 200
    staff_resp.json.return_value = [
        {"id": "stf-1", "name": "Dra. Elena", "is_active": True}
    ]

    mock_client.get = AsyncMock(side_effect=[svc_resp, staff_resp])

    result = await execute_tool(
        "get_services_and_staff", {}, "test-tenant", mock_client
    )

    assert result["error"] is None
    assert result["result"]["services"] is not None
    assert result["result"]["staff"] is not None
    assert result["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_execute_tool_check_availability():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    avail_resp = MagicMock()
    avail_resp.status_code = 200
    avail_resp.json.return_value = {
        "date": "2025-10-25",
        "slots": [{"staff_id": "stf-1", "start_time": "2025-10-25T10:00:00"}],
    }
    mock_client.post = AsyncMock(return_value=avail_resp)

    result = await execute_tool(
        "check_availability",
        {"service_id": "svc-1", "date": "2025-10-25"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    assert "slots" in result["result"]


@pytest.mark.asyncio
async def test_execute_tool_create_appointment():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    appt_resp = MagicMock()
    appt_resp.status_code = 201
    appt_resp.json.return_value = {
        "id": "appt-123",
        "status": "CONFIRMED",
    }
    mock_client.post = AsyncMock(return_value=appt_resp)

    result = await execute_tool(
        "create_appointment",
        {
            "customer_phone": "+525512345678",
            "customer_name": "María Giménez",
            "service_id": "svc-1",
            "staff_id": "stf-1",
            "datetime_start": "2025-10-25T15:30:00",
        },
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    assert result["result"]["status"] == "CONFIRMED"


@pytest.mark.asyncio
async def test_execute_tool_cancel_appointment():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    cancel_resp = MagicMock()
    cancel_resp.status_code = 204
    cancel_resp.json.return_value = {}
    mock_client.delete = AsyncMock(return_value=cancel_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {"action": "CANCEL", "appointment_id": "appt-123", "reason": " Cliente canceló"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None


@pytest.mark.asyncio
async def test_execute_tool_reschedule_appointment():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    patch_resp = MagicMock()
    patch_resp.status_code = 200
    patch_resp.json.return_value = {"id": "appt-123", "status": "CONFIRMED"}
    mock_client.patch = AsyncMock(return_value=patch_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {
            "action": "RESCHEDULE",
            "appointment_id": "appt-123",
            "new_datetime_start": "2025-10-26T10:00:00",
        },
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None


@pytest.mark.asyncio
async def test_execute_tool_get_customer_appointments():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    appts_resp = MagicMock()
    appts_resp.status_code = 200
    appts_resp.json.return_value = {
        "appointments": [
            {
                "id": "appt-1",
                "service_id": "svc-1",
                "service": "Limpieza",
                "staff_name": "Dra. Elena",
                "start_time": "2026-08-12T14:00:00+00:00",
                "status": "CONFIRMED",
            }
        ],
        "total": 1,
    }
    mock_client.get = AsyncMock(return_value=appts_resp)

    result = await execute_tool(
        "get_customer_appointments",
        {"future_only": True},
        "test-tenant",
        mock_client,
        customer_id="cust-1",
    )

    assert result["error"] is None
    assert result["result"]["total"] == 1
    assert result["result"]["appointments"][0]["id"] == "appt-1"
    # La URL incluye el customer_id y el query param future_only SOLO cuando es
    # truthy (se envía "1", válido para Laravel boolean). No se envía "false"
    # (Laravel rechaza 422 la cadena "false") ni cuando es False/omitido.
    called_url = mock_client.get.await_args.args[0]
    assert "/customers/cust-1/appointments" in called_url
    assert mock_client.get.await_args.kwargs["params"]["future_only"] == "1"

    # future_only Falsy/omitido -> el param NO viaja (devuelve todas las citas).
    mock_client.get.reset_mock()
    await execute_tool(
        "get_customer_appointments", {"future_only": False}, "test-tenant",
        mock_client, customer_id="cust-1",
    )
    mock_client.get.assert_awaited_once()
    assert "future_only" not in (mock_client.get.await_args.kwargs.get("params") or {})


@pytest.mark.asyncio
async def test_execute_tool_get_customer_appointments_sin_customer_id():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "get_customer_appointments",
        {},
        "test-tenant",
        mock_client,
    )
    assert result["error"] is None
    assert result["result"]["appointments"] == []
    assert result["result"]["error"]["code"] == "missing_customer"
    mock_client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_tool_get_customer_appointments_error_404():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    err_resp = MagicMock()
    err_resp.status_code = 404
    err_resp.json.return_value = {
        "type": "https://chatbot-whashat.com/problem/customer-not-found",
        "detail": "No existe un cliente con ese ID en este tenant.",
    }
    mock_client.get = AsyncMock(return_value=err_resp)

    result = await execute_tool(
        "get_customer_appointments",
        {},
        "test-tenant",
        mock_client,
        customer_id="cust-no-existe",
    )

    assert result["error"] is None
    assert result["result"]["appointments"] == []
    assert result["result"]["total"] == 0
    assert result["result"]["error"]["code"] == "customer_not_found"


@pytest.mark.asyncio
async def test_execute_tool_cancel_appointment_normalized_200():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    cancel_resp = MagicMock()
    cancel_resp.status_code = 200
    cancel_resp.json.return_value = {
        "cancelled": True,
        "appointment_id": "appt-123",
        "status": "CANCELLED",
    }
    mock_client.delete = AsyncMock(return_value=cancel_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {"action": "CANCEL", "appointment_id": "appt-123", "reason": " Cliente canceló"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    rr = result["result"]
    assert rr["action"] == "CANCEL"
    assert rr["done"] is True
    assert rr["appointment_id"] == "appt-123"
    assert rr["status"] == "CANCELLED"


@pytest.mark.asyncio
async def test_execute_tool_reschedule_appointment_normalized():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    patch_resp = MagicMock()
    patch_resp.status_code = 200
    patch_resp.json.return_value = {
        "id": "appt-123",
        "start_time": "2026-08-20T15:00:00+00:00",
        "status": "CONFIRMED",
    }
    mock_client.patch = AsyncMock(return_value=patch_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {
            "action": "RESCHEDULE",
            "appointment_id": "appt-123",
            "new_datetime_start": "2026-08-20T15:00:00+00:00",
        },
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    rr = result["result"]
    assert rr["action"] == "RESCHEDULE"
    assert rr["done"] is True
    assert rr["appointment_id"] == "appt-123"
    assert rr["new_start_time"] == "2026-08-20T15:00:00+00:00"


@pytest.mark.asyncio
async def test_execute_tool_cancel_already_cancelled_409():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    err_resp = MagicMock()
    err_resp.status_code = 409
    err_resp.json.return_value = {
        "type": "https://chatbot-whashat.com/problem/already-cancelled",
        "detail": "La cita ya estaba cancelada.",
    }
    mock_client.delete = AsyncMock(return_value=err_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {"action": "CANCEL", "appointment_id": "appt-123"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    rr = result["result"]
    assert rr["done"] is False
    assert rr["error"]["code"] == "already_cancelled"
    assert "ya estaba cancelada" in rr["error"]["detail"]


@pytest.mark.asyncio
async def test_execute_tool_cancel_window_422():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    err_resp = MagicMock()
    err_resp.status_code = 422
    err_resp.json.return_value = {
        "type": "https://chatbot-whashat.com/problem/cancellation-window",
        "detail": "Tu cita está a menos de 12 horas.",
    }
    mock_client.delete = AsyncMock(return_value=err_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {"action": "CANCEL", "appointment_id": "appt-123"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    rr = result["result"]
    assert rr["done"] is False
    assert rr["error"]["code"] == "cancellation_window"


@pytest.mark.asyncio
async def test_execute_tool_reschedule_past_appointment_422():
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    err_resp = MagicMock()
    err_resp.status_code = 422
    err_resp.json.return_value = {
        "type": "https://chatbot-whashat.com/problem/booking-rule-violation",
        "detail": "No se puede reagendar una cita que ya pasó.",
        "errors": {"code": "PAST_APPOINTMENT"},
    }
    mock_client.patch = AsyncMock(return_value=err_resp)

    result = await execute_tool(
        "reschedule_or_cancel_appointment",
        {"action": "RESCHEDULE", "appointment_id": "appt-123", "new_datetime_start": "2026-08-20T15:00:00+00:00"},
        "test-tenant",
        mock_client,
    )

    assert result["error"] is None
    rr = result["result"]
    assert rr["done"] is False
    assert rr["error"]["code"] == "past_appointment"
    assert "ya pasó" in rr["error"]["detail"]


@pytest.mark.asyncio
async def test_execute_unknown_tool():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool("unknown_tool", {}, "test", mock_client)
    assert result["error"] is not None
