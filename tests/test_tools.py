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
async def test_execute_unknown_tool():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool("unknown_tool", {}, "test", mock_client)
    assert result["error"] is not None
