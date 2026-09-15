from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import _build_system_prompt
from app.tools import _friendly_local_time, execute_tool, get_stored_slots

TENANT = "clinic_dent_01"
CONV = "conv-friendly-tz"


def _mock_availability_client(slots: list[dict]):
    client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"slots": slots, "date": "2026-09-11"}
    client.post = AsyncMock(return_value=resp)
    return client


@pytest.mark.parametrize(
    "start,tz,expected",
    [
        ("2026-09-11T18:15:00Z", "America/Caracas", "02:15 PM"),
        ("2026-09-11T18:15:00Z", "UTC", "06:15 PM"),
        ("2026-09-11T02:15:00-04:00", "America/Caracas", "02:15 AM"),
        ("no-parseable", "America/Caracas", "no-parseable"),
    ],
)
def test_friendly_local_time(start, tz, expected):
    assert _friendly_local_time(start, tz) == expected


@pytest.mark.asyncio
async def test_check_availability_decorates_slots_and_keeps_cache_utc():
    client = _mock_availability_client([
        {"staff_id": "stf-1", "staff_name": "Dra Rios", "start_time": "2026-09-11T18:15:00Z",
         "end_time": "2026-09-11T19:15:00Z"},
    ])

    result = await execute_tool(
        "check_availability",
        {"service_id": "svc-1", "date": "2026-09-11"},
        TENANT,
        client,
        conversation_id=CONV,
        tenant_tz="America/Caracas",
    )

    assert result["error"] is None
    slots = result["result"]["slots"]
    assert len(slots) == 1
    # Al LLM se le "mastica" la hora local...
    assert slots[0]["friendly_local_time"] == "02:15 PM"
    # ...pero el slot original NO se modifica (seguimos en UTC).
    assert slots[0]["start_time"] == "2026-09-11T18:15:00Z"

    # El cache del atajo determinista sigue en Z, idéntico al slot raw.
    stored = get_stored_slots(CONV)
    assert stored is not None
    assert stored["slots"][0]["start_time"] == "2026-09-11T18:15:00Z"
    assert stored["slots"][0]["staff_id"] == "stf-1"
    assert "friendly_local_time" not in stored["slots"][0]


@pytest.mark.asyncio
async def test_check_availability_defaults_to_utc_without_tenant_tz():
    client = _mock_availability_client([
        {"staff_id": "stf-1", "start_time": "2026-09-11T18:15:00Z"},
    ])

    result = await execute_tool(
        "check_availability",
        {"service_id": "svc-1", "date": "2026-09-11"},
        TENANT,
        client,
        conversation_id="conv-no-tz",
    )
    assert result["result"]["slots"][0]["friendly_local_time"] == "06:15 PM"


@pytest.mark.asyncio
async def test_check_availability_muestra_y_cachea_en_orden_cronologico():
    """Regresión 11-sep-2026: la API agrupa los slots por staff (6 de Torres +
    8 de Ríos); display_slots (lo que ve el LLM, que numera para el cliente) y
    el cache (que usa el atajo determinista) DEBEN compartir el MISMO orden
    cronológico ASC, o la selección número N agendaría otra hora/staff."""
    client = _mock_availability_client([
        {"staff_id": "stf-rios", "staff_name": "Mec. Ríos", "start_time": "2026-09-12T12:55:00+00:00",
         "end_time": "2026-09-12T13:40:00+00:00"},
        {"staff_id": "stf-torres", "staff_name": "Mec. Torres", "start_time": "2026-09-12T12:40:00+00:00",
         "end_time": "2026-09-12T13:25:00+00:00"},
        {"staff_id": "stf-rios", "staff_name": "Mec. Ríos", "start_time": "2026-09-12T13:55:00+00:00",
         "end_time": "2026-09-12T14:40:00+00:00"},
        {"staff_id": "stf-torres", "staff_name": "Mec. Torres", "start_time": "2026-09-12T13:40:00+00:00",
         "end_time": "2026-09-12T14:25:00+00:00"},
        {"staff_id": "stf-rios", "staff_name": "Mec. Ríos", "start_time": "2026-09-12T14:55:00+00:00",
         "end_time": "2026-09-12T15:40:00+00:00"},
    ])

    result = await execute_tool(
        "check_availability",
        {"service_id": "svc-aceite", "date": "2026-09-12"},
        TENANT,
        client,
        conversation_id="conv-ord-slot",
        tenant_tz="America/Caracas",
    )

    display_times = [s["start_time"] for s in result["result"]["slots"]]
    assert display_times == [
        "2026-09-12T12:40:00+00:00",
        "2026-09-12T12:55:00+00:00",
        "2026-09-12T13:40:00+00:00",
        "2026-09-12T13:55:00+00:00",
        "2026-09-12T14:55:00+00:00",
    ]

    stored = get_stored_slots("conv-ord-slot")
    assert [s["start_time"] for s in stored["slots"]] == [
        "2026-09-12T12:40:00Z",
        "2026-09-12T12:55:00Z",
        "2026-09-12T13:40:00Z",
        "2026-09-12T13:55:00Z",
        "2026-09-12T14:55:00Z",
    ]
    # El 5º hueco visible ('10:55 AM' local, Ríos) mapea al 5º del cache.
    assert stored["slots"][4]["staff_id"] == "stf-rios"
    assert result["result"]["slots"][4]["friendly_local_time"] == "10:55 AM"


def test_system_prompt_incluye_regla_de_zona_horaria():
    prompt = _build_system_prompt({"tenant_timezone": "America/Caracas"})
    assert "REGLA DE ZONA HORARIA" in prompt
    assert "friendly_local_time" in prompt
    assert "start_time" in prompt
    # Retail no agenda citas: la regla de slots no aplica.
    retail = _build_system_prompt({"business_model": "retail"})
    assert "REGLA DE ZONA HORARIA" not in retail