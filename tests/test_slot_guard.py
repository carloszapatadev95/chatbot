"""Tests del guard anti-alucinación de slots.

Bug 10-ago-2026: el bot confirmó una cita a las 5:45pm cuando los slots
reales de check_availability terminaban a las 4:45pm. Causa raíz: en la
ruta LLM, create_appointment no validaba datetime_start contra los slots
cacheados. Este guard rechaza esa tool call.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.agent import _datetime_start_matches_stored_slots, _parse_dt_utc


def _slot(dt: str) -> dict:
    return {"index": 1, "staff_id": "stf-uuid-1", "start_time": dt}


STORED = {
    "slots": [
        _slot("2026-08-10T17:00:00+00:00"),
        _slot("2026-08-10T18:15:00+00:00"),
        _slot("2026-08-10T19:30:00+00:00"),
        _slot("2026-08-10T20:45:00+00:00"),
    ],
}


class TestParseDtUtc:
    def test_naive_assumed_utc(self):
        assert _parse_dt_utc("2026-08-10T17:00:00") == datetime(2026, 8, 10, 17, 0, tzinfo=timezone.utc)

    def test_with_offset(self):
        assert _parse_dt_utc("2026-08-10T13:00:00-04:00") == datetime(2026, 8, 10, 17, 0, tzinfo=timezone.utc)

    def test_z_suffix(self):
        assert _parse_dt_utc("2026-08-10T17:00:00Z") == datetime(2026, 8, 10, 17, 0, tzinfo=timezone.utc)

    def test_datetime_obj(self):
        assert _parse_dt_utc(datetime(2026, 8, 10, 17, 0, tzinfo=timezone.utc)) == datetime(2026, 8, 10, 17, 0, tzinfo=timezone.utc)

    def test_none_returns_none(self):
        assert _parse_dt_utc(None) is None

    def test_garbage_returns_none(self):
        assert _parse_dt_utc("no-es-fecha") is None


class TestDatetimeMatchesStoredSlots:
    def test_matches_exact_slot(self):
        assert _datetime_start_matches_stored_slots("2026-08-10T17:00:00+00:00", STORED)

    def test_matches_equivalent_timezone(self):
        # 4:45pm en UTC-4 = 20:45 UTC, que sí está en la grilla
        assert _datetime_start_matches_stored_slots("2026-08-10T16:45:00-04:00", STORED)

    def test_rejects_invented_time(self):
        # 5:45pm en UTC-4 = 21:45 UTC: NO está en la grilla (caso del bug)
        assert not _datetime_start_matches_stored_slots("2026-08-10T21:45:00+00:00", STORED)

    def test_no_stored_slots_returns_false(self):
        assert not _datetime_start_matches_stored_slots("2026-08-10T17:00:00+00:00", None)

    def test_empty_datetime_returns_false(self):
        assert not _datetime_start_matches_stored_slots("", STORED)

    def test_empty_slots_list_returns_false(self):
        assert not _datetime_start_matches_stored_slots("2026-08-10T17:00:00+00:00", {"slots": []})

    def test_naive_datetime_start_matches(self):
        # El modelo a veces manda naive sin offset; debe matchear igual
        assert _datetime_start_matches_stored_slots("2026-08-10T20:45:00", STORED)
