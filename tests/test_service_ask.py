"""Regresión 15-nov-2026: el cliente pidió horarios SIN nombrar servicio y el
modelo respondió con "Limpieza Dental" arrastrada de un reagendamiento ya
cerrado.

Regla: si no hay una lista de horarios recién mostrada y el mensaje no nombra
ningún servicio, `check_availability` NO puede elegir uno por su cuenta.
"""
from __future__ import annotations

import pytest

from app import agent
from app.tools import clear_services_cache, clear_slots_cache, store_services_cache, store_slots

TENANT = "clinic_dent_01"
CONV = "conv-service-ask"
SERVICES = [
    {"id": "svc-1", "name": "Consulta General"},
    {"id": "svc-2", "name": "Limpieza Dental"},
    {"id": "svc-3", "name": "Extracción"},
]


@pytest.fixture(autouse=True)
def _limpia():
    clear_slots_cache(CONV)
    clear_services_cache(CONV)
    store_services_cache(CONV, TENANT, SERVICES)
    yield
    clear_slots_cache(CONV)
    clear_services_cache(CONV)


def test_pide_horarios_sin_servicio_ni_lista_pide_el_servicio():
    assert agent._availability_needs_service_choice(
        "perdon para el 18 a las 10 am tienes disponobilidad", CONV
    ) is True


def test_con_lista_recién_mostrada_no_pide_el_servicio():
    store_slots(CONV, TENANT, "svc-2", "stf-1", "2026-11-18", [
        {"staff_id": "stf-1", "start_time": "2026-11-18T14:00:00+00:00"},
    ])
    assert agent._availability_needs_service_choice("y el 19 a las 9 am?", CONV) is False


def test_si_el_mensaje_nombra_el_servicio_no_pide_el_servicio():
    assert agent._availability_needs_service_choice(
        "hay disponibilidad para limpieza dental el 19?", CONV
    ) is False


def test_una_pregunta_sin_intencion_de_horarios_no_aplica():
    assert agent._availability_needs_service_choice("hola, buenas tardes", CONV) is False


def test_message_names_service_reconoce_los_tres_servicios():
    assert agent._message_names_service("quiero una limpieza dental", CONV) is True
    assert agent._message_names_service("me duele una muela", CONV) is False


def test_la_fecha_del_cliente_no_trae_el_mes_y_ya_pasó():
    """El ancla temporal debe mandar el día del mes en curso, no el mes siguiente."""
    prompt = agent._temporal_anchor({"tenant_timezone": "America/Caracas"})
    assert "Día sin mes" in prompt
    assert "MES EN CURSO" in prompt
    assert "NO " in prompt and "muevas al mes siguiente" in prompt