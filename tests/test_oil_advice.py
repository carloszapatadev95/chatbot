import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.agent import _OIL_ADVICE_CACHE, _filter_shortcut, _oil_advice_shortcut
from app.tools import clear_agent_caches, store_catalog_products


@pytest.fixture(autouse=True)
def _clean():
    clear_agent_caches("c-oil")
    _OIL_ADVICE_CACHE.clear()
    _OIL_ADVICE_CACHE.clear()
    yield
    clear_agent_caches("c-oil")
    _OIL_ADVICE_CACHE.clear()


def test_pregunta_viscosidad_cuando_pide_aceite_sin_especificar():
    out = _oil_advice_shortcut("quiero aceite para mi carro", "c-oil")
    assert out is not None
    assert "viscosidad" in out["reply"].lower()
    assert out.get("order_completed") is False


def test_no_pregunta_si_ya_dio_la_viscosidad():
    assert _oil_advice_shortcut("quiero aceite 15w-40", "c-oil") is None


def test_no_pregunta_por_filtro_ni_cambio_de_aceite():
    assert _oil_advice_shortcut("filtro de aceite", "c-oil") is None
    assert _oil_advice_shortcut("cambio de aceite", "c-oil") is None


def test_no_pregunta_dos_veces():
    assert _oil_advice_shortcut("quiero aceite", "c-oil") is not None
    # ya se preguntó: el turno siguiente no repite
    assert _oil_advice_shortcut("quiero aceite otra vez", "c-oil") is None


def test_filtro_lista_solo_filtros():
    store_catalog_products("c-oil", "t-1", [
        {"id": "p1", "name": "Aceite 15W-40", "price": 10.0, "stock": 5},
        {"id": "p2", "name": "Filtro AOS1040", "price": 3.5, "stock": 4},
        {"id": "p3", "name": "Filtro AOS1394", "price": 3.0, "stock": 2},
    ])
    out = asyncio.run(_filter_shortcut("filtro de aceite", "c-oil", "t-1", AsyncMock()))
    assert out is not None
    assert "Filtro AOS1040" in out["reply"] and "Filtro AOS1394" in out["reply"]
    assert "Aceite 15W-40" not in out["reply"]


def test_filtro_no_dispara_si_solo_habla_de_aceite():
    assert asyncio.run(_filter_shortcut("quiero aceite", "c-oil")) is None
