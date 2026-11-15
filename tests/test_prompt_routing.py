from app.agent import _build_system_prompt, _WEEKDAYS_ES


def test_temporal_anchor_inyecta_fecha_real_dinamica():
    prompt = _build_system_prompt({"business_model": "hybrid"})
    assert "DATO DE TIEMPO REAL" in prompt
    assert "DATO DE TIEMPO REAL" in prompt
    assert "MES EN CURSO" in prompt
    assert "Hoy es" in prompt
    assert any(day in prompt for day in _WEEKDAYS_ES)
    assert "de septiembre" in prompt or "2026" in prompt


def test_temporal_anchor_respeta_la_zona_del_tenant():
    prompt = _build_system_prompt(
        {"business_model": "services", "tenant_timezone": "America/Caracas"}
    )
    assert "America/Caracas" in prompt


def test_hybrid_prompt_incluye_enrutamiento_de_intencion():
    prompt = _build_system_prompt(
        {"business_model": "hybrid", "tenant_timezone": "America/Caracas"}
    )
    assert "REGLA DE ENRUTAMIENTO DE INTENCIÓN" in prompt
    assert "search_catalog" in prompt
    assert "check_availability" in prompt
    assert "aceites" in prompt or "repuestos" in prompt


def test_enrutamiento_solo_para_hybrid():
    retail = _build_system_prompt({"business_model": "retail"})
    services = _build_system_prompt({"business_model": "services"})
    assert "REGLA DE ENRUTAMIENTO DE INTENCIÓN" not in retail
    assert "REGLA DE ENRUTAMIENTO DE INTENCIÓN" not in services
    assert "DATO DE TIEMPO REAL" in retail
    assert "DATO DE TIEMPO REAL" in services