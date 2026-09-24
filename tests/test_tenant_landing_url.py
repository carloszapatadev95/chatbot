"""URL de la vitrina pública del tenant (prompt Nivel A/B del catálogo grande).

Bug 23-sep-2026: el work-in-progress refactorizó la URL inline
(f"https://{central_domain}/t/{slug}") a `_get_tenant_landing_url(...)` sin
definirla → NameError → 503 en TODOS los /chat. Además el https:// hardcodeado
era incorrecto para local (CENTRAL_DOMAIN=localhost:8082).
"""
from app.main import _get_tenant_landing_url


def test_local_domain_usa_http_y_conserva_puerto():
    assert _get_tenant_landing_url("localhost:8082", "taller") == "http://localhost:8082/t/taller"


def test_dominio_real_usa_https():
    assert _get_tenant_landing_url("miempresa.com", "taller") == "https://miempresa.com/t/taller"


def test_dominio_ya_con_esquema_no_se_duplica():
    assert _get_tenant_landing_url("http://localhost:8082", "tienda") == "http://localhost:8082/t/tienda"


def test_quita_barra_final_del_dominio():
    assert _get_tenant_landing_url("localhost:8082/", "taller") == "http://localhost:8082/t/taller"


def test_sin_dominio_o_sin_slug_devuelve_vacio():
    assert _get_tenant_landing_url("", "taller") == ""
    assert _get_tenant_landing_url("localhost:8082", "") == ""
    assert _get_tenant_landing_url(None, "taller") == ""