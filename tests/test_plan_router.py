"""Regresión 23-dic-2026 — router determinista de planes (cz-studio).

Caso real de 3 turnos:
  T1 "tengo un empredimieto de bolsos y carteras" → tabla de planes.
  T2 "15 producto" → recomienda Plan Starter ($50, hasta 25 productos).
  T3 "bolsos y accesorios puedes coordinar demo" → debe MANTENER Starter y
     avanzar a coordinar la demo, sin repetir la tabla ni recomendar Negocio.

El catálogo se parsea del ``system_prompt_override`` del tenant (fuente única,
sin precios hardcodeados) y el plan acordado se persiste por
``(tenant_id, conversation_id)``. La persistencia real vive en la BD propia
del Agent Kit (migración 0002); aquí se simula el almacén durable para probar
aislamiento y continuidad sin Postgres.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app import plan_router
from app.agent import process
from app.config import Settings
from app.plan_router import (
    build_plan_state_prompt_section,
    clear_plan_state_cache,
    detect_explicit_plan_selection,
    detect_product_count,
    extract_plan_catalog,
    load_selected_plan_key,
    plan_canonical_line,
    plan_reply_block,
    recommend_plan_for_count,
)
from app.providers.base import ProviderResponse

OVERRIDE = """
Precios y planes (pago único):
- Starter (starter_25): $50.00 pago único — hasta 25 productos (optimización de fotos NO incluida). Ideal para negocios que arrancan.
- Negocio (negocio_50): $85.00 pago único — hasta 50 productos (optimización de fotos incluida; plan recomendado).
- Pro (pro_100): $130.00 pago único — hasta 100 productos (optimización de fotos incluida y estructura lista para escalar).
"""

TABLE_REPLY = (
    "Tenemos 3 planes:\n"
    "* Plan Starter: $50.00 pago único, hasta 25 productos (optimización de fotos NO incluida).\n"
    "* Plan Negocio: $85.00 pago único, hasta 50 productos (optimización de fotos incluida; recomendado).\n"
    "* Plan Pro: $130.00 pago único, hasta 100 productos (optimización de fotos incluida)."
)


class FakeProvider:
    def __init__(self, responses: list[ProviderResponse]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


def _settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://agentkit:agentkit@localhost:5432/agentkit_test",
        tool_base_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )


def _config(**overrides) -> dict:
    cfg = {
        "tenant_id": "cz-studio",
        "agent_name": "Carla",
        "tone": "amable",
        "business_model": "services",
        "provider_name": "gemini",
        "model_name": "gemini-2.0-flash-exp",
        "llm_model_id": 1,
        "temperature": 0.7,
        "max_output_tokens": 512,
        "top_p": 0.95,
        "resolved_api_key": "fake",
        "provider_config": {},
        "system_prompt_override": OVERRIDE,
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def plan_db(monkeypatch):
    """Almacén durable en memoria (simula la tabla conversation_plan_states)."""
    clear_plan_state_cache()
    store: dict[tuple[str, str], str] = {}

    async def fake_load(dsn, tenant_id, key):
        return store.get((tenant_id, key))

    async def fake_persist(dsn, tenant_id, key, plan_key):
        store[(tenant_id, key)] = plan_key

    monkeypatch.setattr(plan_router, "_db_load_plan_key", fake_load)
    monkeypatch.setattr(plan_router, "_db_persist_plan_key", fake_persist)
    yield store
    clear_plan_state_cache()


async def _turn(
    message,
    *,
    tenant_id="cz-studio",
    conv="cart:cz-studio:584245791021",
    context=None,
    config=None,
    provider=None,
    http_client=None,
):
    settings = _settings()
    config = config or _config(tenant_id=tenant_id)
    provider = provider or FakeProvider([ProviderResponse(text="sin LLM")])
    http_client = http_client or AsyncMock(spec=httpx.AsyncClient)
    with patch("app.agent.provider_factory", return_value=provider), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock, return_value=[0.1] * 4), \
         patch("app.agent._try_faq_rag", new_callable=AsyncMock, return_value=None):
        out = await process(
            message=message,
            tenant_id=tenant_id,
            customer_id="cust-1",
            customer_phone="+584245791021",
            context=context,
            conversation_id=conv,
            reminder_pending=False,
            config=config,
            settings=settings,
            http_client=http_client,
        )
    return out, provider, http_client


# ---------------------------------------------------------------------------
# Unit: parser / formatter / detectores
# ---------------------------------------------------------------------------
def test_parsea_catalogo_real_de_cz_studio():
    catalog = extract_plan_catalog(OVERRIDE)
    assert [p.key for p in catalog] == ["starter", "negocio", "pro"]
    starter, negocio, pro = catalog
    assert (starter.name, starter.code, starter.price_usd, starter.capacity) == (
        "Starter", "starter_25", 50.0, 25
    )
    assert starter.photos_optimized is False
    assert (negocio.price_usd, negocio.capacity, negocio.photos_optimized) == (
        85.0, 50, True
    )
    assert (pro.price_usd, pro.capacity, pro.photos_optimized) == (130.0, 100, True)


def test_sin_catalogo_parseable_no_activa_router():
    assert extract_plan_catalog("Eres un asistente de una clínica dental") == []
    assert extract_plan_catalog(None) == []


def test_formato_canonico_unico_para_starter():
    starter = extract_plan_catalog(OVERRIDE)[0]
    line = plan_canonical_line(starter)
    assert "Plan Starter" in line
    assert "$50.00 USD" in line
    assert "pago único" in line
    assert "hasta 25 productos" in line
    assert "optimización de fotos no incluida" in line
    block = plan_reply_block(starter)
    assert "$50.00 USD" in block
    assert "hasta 25 productos" in block
    assert "Optimización de fotos: no incluida" in block
    # Nunca reformula a Negocio/Pro ni a otro precio.
    assert "Negocio" not in block and "$85" not in block and "$130" not in block


@pytest.mark.parametrize(
    "message,expected",
    [
        ("15 producto", 15),
        ("tengo 15 productos", 15),
        ("manejo 40 productos", 40),
        ("son 18 modelos", 18),
        ("tengo un emprendimiento de bolsos y carteras", None),
        ("quiero el plan starter", None),
    ],
)
def test_detect_product_count(message, expected):
    assert detect_product_count(message) == expected


@pytest.mark.parametrize(
    "count,expected",
    [(15, "starter"), (25, "starter"), (26, "negocio"), (50, "negocio"),
     (51, "pro"), (100, "pro"), (101, None)],
)
def test_recomendacion_por_capacidad(count, expected):
    catalog = extract_plan_catalog(OVERRIDE)
    plan = recommend_plan_for_count(catalog, count)
    assert (plan.key if plan else None) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        ("quiero el plan negocio", "negocio"),
        ("me quedo con Starter", "starter"),
        ("mejor el plan pro", "pro"),
        ("quiero adquirir el starter", "starter"),
        ("quiero cambiar al plan negocio", "negocio"),
        ("cámbiame al plan pro", "pro"),
        ("tengo un negocio de bolsos", None),
        ("¿cuál es la diferencia entre plan starter y plan negocio?", None),
        ("¿cuál es el mejor plan starter?", None),
        ("quiero ver el plan negocio", None),
        ("y el plan negocio?", None),
        ("no quiero el plan negocio", None),
        ("cambiar al plan pro", "pro"),
        ("cambiar de plan a Pro", "pro"),
        ("pasar de plan a Negocio", "negocio"),
    ],
)
def test_deteccion_eleccion_explicita(message, expected):
    catalog = extract_plan_catalog(OVERRIDE)
    plan = detect_explicit_plan_selection(message, catalog)
    assert (plan.key if plan else None) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        ("muéstrame los otros planes", True),
        ("qué planes tienen", True),
        ("ver todos los planes", True),
        ("precio de los planes", True),
        ("y los otros?", True),
        ("otros planes?", True),
        ("más planes", True),
        ("¿manejan otros planes?", True),
        ("¿tienen otro plan?", True),
        ("¿cuáles son los otros planes?", True),
        ("quiero el plan negocio", False),
        ("tengo un emprendimiento de bolsos", False),
        ("quiero contratar el plan starter", False),
    ],
)
def test_deteccion_peticion_catalogo(message, expected):
    from app.plan_router import is_plan_catalog_request

    assert is_plan_catalog_request(message) is expected


@pytest.mark.parametrize(
    "message,expected",
    [
        ("demo", True),
        ("coordina una demo", True),
        ("bolsos y accesorios puedes coordinar demo", True),
        ("no quiero demo por ahora", False),
        ("¿qué es la demo?", False),
    ],
)
def test_deteccion_demo_con_plan(message, expected):
    from app.plan_router import is_demo_followup

    assert is_demo_followup(message) is expected


def test_bloque_prompt_vinculante_mantiene_starter():
    starter = extract_plan_catalog(OVERRIDE)[0]
    section = build_plan_state_prompt_section(starter)
    assert "PLAN_STATE" in section
    assert "Plan Starter" in section
    assert "$50.00 USD" in section
    assert "hasta 25 productos" in section
    assert "PROHIBIDO" in section
    # El prompt es ahora genérico, sin nombres específicos hardcodeados
    assert "negocio" not in section.lower() or "subir de plan" in section


# ---------------------------------------------------------------------------
# Integración: caso real de 3 turnos con cz-studio
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_caso_cz_studio_3_turnos_mantiene_starter_y_avanza_a_demo(plan_db):
    # T1: saludo/rubro → va al LLM (no hay plan aún); el LLM muestra la tabla.
    provider = FakeProvider([ProviderResponse(text=TABLE_REPLY)] * 3)
    out1, provider, _ = await _turn(
        "tengo un empredimieto de bolsos y carteras",
        context=[],
        provider=provider,
    )
    assert len(provider.calls) == 1
    assert "Plan Starter" in out1["reply"] and "Plan Negocio" in out1["reply"]
    assert plan_db == {}  # una tabla con 3 planes NO selecciona ninguno

    context_after_t1 = [
        {"role": "user", "content": "tengo un empredimieto de bolsos y carteras"},
        {"role": "assistant", "content": out1["reply"]},
    ]

    # T2: "15 producto" → determinista, Plan Starter, sin LLM.
    provider.calls.clear()
    out2, _, _ = await _turn(
        "15 producto", context=context_after_t1, provider=provider,
    )
    assert len(provider.calls) == 0
    assert "Plan Starter" in out2["reply"]
    assert "$50.00 USD" in out2["reply"]
    assert "hasta 25 productos" in out2["reply"]
    assert "no incluida" in out2["reply"]
    assert "Negocio" not in out2["reply"]
    assert "$85" not in out2["reply"]
    assert plan_db == {("cz-studio", "cart:cz-studio:584245791021"): "starter"}

    context_after_t2 = context_after_t1 + [
        {"role": "user", "content": "15 producto"},
        {"role": "assistant", "content": out2["reply"]},
    ]

    # T3: rubro + demo → determinista, MANTIENE Starter y coordina demo.
    provider.calls.clear()
    http_client = AsyncMock(spec=httpx.AsyncClient)
    out3, _, http_client = await _turn(
        "bolsos y accesorios puedes coordinar demo",
        context=context_after_t2,
        provider=provider,
        http_client=http_client,
    )
    assert len(provider.calls) == 0
    reply3 = out3["reply"]
    assert "Plan Starter" in reply3
    assert "$50.00 USD" in reply3
    assert "hasta 25 productos" in reply3
    assert "demo" in reply3.lower()
    # No repite la tabla ni cambia a Negocio/Pro.
    assert "Plan Negocio" not in reply3
    assert "Plan Pro" not in reply3
    assert "$85" not in reply3 and "$130" not in reply3
    assert "recomendado" not in reply3.lower()
    # Handoff de demo notificado al dueño con el plan acordado.
    http_client.post.assert_awaited()
    post_call = http_client.post.await_args
    assert "/tenants/cz-studio/notifications/handoff" in str(post_call.args[0])
    payload = post_call.kwargs["json"]
    assert payload["event_type"] == "demo_requested"
    assert payload["plan"] == "starter"
    assert payload["plan_key"] == "starter"
    assert payload["customer_phone"] == "+584245791021"
    # Estado sigue en Starter.
    assert plan_db[("cz-studio", "cart:cz-studio:584245791021")] == "starter"


@pytest.mark.asyncio
async def test_deriva_plan_desde_historial_si_bd_no_tiene_estado(plan_db):
    """Auto-sanación: conversación previa al deploy (sin fila en BD) en T3.

    El último mensaje del asistente (T2 real) recomendó un único plan → el
    router lo recupera del historial y no deja que T3 reabra la tabla.
    """
    t2_reply = (
        "¡Hola! Para 15 productos, el plan ideal es nuestro *Plan Starter*: "
        "$50.00 pago único, hasta 25 productos (optimización de fotos NO incluida). "
        "¿Me confirmas tu rubro para coordinar una demo?"
    )
    context = [
        {"role": "user", "content": "tengo un empredimieto de bolsos y carteras"},
        {"role": "assistant", "content": TABLE_REPLY},
        {"role": "user", "content": "15 producto"},
        {"role": "assistant", "content": t2_reply},
    ]
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn(
        "bolsos y accesorios puedes coordinar demo",
        context=context,
        provider=provider,
    )
    assert len(provider.calls) == 0
    assert "Plan Starter" in out["reply"]
    assert "Plan Negocio" not in out["reply"]
    assert plan_db[("cz-studio", "cart:cz-studio:584245791021")] == "starter"


@pytest.mark.asyncio
async def test_mencion_de_rubro_no_pisa_el_plan_y_prompt_lo_blinda(plan_db):
    """Tras acordar Starter, otro turno de rubro (sin demo) va al LLM con el
    bloque PLAN_STATE vinculante; no vuelve a recomendar Negocio."""
    plan_db[("cz-studio", "cart:cz-studio:584245791021")] = "starter"
    provider = FakeProvider([
        ProviderResponse(text="Perfecto, seguimos con tu Plan Starter para tu negocio de bolsos.")
    ])
    out, provider, _ = await _turn(
        "tengo un emprendimiento de bolsos y carteras",
        context=[],
        provider=provider,
    )
    assert len(provider.calls) == 1
    system_prompt = provider.calls[0]["system_prompt"]
    assert "PLAN_STATE" in system_prompt
    assert "Plan Starter" in system_prompt
    assert "$50.00 USD" in system_prompt
    assert "hasta 25 productos" in system_prompt
    assert "PROHIBIDO volver a mostrar la tabla" in system_prompt
    assert plan_db[("cz-studio", "cart:cz-studio:584245791021")] == "starter"
    assert "Plan Starter" in out["reply"]


@pytest.mark.asyncio
async def test_conteo_mayor_a_capacidad_actual_actualiza_plan(plan_db):
    plan_db[("cz-studio", "cart:cz-studio:584245791021")] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn("tengo 40 productos", provider=provider)
    assert len(provider.calls) == 0
    assert "Plan Negocio" in out["reply"]
    assert "$85.00 USD" in out["reply"]
    assert "hasta 50 productos" in out["reply"]
    assert "actualizamos tu plan" in out["reply"]
    assert plan_db[("cz-studio", "cart:cz-studio:584245791021")] == "negocio"


@pytest.mark.asyncio
async def test_conteo_dentro_capacidad_conserva_plan(plan_db):
    plan_db[("cz-studio", "cart:cz-studio:584245791021")] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn("son 20 productos", provider=provider)
    assert len(provider.calls) == 0
    assert "Plan Starter" in out["reply"]
    assert "sigues dentro" in out["reply"]
    assert plan_db[("cz-studio", "cart:cz-studio:584245791021")] == "starter"


@pytest.mark.asyncio
async def test_compra_de_plan_usa_plan_acordado_del_estado(plan_db):
    plan_db[("cz-studio", "cart:cz-studio:584245791021")] = "starter"
    http_client = AsyncMock(spec=httpx.AsyncClient)
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn(
        "quiero contratar el plan", provider=provider, http_client=http_client,
    )
    assert len(provider.calls) == 0
    assert "Starter" in out["reply"]
    http_client.post.assert_awaited()
    payload = http_client.post.await_args.kwargs["json"]
    assert payload["event_type"] == "plan_purchase_requested"
    assert payload["plan"] == "starter"
    assert payload["plan_key"] == "starter"


@pytest.mark.asyncio
async def test_aislamiento_por_tenant_y_rubro(plan_db):
    # Tenant A (cz-studio) acuerda Starter.
    plan_db[("cz-studio", "cart:shared:584245791021")] = "starter"
    # Tenant B (otro negocio services, mismo conversation_id) sin estado:
    # no hereda el plan de A; la mención de demo no debe responder con Starter.
    provider_b = FakeProvider([ProviderResponse(text="Claro, te ayudo con tu consulta.")])
    out_b, provider_b, _ = await _turn(
        "bolsos y accesorios puedes coordinar demo",
        tenant_id="otro-studio",
        conv="cart:shared:584245791021",
        config=_config(tenant_id="otro-studio"),
        provider=provider_b,
    )
    assert len(provider_b.calls) == 1
    assert "Plan Starter" not in out_b["reply"]
    assert ("otro-studio", "cart:shared:584245791021") not in plan_db

    # Tenant A sí conserva su plan para el mismo key de conversación.
    out_a, provider_a, _ = await _turn(
        "bolsos y accesorios puedes coordinar demo",
        tenant_id="cz-studio",
        conv="cart:shared:584245791021",
        provider=FakeProvider([ProviderResponse(text="NO DEBE USARSE")]),
    )
    assert len(provider_a.calls) == 0
    assert "Plan Starter" in out_a["reply"]

    # Un tenant retail con el mismo override NO activa el router de planes.
    provider_retail = FakeProvider([ProviderResponse(text="Respuesta retail normal.")])
    out_retail, provider_retail, _ = await _turn(
        "15 producto",
        tenant_id="retail-x",
        conv="cart:retail-x:584245791021",
        config=_config(tenant_id="retail-x", business_model="retail"),
        provider=provider_retail,
    )
    assert len(provider_retail.calls) == 1
    assert "Plan Starter" not in out_retail["reply"]


@pytest.mark.asyncio
async def test_pedir_otros_planes_muestra_catalogo_canonico_sin_cambiar_starter(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn(
        "muéstrame los otros planes", provider=provider,
    )
    assert len(provider.calls) == 0
    reply = out["reply"]
    assert "Plan Starter" in reply and "$50.00 USD" in reply and "hasta 25 productos" in reply
    assert "Plan Negocio" in reply and "$85.00 USD" in reply and "hasta 50 productos" in reply
    assert "Plan Pro" in reply and "$130.00 USD" in reply and "hasta 100 productos" in reply
    assert "tu plan actual" in reply
    assert "tu plan acordado sigue siendo *plan starter*" in reply.lower()
    assert plan_db[("cz-studio", conv)] == "starter"


@pytest.mark.asyncio
async def test_preguntar_por_otro_plan_informa_sin_pisar_starter(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    for question, expected_plan, expected_price in [
        ("¿cuánto cuesta el plan Negocio?", "Plan Negocio", "$85.00 USD"),
        ("¿qué incluye el plan Pro?", "Plan Pro", "$130.00 USD"),
        ("quiero ver el plan Negocio", "Plan Negocio", "$85.00 USD"),
        ("y el plan Pro?", "Plan Pro", "$130.00 USD"),
        ("y Negocio?", "Plan Negocio", "$85.00 USD"),
        ("¿cuánto cuesta Negocio?", "Plan Negocio", "$85.00 USD"),
        ("¿qué incluye Negocio?", "Plan Negocio", "$85.00 USD"),
        ("¿cuánto cuesta Pro?", "Plan Pro", "$130.00 USD"),
    ]:
        provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
        http_client = AsyncMock(spec=httpx.AsyncClient)
        out, provider, _ = await _turn(
            question, provider=provider, http_client=http_client,
        )
        assert len(provider.calls) == 0, question
        assert http_client.post.await_count == 0, question
        assert expected_plan in out["reply"], question
        assert expected_price in out["reply"], question
        assert "no lo he cambiado" in out["reply"].lower(), question
        assert plan_db[("cz-studio", conv)] == "starter", question


@pytest.mark.asyncio
async def test_comparar_planes_informa_ambos_y_conserva_starter(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn(
        "¿cuál es la diferencia entre plan Starter y plan Negocio?", provider=provider,
    )
    assert len(provider.calls) == 0
    assert "Plan Starter" in out["reply"] and "$50.00 USD" in out["reply"]
    assert "Plan Negocio" in out["reply"] and "$85.00 USD" in out["reply"]
    assert "Plan Pro" not in out["reply"]
    assert "Plan Starter" in out["reply"].split("Tu plan acordado sigue siendo")[1]
    assert plan_db[("cz-studio", conv)] == "starter"


@pytest.mark.asyncio
async def test_catalogo_antes_de_elegir_no_selecciona_plan(plan_db):
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn("¿qué planes tienen?", provider=provider)
    assert len(provider.calls) == 0
    reply = out["reply"]
    assert "Plan Starter" in reply and "Plan Negocio" in reply and "Plan Pro" in reply
    assert "$50.00 USD" in reply and "$85.00 USD" in reply and "$130.00 USD" in reply
    assert "tu plan actual" not in reply
    assert plan_db == {}


@pytest.mark.asyncio
async def test_cambio_explicito_a_otro_plan_si_actualiza_estado(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    http_client = AsyncMock(spec=httpx.AsyncClient)
    out, provider, _ = await _turn(
        "quiero cambiar al plan Negocio",
        provider=provider,
        http_client=http_client,
    )
    assert len(provider.calls) == 0
    assert http_client.post.await_count == 0
    assert "Quedamos con el *Plan Negocio*" in out["reply"]
    assert "$85.00 USD" in out["reply"]
    assert "hasta 50 productos" in out["reply"]
    assert "optimización de fotos: incluida" in out["reply"].lower()
    assert plan_db[("cz-studio", conv)] == "negocio"


@pytest.mark.asyncio
async def test_cambia_acentuado_al_plan_pro_si_actualiza_estado(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    http_client = AsyncMock(spec=httpx.AsyncClient)
    out, provider, _ = await _turn(
        "cámbiame al plan Pro", provider=provider, http_client=http_client,
    )
    assert len(provider.calls) == 0
    assert http_client.post.await_count == 0
    assert "Quedamos con el *Plan Pro*" in out["reply"]
    assert "$130.00 USD" in out["reply"]
    assert "hasta 100 productos" in out["reply"]
    assert plan_db[("cz-studio", conv)] == "pro"


@pytest.mark.asyncio
async def test_pedir_planes_no_dispara_handoff_de_compra(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    for question in [
        "muéstrame los otros planes",
        "¿manejan otros planes?",
        "y los otros?",
        "quiero ver los planes",
    ]:
        provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
        http_client = AsyncMock(spec=httpx.AsyncClient)
        out, provider, _ = await _turn(
            question, provider=provider, http_client=http_client,
        )
        assert len(provider.calls) == 0, question
        assert http_client.post.await_count == 0, question
        assert "Plan Starter" in out["reply"] and "Plan Pro" in out["reply"], question
        assert plan_db[("cz-studio", conv)] == "starter", question


@pytest.mark.asyncio
async def test_compra_explicita_de_otro_plan_si_dispara_handoff(plan_db):
    conv = "cart:cz-studio:584245791021"
    plan_db[("cz-studio", conv)] = "starter"
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    http_client = AsyncMock(spec=httpx.AsyncClient)
    out, provider, _ = await _turn(
        "quiero contratar el plan Pro", provider=provider, http_client=http_client,
    )
    assert len(provider.calls) == 0
    http_client.post.assert_awaited()
    payload = http_client.post.await_args.kwargs["json"]
    assert payload["event_type"] == "plan_purchase_requested"
    assert payload["plan"] == "pro"
    assert payload["plan_key"] == "pro"
    assert "plan Pro" in out["reply"]
    assert plan_db[("cz-studio", conv)] == "pro"


@pytest.mark.asyncio
async def test_fail_open_si_bd_de_planes_falla(monkeypatch):
    """Si la BD del Agent Kit está caída, el turno sigue (RAM/fail-open)."""
    clear_plan_state_cache()

    async def boom_load(dsn, tenant_id, key):
        raise RuntimeError("db down")

    async def boom_persist(dsn, tenant_id, key, plan_key):
        raise RuntimeError("db down")

    monkeypatch.setattr(plan_router, "_db_load_plan_key", boom_load)
    monkeypatch.setattr(plan_router, "_db_persist_plan_key", boom_persist)
    provider = FakeProvider([ProviderResponse(text="NO DEBE USARSE")])
    out, provider, _ = await _turn("15 producto", provider=provider)
    assert len(provider.calls) == 0
    assert "Plan Starter" in out["reply"]
    # La RAM de proceso conserva el estado para el siguiente turno.
    stored = await load_selected_plan_key(
        "cz-studio", "cart:cz-studio:584245791021", _settings()
    )
    assert stored == "starter"
    clear_plan_state_cache()
