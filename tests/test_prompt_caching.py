"""Opción B — Particionador de prompt + Key Derivada + Adaptador Gemini (piloto).

Verifica el refactor de caché agnóstico (diseño discutido y aprobado):

Pieza 2 (Particionador):
  - _build_system_prompt == núcleo estable + cola volátil, para los 3
    business models y con/cliente.
  - El núcleo es estable entre clientes (el teléfono NO entra al core) → el
    hash del core es cacheable por tenant+modelo sin filtrar datos por cliente.
  - Lo volátil (fecha, Nivel A/B, teléfono) vive en la cola, nunca en el core.
  - override del admin se respeta tal cual (sin particionar).
  - Regresión: el prompt completo conserva TODOS los marcadores de
    comportamiento y las llamadas directas _PROMPT_RETAIL/_HYBRID con URL
    siguen embebiendo Nivel A/B.

Pieza 3 (Key Derivada):
  - sh256 determinista: mismos inputs → misma key; cambia con tenant, provider,
    modelo o núcleo. Nada se persiste.

Pieza 4 (Adaptador por capacidades — piloto Gemini):
  - Caché OFF (default): request plano idéntico al comportamiento actual.
  - Caché ON: crea cachedContent (write) y referencia el recurso en el segundo
    POST; el systemInstruction del request lleva SOLO la cola volátil.
  - Fail-open: si la API de caché falla, degrada a request plano sin romper.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agent import (
    _PROMPT_HYBRID,
    _PROMPT_RETAIL,
    _build_stable_prompt_core,
    _build_system_prompt,
    _build_volatile_prompt_tail,
    _derive_prompt_cache_key,
)
from app.providers.gemini import (
    _CACHED_CONTENT_REGISTRY,
    _MIN_CACHEABLE_CHARS,
    GeminiProvider,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _cfg(bm: str = "services", **overrides) -> dict:
    cfg = {
        "agent_name": "Valeria",
        "tone": "amable",
        "business_model": bm,
        "tenant_timezone": "America/Caracas",
    }
    cfg.update(overrides)
    return cfg


def _large_cfg(bm: str = "retail", url: str = "https://turnia.test/t/tienda") -> dict:
    return _cfg(
        bm,
        active_products_count=120,
        catalog_large_threshold=50,
        catalog_landing_url=url,
    )


@pytest.fixture(autouse=True)
def _clean_registry():
    _CACHED_CONTENT_REGISTRY.clear()
    yield
    _CACHED_CONTENT_REGISTRY.clear()


# ---------------------------------------------------------------------------
# Pieza 2 — Particionador
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bm", ["services", "retail", "hybrid"])
def test_system_prompt_es_core_mas_tail(bm):
    cfg = _cfg(bm)
    full = _build_system_prompt(cfg, "584245791021")
    core = _build_stable_prompt_core(cfg)
    tail = _build_volatile_prompt_tail(cfg, "584245791021")
    assert full == core + tail
    assert full.startswith(core)


def test_core_stable_entre_clientes_el_telefono_vive_en_la_cola():
    """El teléfono NO puede entrar al núcleo cacheable: rompería la caché por
    conversación y filtraría datos de un cliente en el prefijo de otro."""
    cfg = _cfg("retail")
    core = _build_stable_prompt_core(cfg)
    assert "teléfono" not in core
    assert "584245791021" not in core
    # Distintos clientes → core idéntico, cola distinta
    assert core == _build_stable_prompt_core(_cfg("retail"))
    tail_a = _build_volatile_prompt_tail(cfg, "584245791021")
    tail_b = _build_volatile_prompt_tail(cfg, "584245791022")
    assert tail_a != tail_b
    assert "584245791021" in tail_a
    assert "584245791022" in tail_b


def test_volatil_nunca_en_el_core():
    """Fecha (ancla), Nivel A/B (contadores/URL) y teléfono NO están en el core."""
    for bm in ("retail", "hybrid"):
        core = _build_stable_prompt_core(_large_cfg(bm))
        assert "DATO DE TIEMPO REAL" not in core
        assert "CATÁLOGO GRANDE" not in core
        assert "NIVEL A" not in core
        tail = _build_volatile_prompt_tail(_large_cfg(bm), "58")
        assert "DATO DE TIEMPO REAL" in tail
        assert "CATÁLOGO GRANDE" in tail
        assert "NIVEL A" in tail
        assert "turnia.test/t/tienda" in tail


def test_override_se_respeta_sin_particionar():
    cfg = _cfg("retail", system_prompt_override="prompt custom del admin")
    assert _build_system_prompt(cfg) == "prompt custom del admin"
    assert _build_system_prompt(cfg, "584245791021") == "prompt custom del admin"


def test_services_no_lleva_nivel_ab_ni_zonas_retail():
    """services: sin Nivel A/B aunque tenga catálogo grande (no vende) y con
    regla de zona horaria."""
    cfg = _large_cfg("services", url="https://turnia.test/t/clinica")
    core = _build_stable_prompt_core(cfg)
    tail = _build_volatile_prompt_tail(cfg, None)
    assert "REGLA DE ZONA HORARIA" in core
    assert "CATÁLOGO GRANDE" not in tail
    assert "CATÁLOGO GRANDE" not in core


def test_retail_sin_conteo_no_lleva_nivel_ab():
    cfg = _cfg("retail", catalog_landing_url="https://turnia.test/t/tienda")
    tail = _build_volatile_prompt_tail(cfg, None)
    assert "CATÁLOGO GRANDE" not in tail


def test_marcadores_de_comportamiento_conservados():
    """Todos los marcadores críticos siguen en el prompt final (regresión)."""
    core_s = _build_stable_prompt_core(_cfg("services"))
    full_s = _build_system_prompt(_cfg("services"), "58")
    assert "REGLAS CRÍTICAS" in core_s           # hard guards
    assert "ANTI-LEAK DE IDENTIFICADORES" in core_s
    assert "REGLA DE DISPONIBILIDAD ESTRICTA" in core_s
    assert "DATO DE TIEMPO REAL" in full_s

    core_h = _build_stable_prompt_core(_cfg("hybrid"))
    assert "REGLA DE ENRUTAMIENTO DE INTENCIÓN" in core_h
    assert "SINERGIA COMERCIAL" in core_h
    assert "CONTINUIDAD DE FLUJO" in core_h

    # El prompt retail se comprimió (-38% en el refactor de ahorro de tokens):
    # las reglas finas viven en el hibrido y el retail conserva su equivalente
    # corto. Se verifica la REGLA, no el copy.
    core_r = _build_stable_prompt_core(_cfg("retail"))
    assert "TODOS los productos" in core_r
    assert "SELECCIÓN AFIRMATIVA TRAS EL CATÁLOGO" in core_h
    assert "VALIDACIÓN CRUZADA DE OPCIONES" in core_h
    assert "GESTIÓN DE PEDIDOS EXISTENTES" in core_h
    full_r = _PROMPT_RETAIL("Vendedor", "amable")
    assert "TODOS los productos" in full_r
    assert "cantidad EXACTOS" in full_r

    full_r_large = _build_system_prompt(_large_cfg("retail"), "58")
    assert "NIVEL A" in full_r_large
    assert "NIVEL B" in full_r_large
    assert "turnia.test/t/tienda" in full_r_large


def test_salida_id_antigua_equivalente_en_orden_y_contenido():
    """El prompt final contra un config sencillo de services no pierde el ancla
    temporal al final, ni la cola se interpone con el core."""
    cfg = _cfg("services")
    full = _build_system_prompt(cfg, "584245791021")
    core = _build_stable_prompt_core(cfg)
    # El core es PREFIJO y el ancla temporal está en la cola (al final)
    assert full.startswith(core)
    assert full.rstrip().endswith("teléfono 584245791021.")
    assert full.index("DATO DE TIEMPO REAL") > full.index("REGLAS CRÍTICAS")


# ---------------------------------------------------------------------------
# Pieza 3 — Key Derivada
# ---------------------------------------------------------------------------

def test_key_derivada_determinista():
    core = _build_stable_prompt_core(_cfg("retail"))
    k1 = _derive_prompt_cache_key("taller_01", "gemini", "gemini-3.6-flash", core)
    k2 = _derive_prompt_cache_key("taller_01", "gemini", "gemini-3.6-flash", core)
    assert k1 == k2
    assert len(k1) == 64  # sha256 hex


def test_key_derivada_cambia_con_componentes():
    core = _build_stable_prompt_core(_cfg("retail"))
    base = _derive_prompt_cache_key("taller_01", "gemini", "gemini-3.6-flash", core)
    assert _derive_prompt_cache_key("otro_01", "gemini", "gemini-3.6-flash", core) != base
    assert _derive_prompt_cache_key("taller_01", "openrouter", "gemini-3.6-flash", core) != base
    assert _derive_prompt_cache_key("taller_01", "gemini", "qwen2.5:3b", core) != base
    other_core = _build_stable_prompt_core(_cfg("retail", agent_name="Otro"))
    assert _derive_prompt_cache_key("taller_01", "gemini", "gemini-3.6-flash", other_core) != base
    # El telefono del cliente NO afecta la key (el core no lo incluye)
    assert _derive_prompt_cache_key(
        "taller_01", "gemini", "gemini-3.6-flash", core
    ) == _derive_prompt_cache_key(
        "taller_01", "gemini", "gemini-3.6-flash",
        _build_stable_prompt_core(_cfg("retail")),
    )


# ---------------------------------------------------------------------------
# Regresión de prompts directos (llamadas de tests existentes)
# ---------------------------------------------------------------------------

def test_prompts_directos_siguen_embebiendo_nivel_ab():
    """La sección Nivel A/B se extrajo a `_catalog_large_section(bm, url)` (cola
    volátil). El hibrido la inyecta desde su prompt; el retail ya no recibe la
    URL como parámetro."""
    from app.agent import _catalog_large_section

    retail_section = _catalog_large_section("retail", "https://turnia.test/t/tienda")
    assert "CATÁLOGO GRANDE" in retail_section
    assert "NIVEL A" in retail_section
    assert "NIVEL B" in retail_section

    hybrid = _PROMPT_HYBRID("Asistente", "amable", "https://turnia.test/t/taller")
    assert "CATÁLOGO GRANDE" in hybrid
    assert "NIVEL B" in hybrid

    # Sin landing_url el hibrido no embebe la sección
    assert "CATÁLOGO GRANDE" not in _PROMPT_HYBRID("Asistente", "amable")


# ---------------------------------------------------------------------------
# Pieza 4 — Adaptador Gemini (piloto), con httpx mockeado
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _make_client(responses: list) -> AsyncMock:
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(side_effect=responses)
    return client


def _provider(**cfg_overrides) -> GeminiProvider:
    cfg = {"base_url": "https://generativelanguage.googleapis.com/v1beta"}
    cfg.update(cfg_overrides)
    return GeminiProvider(api_key="test-key", model_name="gemini-3.6-flash", config=cfg)


def _core_and_hint() -> tuple[str, dict]:
    core = _build_stable_prompt_core(_cfg("retail"))
    key = _derive_prompt_cache_key("taller_01", "gemini", "gemini-3.6-flash", core)
    return core, {"key": key, "core": core, "model": "gemini-3.6-flash"}


def _generate_payload(text: str = "ok") -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 9000, "cachedContentTokenCount": 8000},
    }


async def test_gemini_cache_off_plano_sin_cached_content(monkeypatch):
    """Default: OFF → un único POST plano, sin cachedContent, systemInstruction
    completa (comportamiento actual sin cambios)."""
    client = _make_client([_FakeResp(200, _generate_payload())])
    provider = _provider()  # sin prompt_cache, env desactivado por defecto
    with patch("httpx.AsyncClient", return_value=client):
        resp = await provider.generate(
            system_prompt="sys", tools=[], history=[], user_message="hola",
            cache={"key": "x", "core": "sys", "model": "m"},
        )
    assert resp.text == "ok"
    assert client.post.await_count == 1
    posted = client.post.await_args.args  # (url, ) con kwargs json=...
    assert ":generateContent" in posted[0]
    body = client.post.await_args.kwargs["json"]
    assert "cachedContent" not in body
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"


async def test_gemini_cache_on_escribe_y_referencia_cached_content(monkeypatch):
    """ON: primer POST crea el cachedContent con el núcleo; el segundo POST de
    generación lo referencia y el systemInstruction lleva SOLO la cola volátil."""
    core, hint = _core_and_hint()
    tail = "  VOLÁTIL"
    system_prompt = core + tail
    client = _make_client([
        _FakeResp(200, {"name": "cachedContents/abc123"}),
        _FakeResp(200, _generate_payload()),
    ])
    provider = _provider(prompt_cache=True)
    with patch("httpx.AsyncClient", return_value=client):
        resp = await provider.generate(
            system_prompt=system_prompt, tools=[], history=[], user_message="hola",
            cache=hint,
        )
    assert resp.text == "ok"
    assert client.post.await_count == 2
    urls = [call.args[0] for call in client.post.await_args_list]
    assert urls[0].endswith("/cachedContents")
    create_body = client.post.await_args_list[0].kwargs["json"]
    assert create_body["model"] == "models/gemini-3.6-flash"
    assert create_body["contents"][0]["parts"][0]["text"] == core
    gen_body = client.post.await_args_list[1].kwargs["json"]
    assert gen_body["cachedContent"] == {"name": "cachedContents/abc123"}
    # La cola volátil viaja con el model; el núcleo NUNCA se duplica en el input
    assert gen_body["systemInstruction"]["parts"][0]["text"] == tail


async def test_gemini_cache_on_reutiliza_recurso_caliente(monkeypatch):
    """Segundo request con la misma key: NO recrea el recurso (1 solo POST)."""
    core, hint = _core_and_hint()
    provider = _provider(prompt_cache=True)
    client = _make_client([
        _FakeResp(200, {"name": "cachedContents/abc123"}),
        _FakeResp(200, _generate_payload()),
        _FakeResp(200, _generate_payload("ok2")),
    ])
    with patch("httpx.AsyncClient", return_value=client):
        await provider.generate(system_prompt=core, tools=[], history=[], user_message="a", cache=hint)
        await provider.generate(system_prompt=core, tools=[], history=[], user_message="b", cache=hint)
    # 1 create + 2 generate = 3 posts en total (sin recrear en el 2º request)
    assert client.post.await_count == 3
    urls = [call.args[0] for call in client.post.await_args_list]
    assert sum(1 for u in urls if u.endswith("/cachedContents")) == 1


async def test_gemini_cache_fail_open_a_plano(monkeypatch):
    """Si el write del cachedContent falla (400), degrada a request plano SIN
    romper la respuesta ni duplicar el núcleo."""
    core, hint = _core_and_hint()
    system_prompt = core + " VOLÁTIL"
    client = _make_client([
        _FakeResp(400, {"error": {"status": "INVALID_ARGUMENT", "message": "boom"}}),
        _FakeResp(200, _generate_payload("plano ok")),
    ])
    provider = _provider(prompt_cache=True)
    with patch("httpx.AsyncClient", return_value=client):
        resp = await provider.generate(
            system_prompt=system_prompt, tools=[], history=[], user_message="hola", cache=hint,
        )
    assert resp.text == "plano ok"
    assert client.post.await_count == 2
    fallback = client.post.await_args_list[1].kwargs["json"]
    assert "cachedContent" not in fallback
    assert fallback["systemInstruction"]["parts"][0]["text"] == system_prompt


async def test_gemini_cache_fail_open_si_generation_con_cache_falla(monkeypatch):
    """Si el read (generateContent con cachedContent) falla con error no
    reintentable (400), el fallback plano responde sin duplicar el núcleo."""
    core, hint = _core_and_hint()
    system_prompt = core + " VOLÁTIL"
    client = _make_client([
        _FakeResp(200, {"name": "cachedContents/abc123"}),
        _FakeResp(400, {"error": {"status": "INVALID_ARGUMENT", "message": "cached prefix mismatch"}}),
        _FakeResp(200, _generate_payload("recuperado")),
    ])
    provider = _provider(prompt_cache=True)
    with patch("httpx.AsyncClient", return_value=client):
        resp = await provider.generate(
            system_prompt=system_prompt, tools=[], history=[], user_message="hola", cache=hint,
        )
    assert resp.text == "recuperado"
    # 3 posts: create + cached(read) que falla + fallback plano
    fallback = client.post.await_args_list[2].kwargs["json"]
    assert "cachedContent" not in fallback
    assert fallback["systemInstruction"]["parts"][0]["text"] == system_prompt


def test_min_cacheable_chars_evita_prompts_triviales():
    assert _MIN_CACHEABLE_CHARS > 500