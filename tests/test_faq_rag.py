from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import _faq_context_section, _try_faq_rag, _process_impl
from app.providers.base import ProviderResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _min_settings():
    from app.config import Settings

    return Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )


class _FakeConn:
    """Pseudo-conexión psycopg async. Despacha POR SQL (no por orden de
    ejecución): fail-fast de KB, listado para el pre-check de texto (D5)
    y top-1 semántico."""

    def __init__(self, has_kb: bool, faq_row: dict | None, str_rows: list | None = None):
        self._has_kb = has_kb
        self._faq_row = faq_row
        self._str_rows = str_rows
        self.executed = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, sql, params=None):
        self.executed.append(sql)
        if "SELECT 1 FROM faq_embeddings" in sql:
            has_kb = self._has_kb

            async def kb_fetchone():
                return [1] if has_kb else None

            return SimpleNamespace(fetchone=kb_fetchone)
        if "AS str_faq_id" in sql:
            rows = list(self._str_rows or [])

            async def str_fetchall():
                return rows

            return SimpleNamespace(fetchall=str_fetchall)
        faq_row = self._faq_row

        async def q_fetchone():
            return faq_row

        return SimpleNamespace(fetchone=q_fetchone)


def _patch_pg(has_kb: bool = True, faq_row: dict | None = None, str_rows: list | None = None):
    """Parchea app.agent.psycopg con una conexión fake. Devuelve el módulo fake
    (permite inspeccionar si se consultó la BD) y el patcher sin empezar (los
    tests lo activan con `with patcher:`)."""
    conn = _FakeConn(has_kb, faq_row, str_rows)
    fake_pg = MagicMock()
    fake_pg.AsyncConnection.connect = AsyncMock(return_value=conn)
    patcher = patch("app.agent.psycopg", fake_pg)
    return fake_pg, conn, patcher


def _faq_row(sim: float, question: str = "¿Hacen envíos?", answer: str = "Sí, a todo el país."):
    return {"faq_id": 7, "question": question, "answer": answer, "similarity": sim}


def _str_rows(*triples):
    """Filas del listado para el pre-check de texto (D5): (faq_id, pregunta, respuesta)."""
    return [
        {"str_faq_id": fid, "question": question, "answer": answer}
        for fid, question, answer in triples
    ]


# ---------------------------------------------------------------------------
# _faq_context_section (unidad)
# ---------------------------------------------------------------------------

def test_faq_context_section_incluye_pregunta_y_respuesta():
    section = _faq_context_section({"question": "¿Puedo pagar?", "answer": "Sí, efectivo."})
    assert "FAQ_CONTEXT" in section
    assert "¿Puedo pagar?" in section
    assert "Sí, efectivo." in section


# ---------------------------------------------------------------------------
# _try_faq_rag (unidad con BD y embedding mockeados)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rag_direct_sim_alta_devuelve_respuesta_sin_llm():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.93))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag(
            "¿hacen envíos?", "t-1", "conv-f", _min_settings()
        )
    assert result is not None
    assert result["action"] == "direct"
    assert result["sim"] == pytest.approx(0.93)
    assert result["faq_id"] == 7
    assert result["reply"]["reply"] == "Sí, a todo el país."
    assert result["reply"]["tool_calls"] == []


@pytest.mark.asyncio
async def test_rag_umbral_directo_es_inclusivo_085():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.85))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("¿hacen envíos?", "t-1", "conv-f", _min_settings())
    assert result is not None and result["action"] == "direct"


@pytest.mark.asyncio
async def test_rag_sim_media_devuelve_contexto():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.62))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("¿tardan mucho?", "t-1", "conv-f", _min_settings())
    assert result is not None
    assert result["action"] == "context"
    assert result["sim"] == pytest.approx(0.62)
    assert result["entry"]["answer"] == "Sí, a todo el país."
    assert "reply" not in result


@pytest.mark.asyncio
async def test_rag_umbral_contexto_es_inclusivo_040():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.40))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("algo", "t-1", "conv-f", _min_settings())
    assert result is not None and result["action"] == "context"


@pytest.mark.asyncio
async def test_rag_sim_baja_devuelve_none():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.25))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("¿cómo está el clima?", "t-1", "conv-f", _min_settings())
    assert result is None


@pytest.mark.asyncio
async def test_rag_sin_kb_no_consulta_embedding():
    fake_pg, conn, patcher = _patch_pg(has_kb=False)
    with patcher as mgr, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ) as embed:
        result = await _try_faq_rag("hola", "t-1", "conv-f", _min_settings())
    assert result is None
    # fail-fast: jamás se paga el embedding si el tenant no tiene KB
    embed.assert_not_awaited()
    assert len(conn.executed) == 1


@pytest.mark.asyncio
async def test_rag_sin_match_devuelve_none():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=None)
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("hola que hace", "t-1", "conv-f", _min_settings())
    assert result is None


@pytest.mark.asyncio
async def test_rag_error_de_bd_fail_open():
    fake_pg = MagicMock()
    fake_pg.AsyncConnection.connect = AsyncMock(
        side_effect=RuntimeError("connection refused")
    )
    with patch("app.agent.psycopg", fake_pg), patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("¿hacen envíos?", "t-1", "conv-f", _min_settings())
    assert result is None


@pytest.mark.asyncio
async def test_rag_error_de_embedding_fail_open():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.9))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        side_effect=RuntimeError("gemini down"),
    ):
        result = await _try_faq_rag("¿hacen envíos?", "t-1", "conv-f", _min_settings())
    assert result is None


@pytest.mark.asyncio
async def test_rag_embedding_vacio_fail_open():
    fake_pg, conn, patcher = _patch_pg(has_kb=True, faq_row=_faq_row(sim=0.9))
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await _try_faq_rag("¿hacen envíos?", "t-1", "conv-f", _min_settings())
    assert result is None


@pytest.mark.asyncio
async def test_rag_mensaje_vacio_devuelve_none():
    fake_pg, conn, patcher = _patch_pg(has_kb=True)
    with patcher:
        result = await _try_faq_rag("   ", "t-1", "conv-f", _min_settings())
    assert result is None
    assert len(conn.executed) == 0


# ---------------------------------------------------------------------------
# D5 — Pre-check de texto normalizado (WhatsApp sin tildes) antes del embedding
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rag_str_match_sin_tildes_directo_sin_embedding():
    """Caso WhatsApp: nadie tilda. "hacen envios a domicilio?" debe dar la
    respuesta textual de la KB SIN pagar embedding ni LLM."""
    fake_pg, conn, patcher = _patch_pg(
        has_kb=True,
        faq_row=_faq_row(sim=0.5),
        str_rows=_str_rows((44, "¿Hacen envíos a domicilio?", "Sí, también retiro en tienda.")),
    )
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ) as embed:
        result = await _try_faq_rag("hacen envios a domicilio?", "t-1", "conv-f", _min_settings())
    assert result is not None
    assert result["action"] == "direct"
    assert result["via"] == "str"
    assert result["sim"] >= 0.85
    assert result["faq_id"] == 44
    assert result["reply"]["reply"] == "Sí, también retiro en tienda."
    # El pre-check de texto es gratis: ni embedding ni LLM.
    embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_str_match_caso_real_whatsapp_sin_tildes():
    """Evidencia real 2026-10-17: "cual es tu horario de atencion" (redacción
    coloquial, sin tildes) contra la FAQ "¿Cuál es el horario de atención?"
    daba sim semántica 0.786 → LLM. Con texto normalizado: directa y gratis."""
    fake_pg, conn, patcher = _patch_pg(
        has_kb=True,
        faq_row=_faq_row(sim=0.786),
        str_rows=_str_rows(
            (33, "¿Cuál es el horario de atención?", "Atendemos de lunes a sábado, de 9:00 am a 6:00 pm.")
        ),
    )
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ) as embed:
        result = await _try_faq_rag(
            "cual es tu horario de atencion", "t-1", "conv-f", _min_settings()
        )
    assert result is not None
    assert result["action"] == "direct"
    assert result["via"] == "str"
    assert result["sim"] >= 0.85
    embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_pregunta_exacta_con_tildes_via_str():
    """La pregunta EXACTA ya no paga embedding: el pre-check de texto la
    resuelve con ratio 1.0 antes del camino semántico."""
    fake_pg, conn, patcher = _patch_pg(
        has_kb=True,
        faq_row=_faq_row(sim=0.99),
        str_rows=_str_rows((7, "¿Hacen envíos?", "Sí, a todo el país.")),
    )
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ) as embed:
        result = await _try_faq_rag("¿Hacen envíos?", "t-1", "conv-f", _min_settings())
    assert result is not None and result["action"] == "direct"
    assert result["via"] == "str"
    assert result["sim"] == pytest.approx(1.0)
    embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_str_no_cruza_preguntas_distintas():
    """El pre-check de texto NO debe responder una FAQ distinta con palabras
    parecidas: cae al camino semántico (contexto) como antes."""
    fake_pg, conn, patcher = _patch_pg(
        has_kb=True,
        faq_row=_faq_row(sim=0.62, question="¿Puedo cancelar mi cita?"),
        str_rows=_str_rows((7, "¿Puedo cancelar mi cita?", "Sí, avísanos con 24h de antelación.")),
    )
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ):
        result = await _try_faq_rag("puedo pagar con paypal", "t-1", "conv-f", _min_settings())
    assert result is not None
    assert result["action"] == "context"
    assert "via" not in result


@pytest.mark.asyncio
async def test_rag_semantic_embedea_query_normalizada():
    """Sin match de texto, la query se embedea NORMALIZADA (mismo espacio
    vectorial que los documentos del importador)."""
    fake_pg, conn, patcher = _patch_pg(
        has_kb=True,
        faq_row=_faq_row(sim=0.93),
        str_rows=_str_rows((44, "¿Hacen envíos a domicilio?", "Sí, también retiro en tienda.")),
    )
    with patcher, patch(
        "app.agent.generate_embedding",
        new_callable=AsyncMock,
        return_value=[0.1] * 768,
    ) as embed:
        result = await _try_faq_rag("¿cuánto tarda el envío?", "t-1", "conv-f", _min_settings())
    assert result is not None
    assert result["action"] == "direct"
    assert result["via"] == "embedding"
    embed.assert_awaited_once()
    # El texto enviado al embedding es el normalizado, no el crudo.
    assert embed.await_args.args[0] == "cuanto tarda el envio"


# ---------------------------------------------------------------------------
# Integración: wiring en _process_impl
# ---------------------------------------------------------------------------

class FakeProvider:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self._responses.pop(0)


def _config(**overrides):
    cfg = {
        "agent_name": "Valeria",
        "tone": "amable",
        "llm_model_id": 1,
        "provider_name": "gemini",
        "model_name": "gemini-2.0-flash-exp",
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
        "business_model": "services",
    }
    cfg.update(overrides)
    return cfg


async def _run_process(message, config, provider, faq_rag):
    http_client = AsyncMock(spec=httpx.AsyncClient)
    settings = _min_settings()
    with patch("app.agent.provider_factory", return_value=provider), \
         patch("app.agent._try_faq_rag", new_callable=AsyncMock, return_value=faq_rag):
        return await _process_impl(
            message=message,
            tenant_id="t-1",
            customer_id=None,
            customer_phone="+584245791021",
            context=[],
            conversation_id="conv-f",
            reminder_pending=False,
            config=config,
            settings=settings,
            http_client=http_client,
        )


@pytest.mark.asyncio
async def test_wiring_directo_responde_desde_kb_y_no_llama_al_llm():
    provider = FakeProvider([ProviderResponse(text="No deberia usarse")])
    direct_hit = {
        "action": "direct",
        "sim": 0.94,
        "faq_id": 7,
        "reply": {
            "reply": "Sí, a todo el país.",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": "conv-f",
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        },
    }
    result = await _run_process("¿hacen envíos?", _config(), provider, direct_hit)

    assert result["reply"] == "Sí, a todo el país."
    assert result["urgency_level"] == "NORMAL"
    # El LLM NO se invocó: ahorro total de tokens.
    assert provider.calls == []


@pytest.mark.asyncio
async def test_wiring_contexto_inyecta_faq_context_al_prompt():
    provider = FakeProvider([ProviderResponse(text="Te confirmo que hacemos envíos.")])
    context_hit = {
        "action": "context",
        "sim": 0.55,
        "faq_id": 7,
        "entry": {"question": "¿Hacen envíos?", "answer": "Sí, a todo el país."},
    }
    result = await _run_process("¿tardan mucho en enviar?", _config(), provider, context_hit)

    assert "envíos" in result["reply"].lower()
    # El LLM SÍ se llamó, y el system_prompt lleva la sección FAQ_CONTEXT.
    assert len(provider.calls) == 1
    prompt = provider.calls[0]["system_prompt"]
    assert "FAQ_CONTEXT" in prompt
    assert "¿Hacen envíos?" in prompt
    assert "Sí, a todo el país." in prompt


@pytest.mark.asyncio
async def test_wiring_sin_match_flujo_normal():
    provider = FakeProvider([ProviderResponse(text="Hola, ¿en qué te ayudo?")])
    result = await _run_process("¿cómo está el clima?", _config(), provider, None)

    assert result["reply"] == "Hola, ¿en qué te ayudo?"
    assert len(provider.calls) == 1
    assert "FAQ_CONTEXT" not in provider.calls[0]["system_prompt"]