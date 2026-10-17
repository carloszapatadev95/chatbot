"""Hard Guards anti-alucinación y anti-LEAK (09-sep-2026).

Cubre las tres barreras pedidas como P0:
  1. Confirmación falsa: el modelo dice "agendada/programada" sin ejecutar la tool.
  2. Salto de validación: create_appointment con hora no validada por check_availability.
  3. Fuga de UUIDs en respuestas al cliente.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.agent import (
    _claims_success_without_tool,
    _hard_guard_rules,
    _has_uuid_leak,
    _is_legitimate_service_listing,
    _looks_like_service_listing,
    _promises_unvalidated_booking,
    _redact_uuids,
    _build_system_prompt,
)
from app.providers.base import ProviderResponse
from app.tools import store_slots


class TestUuidLeak:
    @pytest.mark.parametrize("text", [
        "Tu cita quedó agendada. ID: 44444444-4444-4444-4444-444444444401",
        "codigo 55555555-5555-5555-5555-555555555502",
        "El producto es 44444444-4444-4444-4444-444444444403 (solo interno)",
        "referencia 66666666-6666-6666-6666-6666666666ab",
        "No: aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    ])
    def test_detects_uuid(self, text):
        assert _has_uuid_leak(text) is True

    @pytest.mark.parametrize("text", [
        "",
        "Tenemos 2 opciones: 1) pulido 2) alineación.",
        "Nuestro horario es de 8 a 5.",
        "El UUID no es un dato para mostrar.",
    ])
    def test_no_uuid(self, text):
        assert _has_uuid_leak(text) is False

    def test_redact_removes_uuid_and_label(self):
        t = "Tu cita quedó agendada. ID: 44444444-4444-4444-4444-444444444401 chau"
        out = _redact_uuids(t)
        assert "4444" not in out
        assert out == "Tu cita quedó agendada. chau"

    def test_redact_removes_bare_uuid(self):
        out = _redact_uuids("ok https://x/55555555-5555-5555-5555-5555555555aa fin")
        assert "5555" not in out
        assert out.startswith("ok") and out.endswith("fin")

    def test_redact_keeps_clean_text(self):
        assert _redact_uuids("Hola, ¿en qué te ayudo?") == "Hola, ¿en qué te ayudo?"


class TestFakeConfirmationPhrases:
    @pytest.mark.parametrize("text, bm", [
        ("Se ha programado tu cita para el jueves.", "services"),
        ("Tu cita quedó programada a las 10 am.", "services"),
        ("He programado tu cita correctamente.", "services"),
        ("Ya te programo la cita, queda lista.", "services"),
        ("Lista tu cita, ya está en el sistema.", "services"),
        ("Quedó programada tu cita, nos vemos.", "hybrid"),
        ("Tu cita quedó agendada.", "hybrid"),
        ("Tu pedido fue confirmado.", "retail"),
        ("Listo, tu pedido está creado.", "retail"),
    ])
    def test_claims_success_detected(self, text, bm):
        assert _claims_success_without_tool(text, bm) is True

    @pytest.mark.parametrize("text, bm", [
        ("¿Quieres que agende tu cita?", "services"),
        ("¿Confirmamos tu cita para el lunes?", "services"),
        ("Claro, te muestro los servicios disponibles.", "services"),
        ("Hola, buenas.", "retail"),
        ("¿En qué puedo ayudarte?", "hybrid"),
    ])
    def test_claims_success_negative(self, text, bm):
        assert _claims_success_without_tool(text, bm) is False


class TestUnvalidatedBookingPromise:
    """El modelo promete/propone una cita con hora inventada sin tools
    (leak real E2E 1.5b: 'Te programaré una cita ... a las 9:30 AM')."""

    @pytest.mark.parametrize("text", [
        "Entendido, te programaré una cita con Mecánico Ríos para mañana a las 9:30 AM.",
        "Te programaré una cita a las 9:30 am. ¿Te gustaría confirmar esta cita?",
        "Te agendaré para el lunes a las 2 pm.",
        "Quedará programada tu cita para las 10 de la mañana.",
        "Ya te agende la cita para mañana a las 3 pm.",
        "Te he programado la hora de las 11 am.",
    ])
    def test_promise_detected_even_with_question(self, text):
        # Aunque termine en '?', el verbo definitivo (programaré/agendaré)
        # lo marca como promesa no respaldada por una tool.
        assert _promises_unvalidated_booking(text, "services", "conv-x") is True

    def test_time_claim_without_slots_detected(self):
        assert _promises_unvalidated_booking(
            "Perfecto, te agendo el jueves a las 10 am.", "hybrid", None
        ) is True
        assert _promises_unvalidated_booking(
            "Perfecto, te agendo el jueves a las 10 am.", "hybrid", "conv-nocache"
        ) is True

    def test_time_claim_allowed_after_real_slots_consulted(self):
        conv = "conv-con-slots"
        store_slots(conv, "taller_01", "svc-1", "staff-1", "2026-09-10", [
            {"start_time": "2026-09-10T14:30:00+00:00", "staff_id": "staff-1"},
        ])
        assert _promises_unvalidated_booking(
            "Te muestro la disponibilidad del jueves a las 2:30 pm.", "services", conv
        ) is False

    @pytest.mark.parametrize("text", [
        # Echo del horario que pidió el cliente mientras el modelo enumera
        # opciones (leak real con gpt-oss-120b: NO es una promesa de cita).
        "Para el cambio de aceite mañana a las 10 am, tienes dos técnicos disponibles.\n1. Mec. Torres\n2. Mec. Ríos\nIndícame el número del técnico que prefieras.",
        "Disponibilidad para el cambio de aceite del 11 de septiembre a las 10 am:\n1. 15:20-16:05\n2. 16:20-17:05\n¿Cuál prefieres?",
        "Tienes disponibilidad mañana a las 9 am con la Dra. Lopez. ¿Te agendo?",
    ])
    def test_time_echoes_without_booking_intent_not_flagged(self, text):
        assert _promises_unvalidated_booking(text, "hybrid", None) is False

    def test_time_claim_with_intent_but_no_slots_still_flagged(self):
        assert _promises_unvalidated_booking(
            "Puedo agendarte el jueves a las 10 am.", "hybrid", "conv-nocache"
        ) is True

    @pytest.mark.parametrize("text", [
        "¿A las 10 am te parece bien?",
        "¿Te agendo una cita para el jueves?",
        "¿Qué día prefieres?",
        "Claro, te muestro los servicios disponibles.",
        "Hola, ¿en qué puedo ayudarte?",
    ])
    def test_questions_and_smalltalk_not_flagged(self, text):
        assert _promises_unvalidated_booking(text, "services", None) is False

    def test_retail_never_applies(self):
        assert _promises_unvalidated_booking("Te agendo a las 3 pm.", "retail", None) is False


class TestServiceListingExemption:
    """Bug B (28-sep-2026): el CONFIRMATION-GUARD mataba la respuesta correcta a
    'que servicios tienen' — el modelo listaba los servicios del catálogo y un
    cierre suave ('Puede agendar a las 2 pm...', 'su cita quedará registrada al
    elegir servicio') disparaba el guard (falso positivo) → el modelo pivotaba a
    check_availability y respondía 'no hay horarios'. El guard no debe matar un
    LISTADO legítimo de servicios."""

    LISTING = (
        "¡Hola! En Clínica Dental Sonrisas ofrecemos los siguientes servicios:\n\n"
        "1. **Consulta General** (45 min) - $800.00\n"
        "2. **Limpieza Dental** (30 min) - $500.00\n"
        "3. **Extracción** (60 min) - $1500.00"
    )

    @pytest.mark.parametrize("text", [
        LISTING,
        "1. **Consulta General** (45 min) - $800.00\n2. **Limpieza** (30 min) $500",
        "\n1. Consulta General (45 min)\n2. Limpieza Dental (30 min)\n3.",
        "1. **Ventilador** - $60.00\n2. **Cama** - $180.00",  # retail
        # Estilo WhatsApp con keycaps (D6): el dígito vive dentro del emoji
        "1️⃣ *Consulta General* — $800 · ⏱️ 45 min\n2️⃣ *Limpieza Dental* — $500 · ⏱️ 30 min",
        "📋 *Servicios:*\n1️⃣ *Consulta General* — $800\n2️⃣ *Limpieza Dental* — $500",
        "🛍️ *Catálogo:*\n1️⃣ *Cama* — $180\n2️⃣ *Plancha* — $17",
    ])
    def test_looks_like_service_listing(self, text):
        assert _looks_like_service_listing(text) is True

    @pytest.mark.parametrize("text", [
        "Te muestro la disponibilidad del jueves a las 2:30 pm.",
        "1. Mec. Torres\n2. Mec. Ríos\nIndícame el número del técnico.",
        "Perfecto, te agendo el jueves a las 10 am.",
        "Hola, ¿en qué puedo ayudarte?",
        "1. 09:00 am\n2. 10:00 am\n3. 11:00 am",
    ])
    def test_not_a_service_listing(self, text):
        assert _looks_like_service_listing(text) is False

    def test_listing_with_soft_closing_is_legitimate(self):
        # Cierres suaves que ANTES disparaban el guard (probe E2E real 20:28 UTC):
        # '- promises': "Puede agendar a las 2 pm con el Dr. Pérez."
        # '- claims': "Su cita para el día de hoy quedará registrada al elegir servicio."
        for close in [
            "Puede agendar a las 2 pm con el Dr. Pérez.",
            "Su cita para el día de hoy quedará registrada al elegir servicio.",
            "¿Deseas agendar una consulta?",
            "Todos con la Dra. López y el Dr. Pérez.",
        ]:
            full = self.LISTING + "\n" + close
            assert _is_legitimate_service_listing(full) is True, close
            # El guard combinado no debe matarlo:
            from app.agent import _claims_success_without_tool, _promises_unvalidated_booking
            assert not (
                _claims_success_without_tool(full, "services")
                or _promises_unvalidated_booking(full, "services", "conv-nocache")
            ) or _is_legitimate_service_listing(full)

    @pytest.mark.parametrize("text", [
        LISTING + "\n" + "Su cita quedó agendada para mañana a las 10 am.",
        LISTING + "\n" + "Ya te agendé la cita para las 3 pm.",
        LISTING + "\n" + "Se ha programado tu cita para el jueves.",
        LISTING + "\n" + "Te programaré una cita a las 9:30 am.",
    ])
    def test_listing_with_real_claim_still_guarded(self, text):
        assert _is_legitimate_service_listing(text) is False


class TestHardGuardRulesInPrompt:
    def test_rules_present_all_models(self):
        for bm in ("services", "retail", "hybrid"):
            rules = _hard_guard_rules(bm)
            assert "ANTI-LEAK DE IDENTIFICADORES" in rules
            assert "PRIORIDAD ABSOLUTA" in rules
            assert "NUNCA escribas 'ID:'" in rules

    def test_availability_rule_in_services_and_hybrid(self):
        for bm in ("services", "hybrid"):
            rules = _hard_guard_rules(bm)
            assert "REGLA DE DISPONIBILIDAD ESTRICTA" in rules
            assert "check_availability" in rules
            assert "lista numerada" in rules

    def test_scheduling_rule_present(self):
        assert "REGLA DE AGENDAMIENTO" in _hard_guard_rules("services")
        assert "create_appointment" in _hard_guard_rules("services")

    def test_retail_has_verification_rule(self):
        rules = _hard_guard_rules("retail")
        assert "REGLA DE VERIFICACIÓN ESTRICTA" in rules
        assert "search_catalog" in rules

    def test_system_prompt_appends_rules(self):
        config = {
            "agent_name": "Javier",
            "tone": "directo",
            "business_model": "hybrid",
            "system_prompt_override": None,
        }
        prompt = _build_system_prompt(config, "584245791021")
        assert "ANTI-LEAK DE IDENTIFICADORES" in prompt
        assert "PRIORIDAD ABSOLUTA" in prompt

    def test_override_bypasses_rules(self):
        config = {
            "agent_name": "X",
            "tone": "x",
            "business_model": "hybrid",
            "system_prompt_override": "prompt custom del admin",
        }
        assert _build_system_prompt(config, None) == "prompt custom del admin"


# ---------------------------------------------------------------------------
# Integración: process() con provider fake — el modelo "miente"/filtra UUIDs
# y los guards lo corrigen.
# ---------------------------------------------------------------------------
class _FakeProvider:
    def __init__(self, responses: list[ProviderResponse]):
        self.responses = responses
        self.calls = 0

    async def generate(self, **kwargs):
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r


def _config() -> dict:
    return {
        "tenant_id": "taller_01",
        "agent_name": "Javier",
        "tone": "directo",
        "business_model": "hybrid",
        "provider_name": "ollama",
        "llm_model_name": "qwen2.5:3b",
        "model_name": None,
        "llm_model_id": 9,
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
        "resolved_api_key": None,
        "provider_config": {},
        "system_prompt_override": None,
    }


@pytest.mark.asyncio
async def test_process_redacts_uuid_when_model_insists():
    from app.agent import process
    from app.config import Settings

    settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    # El modelo insiste 3 veces en filtrar el UUID sin citas reales (sin tool).
    leak = "Los servicios son: ID: 44444444-4444-4444-4444-444444444401."
    fake = _FakeProvider([ProviderResponse(text=leak)] * 3)

    with patch("app.agent.provider_factory", return_value=fake), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock) as mock_embed:
        out = await process(
            message="qué servicios tienen",
            tenant_id="taller_01",
            customer_id=None,
            customer_phone=None,
            context=None,
            conversation_id="guard-uuid-test",
            reminder_pending=False,
            config=_config(),
            settings=settings,
            http_client=AsyncMock(),
        )

    assert fake.calls == 3  # 2 iteraciones correctivas + fallback final
    assert not _has_uuid_leak(out["reply"])
    assert "4444" not in out["reply"]
    assert out["booking_success"] is False
    mock_embed.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_recovers_after_corrective_iteration():
    from app.agent import process
    from app.config import Settings

    settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    leak = "Tu cita quedó agendada. ID: 44444444-4444-4444-4444-444444444401"
    clean = "Perfecto, te muestro lo que necesitas en una lista numerada."
    fake = _FakeProvider([ProviderResponse(text=leak), ProviderResponse(text=clean)])

    with patch("app.agent.provider_factory", return_value=fake), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        out = await process(
            message="agenda una cita",
            tenant_id="taller_01",
            customer_id=None,
            customer_phone=None,
            context=None,
            conversation_id="guard-uuid-test-2",
            reminder_pending=False,
            config=_config(),
            settings=settings,
            http_client=AsyncMock(),
        )

    assert fake.calls == 2
    assert out["reply"] == clean
    assert not _has_uuid_leak(out["reply"])


@pytest.mark.asyncio
async def test_process_safe_fallback_when_model_insists_fake_confirmation():
    from app.agent import process
    from app.config import Settings

    settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    lie = "Se ha programado tu cita para el jueves a las 10 am."
    fake = _FakeProvider([ProviderResponse(text=lie)] * 5)

    with patch("app.agent.provider_factory", return_value=fake), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        out = await process(
            message="agenda para mañana",
            tenant_id="taller_01",
            customer_id=None,
            customer_phone=None,
            context=None,
            conversation_id="guard-confirm-test",
            reminder_pending=False,
            config=_config(),
            settings=settings,
            http_client=AsyncMock(),
        )

    # El modelo insistió en afirmar éxito sin tool: llega el fallback seguro,
    # nunca una confirmación falsa.
    assert out["reply"] == "Un momento, estoy verificando eso con el sistema y te confirmo en seguida."
    assert out["booking_success"] is False


@pytest.mark.asyncio
async def test_promise_with_invented_time_never_reaches_client():
    from app.agent import process
    from app.config import Settings

    settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    # El modelo "programa" una cita con hora inventada sin llamar a ninguna
    # tool y repite la promesa aunque se le corrija.
    lie = "Entendido, te programaré una cita a las 9:30 am. ¿Te gustaría confirmar esta cita?"
    fake = _FakeProvider([ProviderResponse(text=lie)] * 5)

    with patch("app.agent.provider_factory", return_value=fake), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        out = await process(
            message="quiero agendar para mañana pueden ser 9:30 am",
            tenant_id="taller_01",
            customer_id=None,
            customer_phone=None,
            context=None,
            conversation_id="guard-promise-test",
            reminder_pending=False,
            config=_config(),
            settings=settings,
            http_client=AsyncMock(),
        )

    assert fake.calls == 3
    # Nunca se envía la promesa con la hora inventada: llega el fallback seguro.
    assert "9:30" not in out["reply"]
    assert out["reply"] == "Un momento, estoy verificando eso con el sistema y te confirmo en seguida."
    assert out["booking_success"] is False


@pytest.mark.asyncio
async def test_process_service_listing_with_soft_closing_reaches_client():
    """Bug B (28-sep-2026, E2E real 20:28 UTC): el modelo respondió 'que servicios
    tienen' con el listado del catálogo + un cierre suave ('Puede agendar a las
    2 pm...'). El CONFIRMATION-GUARD lo mataba (falso positivo), el modelo
    pivotaba a check_availability de hoy (vacío por min_notice) y respondía
    'no hay horarios'. Ahora el listado legítimo llega al cliente sin iteración
    correctiva."""
    from app.agent import process
    from app.config import Settings

    settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    listing = (
        "¡Hola! En Clínica Dental Sonrisas ofrecemos los siguientes servicios:\n\n"
        "1. **Consulta General** (45 min) - $800.00\n"
        "2. **Limpieza Dental** (30 min) - $500.00\n"
        "3. **Extracción** (60 min) - $1500.00\n\n"
        "Puede agendar a las 2 pm con el Dr. Pérez si desea una consulta."
    )
    fake = _FakeProvider([ProviderResponse(text=listing)])

    with patch("app.agent.provider_factory", return_value=fake), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        out = await process(
            message="que servicios tienen",
            tenant_id="clinic_dent_01",
            customer_id=None,
            customer_phone=None,
            context=None,
            conversation_id="guard-listing-test",
            reminder_pending=False,
            config=_config(),
            settings=settings,
            http_client=AsyncMock(),
        )

    # 100% del contenido del listado llega al cliente (sin iteración correctiva
    # ni fallback seguro del guard agotado).
    assert fake.calls == 1
    assert "Consulta General" in out["reply"]
    assert "Limpieza Dental" in out["reply"]
    assert "Extracción" in out["reply"]
    assert out["reply"] != "Un momento, estoy verificando eso con el sistema y te confirmo en seguida."
    assert out["booking_success"] is False

# ---------------------------------------------------------------------------
# _keycap — numeración "bonita" de opciones para WhatsApp (1️⃣ … 9️⃣)
# ---------------------------------------------------------------------------

def test_keycap_de_numeros_para_whatsapp():
    from app.agent import _keycap

    assert _keycap(1) == "1\ufe0f\u20e3"
    assert _keycap(9) == "9\ufe0f\u20e3"
    # Multi-dígito: no existe keycap simple del 11 en adelante → keycaps
    # PEGADOS (1️⃣0️⃣, 1️⃣2️⃣) para que TODAS las opciones luzcan igual.
    assert _keycap(10) == "1\ufe0f\u20e3" "0\ufe0f\u20e3"
    assert _keycap(12) == "1\ufe0f\u20e3" "2\ufe0f\u20e3"
    assert _keycap(14) == "1\ufe0f\u20e3" "4\ufe0f\u20e3"


def test_strip_keycaps_normaliza_respuestas_copiadas():
    """Si el cliente responde copiando la enumeración ('1️⃣0️⃣'), el parseo
    numérico debe ver '10' — no quedarse con el '1' y agendar el slot 1."""
    from app.agent import _strip_keycaps

    assert _strip_keycaps("1\ufe0f\u20e3") == "1"
    assert _strip_keycaps("1\ufe0f\u20e30\ufe0f\u20e3 para el lunes") == "10 para el lunes"
    assert _strip_keycaps("quiero el 2\ufe0f\u20e3 de la 1\ufe0f\u20e31\ufe0f\u20e3") == (
        "quiero el 2 de la 11"
    )
    # Texto plano y vacíos intactos.
    assert _strip_keycaps("10 para el lunes") == "10 para el lunes"
    assert _strip_keycaps("") == ""
    assert _strip_keycaps(None) is None
