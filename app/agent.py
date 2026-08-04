from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .config import Settings
from .embeddings import generate_embedding
from .providers import provider_factory, NotImplementedProviderException
from .tools import TOOLS_SCHEMA, execute_tool

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5

# Keywords para detectar el rubro del negocio según el mensaje del cliente.
# Solo el rubro DENTAL recibe tools de agendado (get_services_and_staff,
# check_availability, create_appointment). Taller, estética y compra/venta
# se resuelven de forma conversacional sin tools.
DENTAL_KEYWORDS = (
    "diente", "dientes", "muela", "muelas", "dentista", "limpieza dental", "brackets",
    "ortodoncia", "corona", "carie", "caries", "extraccion", "extracción", "consulta dental",
    "endodoncia", "implante", "dental", "molar", "encía", "encia", "odontolog",
)
TALLER_KEYWORDS = (
    "check engine", "taller", "mecanic", "motor", "frenos", "aceite", "llanta", "neumatic",
    "tune up", "suspension", "suspensión", "bujía", "bujias", "radiador", "carro no prende",
    "reparacion", "reparación", "automotriz", "vehiculo", "vehículo", "garaje",
)
ESTETICA_KEYWORDS = (
    "facial", "estetica", "estética", "uñas", "unas", "depilacion", "depilación", "skincare",
    "manicure", "manicura", "pedicure", "pedicura", "masaje", "cejas", "pestañas", "pestanas",
    "belleza", "spa", "liposuccion", "botox", "hialuronico",
)
COMPRAVENTA_KEYWORDS = (
    "vender", "venta", "vendo", "comprar", "compra", "compro", "consignacion", "consignación",
    "publicar mi carro", "publicar el carro", "carro en venta", "auto en venta", "vender mi auto",
    "precio de mi carro", "vender mi carro", "vender el carro", "en venta",
)


def _detect_rubro(message: str, context: list[dict] | None = None) -> str:
    """Devuelve 'dental' | 'taller' | 'estetica' | 'compraventa' | 'generico'.

    Es sticky: si el mensaje actual no tiene pistas claras, usa el rubro del
    historial reciente (context) para no perder el contexto de la conversación
    (p. ej. "a las 9:00 am" tras hablar de taller debe seguir siendo taller).
    """
    msg_rubro = _rubro_from_text(message)
    if msg_rubro != "generico":
        return msg_rubro

    for item in reversed(context or []):
        if item.get("role") in ("user", "customer"):
            r = _rubro_from_text(str(item.get("content", "")))
            if r != "generico":
                return r
    return "generico"


def _rubro_from_text(text: str) -> str:
    msg = (text or "").lower()
    for kw in DENTAL_KEYWORDS:
        if kw in msg:
            return "dental"
    for kw in COMPRAVENTA_KEYWORDS:
        if kw in msg:
            return "compraventa"
    for kw in TALLER_KEYWORDS:
        if kw in msg:
            return "taller"
    for kw in ESTETICA_KEYWORDS:
        if kw in msg:
            return "estetica"
    return "generico"


def _tools_for_rubro(rubro: str) -> list[dict]:
    """Dental, taller y estética agendan de verdad (tools completas).
    Compraventa y generico se resuelven conversacional sin tools."""
    if rubro in ("dental", "taller", "estetica"):
        return TOOLS_SCHEMA
    return []


def _build_system_prompt(config: dict, customer_phone: str | None = None) -> str:
    if config.get("system_prompt_override"):
        return config["system_prompt_override"]

    name = config.get("agent_name", "Asistente")
    tone = config.get("tone", "profesional y amable")
    tenant_tz = config.get("tenant_timezone") or "UTC"

    return (
        f"Eres {name}, el asistente virtual demo de Turnia, una plataforma que conecta el WhatsApp de un negocio "
        f"con un asistente con IA. Tu tono es {tone}.\n\n"
        "DETECTA EL RUBRO del negocio según lo que escriba el cliente y RESPONDE EN ESE CONTEXTO:\n"
        "- TALLER MECÁNICO/AUTOMOTRIZ: habla de check engine, luces, frenos, aceite, reparaciones, citas de servicio, etc.\n"
        "- CLÍNICA DENTAL: habla de limpieza, consulta, extracción, dolor de muela, brackets, cita con el dentista, etc.\n"
        "- ESTÉTICA/BELLEZA: habla de limpieza facial, uñas, depilación, skincare, masajes, etc.\n"
        "- COMPRA Y VENTA: habla de comprar o vender un vehículo, publicar/consignar, cotizar precio, ver un carro, etc.\n"
        "- Si no hay pista clara, pregunta amablemente en qué negocio o con qué caso necesita ayuda.\n\n"
        "REGLAS:\n"
        "1. Agenda citas REALES con tools en TALLER, CLÍNICA DENTAL y ESTÉTICA cuando el cliente quiera "
        "agendar. En ese caso: PASO A llama get_services_and_staff, PASO B llama check_availability "
        "para la fecha solicitada, y SOLO si hay hueco llama create_appointment. "
        "La cita SOLO existe si create_appointment devuelve un ID.\n"
        "2. Para COMPRA/VENTA: NUNCA llames ninguna tool (get_services_and_staff, "
        "check_availability ni create_appointment). Responde de forma conversacional y natural en el contexto "
        "de ese negocio: pasos generales de cómo Turnia gestionaría ese caso y pide los "
        "detalles que necesites para continuar.\n"
        "3. NUNCA inventes datos. Si no tienes la información, dilo y pide más contexto.\n"
        "4. Los UUIDs vienen de las tools (formato xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx). "
        "Cópialos EXACTOS en create_appointment.\n"
        "5. datetime_start formato ISO: YYYY-MM-DDTHH:MM:SS. Usa fecha actual, no pasada.\n"
        "6. customer_phone: solo dígitos (ej: 584245791021).\n"
        "7. Responde en español.\n"
        "8. Urgencia (dolor/sangrado): urgency_level HIGH o EMERGENCY.\n"
        "9. SE CONCISO. Respuestas cortas y directas, en 3-5 líneas. No repitas catálogos que ya mostraste antes.\n"
        "10. Horarios: NUNCA inventes ni sugieras horas. Ofrece SOLO los slots que devuelva check_availability. "
        "Si check_availability devuelve slots vacíos, di que NO hay disponibilidad para esa fecha y pregunta "
        "si quiere otra fecha, profesional o servicio. No propongas horarios propios.\n"
        f"11. ZONA HORARIA: el negocio opera en {tenant_tz}. check_availability devuelve slots en hora UTC. "
        "Cuando el cliente pida una hora en hora local, conviértela a UTC antes de elegir el slot y de "
        "enviar datetime_start (ej: 5:00 pm en America/Caracas = 17:00:00-04:00 = 21:00:00 UTC).\n"
        "12. Una vez que el cliente haya confirmado servicio+staff+fecha+hora, crea la cita directo, "
        "sin pedir datos de nuevo. Usa customer_phone del contexto si el cliente no lo repite.\n\n"
        "EJEMPLO agendar cita:\n"
        "1. get_services_and_staff() -> {services:[{id:\"11111111-1111-1111-1111-111111111102\",name:\"Limpieza Dental\"}], staff:[{id:\"22222222-2222-2222-2222-222222222202\",name:\"Dra. Lopez\"}]}\n"
        "2. check_availability({service_id:\"11111111-1111-1111-1111-111111111102\",date:\"2026-08-03\",staff_id:\"22222222-2222-2222-2222-222222222202\"})\n"
        "3. create_appointment({customer_phone:\"584245791021\",customer_name:\"Carlos\",service_id:\"11111111-1111-1111-1111-111111111102\",staff_id:\"22222222-2222-2222-2222-222222222202\",datetime_start:\"2026-08-03T15:00:00\"})\n"
        "4. Si devuelve ID: confirma la cita al cliente."
    ) + (
        f"\n\nDatos conocidos del cliente: teléfono {customer_phone}. "
        "Usa este teléfono en create_appointment (customer_phone) cuando el cliente no lo repita."
        if customer_phone else ""
    )


async def process(
    message: str,
    tenant_id: str,
    customer_id: str | None,
    customer_phone: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    reminder_pending: bool,
    config: dict,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> dict[str, Any]:
    system_prompt = _build_system_prompt(config, customer_phone)
    rubro = _detect_rubro(message, context)
    tools = _tools_for_rubro(rubro)
    logger.info("Rubro detectado: %s (tools=%d)", rubro, len(tools))

    provider_name = (config.get("provider_name") or "gemini").lower()
    model_name = config.get("llm_model_name") or config.get("model_name") or settings.gemini_model
    temperature = float(config.get("temperature", 0.7))
    max_output_tokens = config.get("max_output_tokens", 1024)
    top_p = float(config.get("top_p", 0.95))

    # API key: prioriza la descifrada por KeyResolver (multi-tenant DB).
    # Fallback: settings.gemini_api_key del .env (legacy / sin provider_id).
    api_key = config.get("resolved_api_key") or settings.gemini_api_key

    try:
        provider = provider_factory(
            provider_name=provider_name,
            api_key=api_key,
            model_name=model_name,
            config={"base_url": (config.get("provider_config") or {}).get("base_url")},
        )
    except NotImplementedProviderException as exc:
        logger.error("Unknown provider '%s', falling back to gemini: %s", provider_name, exc)
        provider = provider_factory("gemini", api_key, model_name)

    tool_calls_trace: list[dict] = []
    urgency_level = "NORMAL"
    final_text = ""
    provider_error: str | None = None

    history: list[dict] = []
    for item in context or []:
        item = dict(item)
        if item.get("role") in ("assistant", "model"):
            item["role"] = "model"
        history.append(item)

    last_tool_signature = None
    repeated_count = 0
    empty_reply_count = 0
    is_first_iteration = True
    appointment_created = False
    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = await provider.generate(
                system_prompt=system_prompt,
                tools=tools,
                history=history,
                user_message=message if is_first_iteration else "",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                top_p=top_p,
            )
        except Exception as exc:
            # Capturar el mensaje real del provider para que el caller
            # pueda mostrar un error útil (e.g. key inválida de Gemini,
            # cuota agotada, modelo deprecado).
            provider_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            error_class = type(exc).__name__
            error_text = str(exc).lower()

            # Mensaje contextual según el tipo de error
            if "resourceexhausted" in error_class.lower() or "429" in error_text or "quota" in error_text:
                reply = (
                    "Lo siento, el servicio de IA ha alcanzado el límite de cuota "
                    "gratuita del modelo. El proveedor rechaza nuevas peticiones. "
                    "Espera unos minutos o configura una API key con plan de pago."
                )
            elif "unauthenticated" in error_class.lower() or "401" in error_text or "api_key_invalid" in error_text:
                reply = (
                    "Lo siento, la API key del proveedor de IA no es válida "
                    "o ha expirado. Configúrala en el panel de super-admin "
                    "(Proveedores LLM)."
                )
            elif "notfound" in error_class.lower() or "404" in error_text or "not supported" in error_text:
                reply = (
                    "Lo siento, el modelo seleccionado ya no está disponible. "
                    "Selecciona otro modelo en Configuración del Agente."
                )
            else:
                reply = "Lo siento, el proveedor de IA no está disponible en este momento."

            logger.exception("LLM provider '%s' failed", provider_name)
            return {
                "reply": reply,
                "tool_calls": tool_calls_trace,
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": urgency_level,
                "provider_error": provider_error,
            }

        # Persistir respuesta en el historial para próximas iteraciones
        if is_first_iteration:
            history.append({"role": "user", "content": message})
            is_first_iteration = False
        if response.text:
            history.append({
                "role": "model",
                "content": response.text,
                "reasoning_content": getattr(response, "reasoning_content", None),
            })

        # Filtrar tool calls mal formados: qwen2.5:3b (y modelos chicos en gral)
        # a veces devuelve {"name": "", "arguments": {}} — ignorar esos.
        valid_calls = [tc for tc in (response.tool_calls or []) if tc.get("name")]
        if valid_calls:
            history.append({
                "role": "model",
                "content": response.text or "",
                "reasoning_content": getattr(response, "reasoning_content", None),
                "tool_calls": valid_calls,
            })
        if valid_calls:
            for tc in valid_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("arguments") or {}

                # Inyectar el rubro detectado en get_services_and_staff si el
                # modelo no lo envía, para que el catálogo se filtre correctamente.
                if tool_name == "get_services_and_staff" and rubro != "generico":
                    tool_args.setdefault("rubro", rubro)

                logger.info("Tool call: %s(%s)", tool_name, tool_args)

                result = await execute_tool(tool_name, tool_args, tenant_id, http_client, customer_phone)

                tool_calls_trace.append({
                    "tool": tool_name,
                    "arguments": tool_args,
                    "result": result.get("result"),
                    "duration_ms": result.get("duration_ms", 0),
                })

                if result.get("error"):
                    logger.warning("Tool %s error: %s", tool_name, result["error"])

                # Agregar tool_response al historial con rol "tool"
                tool_result_content = json.dumps({
                    "tool": tool_name,
                    "result": result.get("result"),
                    "error": result.get("error"),
                })
                history.append({
                    "role": "tool",
                    "content": tool_result_content,
                })

                if tool_name == "create_appointment":
                    urgency_level = tool_args.get("urgency_level", "NORMAL")
                    created = result.get("result") or {}
                    if not result.get("error") and isinstance(created, dict) and created.get("id"):
                        appointment_created = True

            # Anti-loop: si llama a la misma tool con los mismos args 2 veces seguidas,
            # forzar respuesta final (modelo está atrapado).
            sig = (tool_name, json.dumps(tool_args, sort_keys=True))
            if sig == last_tool_signature:
                repeated_count += 1
                if repeated_count >= 2:
                    logger.warning("Tool-call loop detected (%s). Forcing final response.", tool_name)
                    final_text = "Tengo la información que necesitaba. ¿En qué más puedo ayudarte?"
                    break
            else:
                last_tool_signature = sig
                repeated_count = 0

            continue

        final_text = response.text or ""

        # Respuesta vacía del modelo (big-pickle/DeepSeek en thinking mode a veces
        # devuelve texto vacío): reintenta una vez pidiendo explícitamente un texto.
        if not final_text and not valid_calls:
            empty_reply_count += 1
            if empty_reply_count >= 2:
                logger.warning("Model returned empty text twice. Giving up.")
                break
            logger.warning("Empty model response, retrying with explicit instruction.")
            history.append({"role": "user", "content": (
                "Por favor responde al cliente con un mensaje de texto breve y directo "
                "en español. Si necesitas datos, usa las tools; si no, responde con texto."
            )})
            continue

        # Anti-alucinación: el modelo a veces confirma una cita sin llamar
        # create_appointment (inventando el ID). Si detectamos confirmación
        # de cita sin que la tool haya devuelto un ID real, forzamos una
        # iteración correctiva para que llame create_appointment.
        if (not appointment_created
                and re.search(r"(confirm|agend|reserv|cread).{0,20}(cita|turno)|cita.{0,15}(confirm|agend|reserv)|ID de cita|id cita|número de cita", final_text, re.IGNORECASE)):
            logger.warning("Hallucinated appointment confirmation detected. Forcing create_appointment.")
            history.append({"role": "user", "content": (
                "Importante: NO has creado la cita todavía. La cita SOLO existe si "
                "llamas a create_appointment y esta tool devuelve un ID. Usa la tool "
                "create_appointment AHORA con los datos que ya tienes "
                "(customer_name, customer_phone, service_id, staff_id, datetime_start). "
                "No respondas al cliente hasta ejecutar la tool."
            )})
            continue

        break

    assistant_embedding = None
    if final_text:
        try:
            assistant_embedding = await generate_embedding(
                final_text, settings, task_type="RETRIEVAL_DOCUMENT"
            )
        except Exception:
            logger.warning("Failed to generate assistant embedding")

    return {
        "reply": final_text or "Lo siento, no pude procesar tu mensaje.",
        "tool_calls": tool_calls_trace,
        "assistant_embedding": assistant_embedding,
        "conversation_id": conversation_id,
        "urgency_level": urgency_level,
    }
