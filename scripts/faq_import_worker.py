#!/usr/bin/env python3
"""Worker de importación de FAQs al RAG propio del Agent Kit.

Se ejecuta DENTRO del contenedor `agent-kit` (el repo está montado en /app).
Lee por stdin un array JSON:

    [{"tenant_id": "...", "question": "...", "answer": "...",
      "lang": "es", "is_active": true}, ...]

Por cada FAQ:
  1. Genera el embedding de la PREGUNTA con el pipeline propio del kit
     (`generate_embedding`, task_type=RETRIEVAL_DOCUMENT) usando el
     `embedding_model` de la config del tenant (mismo modelo con el que
     `/chat` embedea las queries) o el default de settings.
  2. Upsert idempotente por (tenant_id, question): borra la entrada previa
     y su embedding, y reinserta con el embedding recién regenerado.

Idempotente: re-ejecutar no duplica (la clave natural es tenant+pregunta).

Uso (el orquestador `scripts/import_faqs.py` lo invoca):
    docker exec -i agent-kit python /app/scripts/faq_import_worker.py < faqs.json
"""

from __future__ import annotations

import asyncio
import json
import sys

# El worker corre como script suelto: /app debe estar en sys.path para
# importar los módulos del propio agente.
sys.path.insert(0, "/app")

import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from app.deps import get_settings  # noqa: E402
from app.embeddings import generate_embedding  # noqa: E402
from app.faq_text import normalize_faq_text  # noqa: E402


async def main() -> None:
    faqs = json.load(sys.stdin)
    if not isinstance(faqs, list):
        raise SystemExit("Entrada inválida: se esperaba un array JSON de FAQs")

    settings = get_settings()
    imported = failed = skipped = 0

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True, row_factory=dict_row
    ) as conn:
        for faq in faqs:
            tenant_id = (faq.get("tenant_id") or "").strip()
            question = (faq.get("question") or "").strip()
            answer = faq.get("answer") or ""
            if not tenant_id or not question or not answer:
                skipped += 1
                print(f"SKIP fila inválida: {json.dumps(faq, ensure_ascii=False)[:80]}")
                continue
            try:
                # Mismo embedding_model que usa /chat para las queries del tenant.
                cur = await conn.execute(
                    "SELECT embedding_model FROM ai_agent_configs WHERE tenant_id = %s",
                    (tenant_id,),
                )
                row = await cur.fetchone()
                emb_model = (row or {}).get("embedding_model")

                # D5: se embedea la pregunta NORMALIZADA (casefold, sin tildes
                # ni puntuación) — el mismo espacio vectorial que usa
                # _try_faq_rag para las queries de los clientes.
                embedding = await generate_embedding(
                    normalize_faq_text(question),
                    settings,
                    task_type="RETRIEVAL_DOCUMENT",
                    embedding_model=emb_model,
                )
                if not embedding:
                    raise RuntimeError("el pipeline devolvió un embedding vacío")

                vec = "[" + ",".join(f"{x:.9g}" for x in embedding) + "]"

                # Upsert manual (no hay UNIQUE(tenant_id, question) en el esquema):
                # borrar previo + insertar fresco.
                await conn.execute(
                    "DELETE FROM faq_embeddings WHERE faq_entry_id IN ("
                    "    SELECT id FROM faq_entries WHERE tenant_id = %s AND question = %s)",
                    (tenant_id, question),
                )
                await conn.execute(
                    "DELETE FROM faq_entries WHERE tenant_id = %s AND question = %s",
                    (tenant_id, question),
                )
                cur = await conn.execute(
                    "INSERT INTO faq_entries (tenant_id, question, answer, lang, is_active) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                    (
                        tenant_id,
                        question,
                        answer,
                        faq.get("lang") or "es",
                        bool(faq.get("is_active", True)),
                    ),
                )
                entry = await cur.fetchone()
                await conn.execute(
                    "INSERT INTO faq_embeddings (tenant_id, faq_entry_id, embedding) "
                    "VALUES (%s, %s, %s::vector)",
                    (tenant_id, entry["id"], vec),
                )
                imported += 1
                print(f"OK {tenant_id} :: {question[:60]}")
            except Exception as exc:  # noqa: BLE001 — el import continúa fila a fila
                failed += 1
                print(f"FAIL {tenant_id} :: {question[:60]} :: {exc}", file=sys.stderr)

    print(
        json.dumps(
            {
                "imported": imported,
                "skipped": skipped,
                "failed": failed,
                "total": len(faqs),
            }
        )
    )


asyncio.run(main())
