from __future__ import annotations

import logging

import psycopg

logger = logging.getLogger(__name__)


async def insert_message(
    conn: psycopg.AsyncConnection,
    *,
    tenant_id: str,
    customer_id: str | None,
    message_id: str | None,
    role: str,
    content: str,
    embedding: list[float] | None,
    metadata: dict | None = None,
) -> None:
    await conn.execute(
        """
        INSERT INTO message_embeddings (tenant_id, customer_id, message_id, role, content, embedding, metadata)
        VALUES (%(tenant_id)s, %(customer_id)s, %(message_id)s, %(role)s, %(content)s, %(embedding)s, %(metadata)s)
        """,
        {
            "tenant_id": tenant_id,
            "customer_id": customer_id,
            "message_id": message_id,
            "role": role,
            "content": content,
            "embedding": str(embedding) if embedding else None,
            "metadata": metadata,
        },
    )


async def retrieve_top_k(
    conn: psycopg.AsyncConnection,
    *,
    tenant_id: str,
    customer_id: str | None,
    query_embedding: list[float],
    k: int = 5,
) -> list[dict]:
    where_clauses = ["tenant_id = %(tenant_id)s"]
    params: dict = {
        "tenant_id": tenant_id,
        "embedding": str(query_embedding),
        "k": k,
    }

    if customer_id:
        where_clauses.append("customer_id = %(customer_id)s")
        params["customer_id"] = customer_id

    where_sql = " AND ".join(where_clauses)

    cur = await conn.execute(
        f"""
        SELECT content, role, created_at,
               1 - (embedding <=> %(embedding)s::vector) AS similarity
          FROM message_embeddings
         WHERE {where_sql}
           AND embedding IS NOT NULL
         ORDER BY embedding <=> %(embedding)s::vector
         LIMIT %(k)s
        """,
        params,
    )

    rows = await cur.fetchall()
    return [dict(r) for r in rows]
