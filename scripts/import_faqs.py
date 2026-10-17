#!/usr/bin/env python3
"""Importa la base de conocimientos (FAQs) del host al RAG del Agent Kit.

Orquestador que corre en el HOST. Dos pasos:

  1. Extrae las FAQs del host de referencia (`chatbot-whashat`) desde su
     propia BD (vía artisan tinker: `faq_entries`).
  2. Las envía por stdin al worker `scripts/faq_import_worker.py` que corre
     dentro del contenedor `agent-kit` y las inserta (con embedding
     regenerado por el pipeline del kit) en `faq_entries` + `faq_embeddings`.

El contenido (pregunta/respuesta) es dato de negocio: el host es su fuente
de verdad. El kit solo mantiene la PROYECCIÓN para su RAG (embeddings +
índice). Idempotente: re-ejecutar tras editar FAQs en el panel del host.

Uso:
    python3 scripts/import_faqs.py                 # extraer del host + importar
    python3 scripts/import_faqs.py --in faqs.json  # importar desde un JSON previo

NOTA (hasta el push E1 del plan): toda edición de FAQs en el panel del host
requiere re-ejecutar este import, o la KB del agente queda desactualizada.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

HOST_CONTAINER = "chatbot-app"
AGENT_CONTAINER = "agent-kit"
WORKER_PATH = "/app/scripts/faq_import_worker.py"

TINKER_EXTRACT = [
    "docker",
    "exec",
    HOST_CONTAINER,
    "php",
    "/var/www/html/artisan",
    "tinker",
    "--execute",
    "echo json_encode(DB::table('faq_entries')"
    "->orderBy('tenant_id')->orderBy('id')"
    "->get(['tenant_id','question','answer','lang','is_active']));",
]


def extract_from_host() -> str:
    """Extrae las FAQs de la BD del host como JSON (una línea con '[' inicial)."""
    proc = subprocess.run(
        TINKER_EXTRACT, capture_output=True, text=True, check=True
    )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("["):
            return line
    raise RuntimeError(
        f"No se pudo extraer FAQs del host. stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in",
        dest="infile",
        help="JSON ya extraído (por defecto se extrae del host por tinker)",
    )
    args = parser.parse_args()

    data = open(args.infile, encoding="utf-8").read() if args.infile else extract_from_host()
    faqs = json.loads(data)
    tenants = sorted({f.get("tenant_id") for f in faqs})
    print(f"Origen: {len(faqs)} FAQs en {len(tenants)} tenants: {', '.join(tenants)}")

    proc = subprocess.run(
        ["docker", "exec", "-i", AGENT_CONTAINER, "python", WORKER_PATH],
        input=data,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
