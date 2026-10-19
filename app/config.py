from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración del microservicio **Agent Kit**.

    Identidad de servicio: todas las variables de entorno usan el prefijo
    ``AGENT_``. Por compatibilidad con instalaciones previas se aceptan los
    nombres antiguos ``DB_DSN`` y ``LARAVEL_API_URL`` como alias (ver
    ``validation_alias``); el nombre nuevo es el recomendado.
    """

    model_config = SettingsConfigDict(
        env_file="/app/.env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    # --- Identidad / servidor ---
    agent_bind_host: str = "0.0.0.0"
    agent_port: int = 8000
    agent_log_level: str = "info"
    agent_api_token: str = ""

    # --- Almacenamiento propio (database-per-service) ---
    # El Agent Kit es dueño de su PostgreSQL + pgvector. NUNCA apunta a la BD
    # de un anfitrión.
    db_dsn: str = Field(
        default="postgresql://agentkit:agentkit@agent-db:5432/agentkit",
        validation_alias=AliasChoices("AGENT_DB_DSN", "DB_DSN"),
    )
    db_connect_timeout: int = 5

    # --- Contrato de tools del anfitrión (agnóstico) ---
    # Base URL del adaptador que implementa `openapi-agent-tools.yaml`.
    tool_base_url: str = Field(
        default="http://localhost:8080/api/v1",
        validation_alias=AliasChoices("AGENT_TOOL_BASE_URL", "LARAVEL_API_URL"),
    )
    tool_timeout_seconds: float = 15.0

    # --- Integración GeoLub (inteligencia de mercado, OPCIONAL) ---
    # Las tools de mercado SOLO se exponen a los tenants del allowlist
    # GEO_LUB_TENANTS (ids separados por coma) y si hay token configurado.
    # Sin token o sin allowlist quedan OCULTAS para todos (R1: aislamiento).
    geolub_base_url: str = Field(
        default="http://host.docker.internal:8080/api/v1",
        validation_alias=AliasChoices("GEO_LUB_API_URL", "GEOLUB_API_URL"),
    )
    geolub_api_token: str = Field(
        default="",
        validation_alias=AliasChoices("GEO_LUB_API_TOKEN", "GEOLUB_API_TOKEN"),
    )
    geolub_tenants: str = Field(
        default="",
        validation_alias=AliasChoices("GEO_LUB_TENANTS", "GEOLUB_TENANTS"),
    )
    geolub_timeout_seconds: float = 12.0

    # --- Clave de cifrado en reposo de las API keys de proveedores ---
    # Fernet (base64, 32 bytes). Ver `app/provider_keys.py`.
    agent_encryption_key: str = ""

    # --- LLM por defecto / fallback legacy ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-2"

    # --- Presentación / negocio ---
    central_domain: str = "turnia.test"
    catalog_large_threshold: int = 50
