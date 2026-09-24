from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="/app/.env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    agent_bind_host: str = "0.0.0.0"
    agent_port: int = 8000
    agent_log_level: str = "info"

    gemini_api_key: str = ""
    agent_api_token: str = ""

    db_dsn: str = "postgresql://chatbot:secret@app:5432/chatbot"
    laravel_api_url: str = "http://app/api/v1"

    gemini_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-2"

    central_domain: str = "turnia.test"
    catalog_large_threshold: int = 50
