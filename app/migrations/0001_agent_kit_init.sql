-- =============================================================================
-- Agent Kit — esquema propio (database-per-service)
-- =============================================================================
-- Este esquema vive en la base de datos EXCLUSIVA del Agent Kit. NO tiene
-- claves foráneas hacia tablas del anfitrión: `tenant_id` es un identificador
-- lógico (string) provisto por el anfitrión en cada request. La integridad
-- multi-tenant se garantiza filtrando SIEMPRE por `tenant_id`.
--
-- Patrón: silo-ready, pool-deployed (una BD central, aislamiento por columna).
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------------------
-- ai_agent_configs — configuración del agente por tenant (propiedad del agente)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ai_agent_configs (
    tenant_id             VARCHAR(50) PRIMARY KEY,
    agent_name            VARCHAR(50)  NOT NULL DEFAULT 'Valeria',
    tone                  VARCHAR(100) NOT NULL DEFAULT 'Empático, profesional y formal',
    model_name            VARCHAR(100) NOT NULL DEFAULT 'gemini-3.6-flash',
    llm_model_id          BIGINT       NULL,
    temperature           NUMERIC(4, 2) NOT NULL DEFAULT 0.7,
    max_output_tokens     INTEGER      NOT NULL DEFAULT 1024,
    top_p                 NUMERIC(4, 2) NOT NULL DEFAULT 0.95,
    embedding_model       VARCHAR(100) NOT NULL DEFAULT 'gemini-embedding-2',
    system_prompt_override TEXT        NULL,
    updated_at            TIMESTAMP    NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- llm_providers / llm_models — registro de proveedores de IA (propiedad del agente)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS llm_providers (
    id                 BIGSERIAL PRIMARY KEY,
    name               VARCHAR(50)  NOT NULL UNIQUE,
    display_name       VARCHAR(100) NOT NULL,
    api_key_encrypted  TEXT         NULL,
    config             JSONB        NULL,
    is_active          BOOLEAN      NOT NULL DEFAULT TRUE,
    default_model_id   BIGINT       NULL,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT llm_providers_name_check
        CHECK (name IN ('gemini','anthropic','openai','cohere','ollama','openrouter','open_source','custom'))
);

CREATE TABLE IF NOT EXISTS llm_models (
    id                BIGSERIAL PRIMARY KEY,
    provider_id       BIGINT       NOT NULL REFERENCES llm_providers(id) ON DELETE CASCADE,
    name              VARCHAR(100) NOT NULL,
    family            VARCHAR(50)  NULL,
    max_input_tokens  INTEGER      NULL,
    supports_tools    BOOLEAN      NOT NULL DEFAULT TRUE,
    supports_vision   BOOLEAN      NOT NULL DEFAULT FALSE,
    is_whitelisted    BOOLEAN      NOT NULL DEFAULT FALSE,
    cost_per_1k_in    NUMERIC(10, 4) NULL,
    cost_per_1k_out   NUMERIC(10, 4) NULL,
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (provider_id, name)
);

-- FK diferida: llm_providers.default_model_id -> llm_models.id
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'llm_providers_default_model_fk'
    ) THEN
        ALTER TABLE llm_providers
            ADD CONSTRAINT llm_providers_default_model_fk
            FOREIGN KEY (default_model_id) REFERENCES llm_models(id) ON DELETE SET NULL;
    END IF;
END $$;

-- FK ai_agent_configs.llm_model_id -> llm_models.id
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'ai_agent_configs_llm_model_fk'
    ) THEN
        ALTER TABLE ai_agent_configs
            ADD CONSTRAINT ai_agent_configs_llm_model_fk
            FOREIGN KEY (llm_model_id) REFERENCES llm_models(id) ON DELETE SET NULL;
    END IF;
END $$;

-- ---------------------------------------------------------------------------
-- message_embeddings — memoria conversacional vectorial (tenant_id scoped)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS message_embeddings (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   VARCHAR(50) NOT NULL,
    customer_id UUID        NULL,
    message_id  UUID        NULL,
    role        VARCHAR(20) NOT NULL,
    content     TEXT        NOT NULL,
    embedding   VECTOR(768) NULL,
    metadata    JSONB       NULL,
    created_at  TIMESTAMP   NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS message_embeddings_tenant_customer_created_idx
    ON message_embeddings (tenant_id, customer_id, created_at);
CREATE INDEX IF NOT EXISTS message_embeddings_role_idx
    ON message_embeddings (role);
CREATE INDEX IF NOT EXISTS message_embeddings_embedding_hnsw_idx
    ON message_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS message_embeddings_content_trgm_idx
    ON message_embeddings USING gin (content gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- FAQ RAG — base de conocimiento por tenant y sus vectores
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS faq_entries (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   VARCHAR(50)  NOT NULL,
    question    VARCHAR(500) NOT NULL,
    answer      TEXT         NOT NULL,
    lang        VARCHAR(5)   NOT NULL DEFAULT 'es',
    is_active   BOOLEAN      NOT NULL DEFAULT TRUE,
    miss_count  INTEGER      NOT NULL DEFAULT 0,
    created_at  TIMESTAMP    NOT NULL DEFAULT now(),
    updated_at  TIMESTAMP    NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS faq_entries_tenant_idx ON faq_entries (tenant_id);

CREATE TABLE IF NOT EXISTS faq_embeddings (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     VARCHAR(50) NOT NULL,
    faq_entry_id  BIGINT      NOT NULL REFERENCES faq_entries(id) ON DELETE CASCADE,
    embedding     VECTOR(768) NULL,
    created_at    TIMESTAMP   NOT NULL DEFAULT now(),
    UNIQUE (faq_entry_id)
);

CREATE INDEX IF NOT EXISTS faq_embeddings_tenant_idx ON faq_embeddings (tenant_id);
CREATE INDEX IF NOT EXISTS faq_embeddings_embedding_hnsw_idx
    ON faq_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
