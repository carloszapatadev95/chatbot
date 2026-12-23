-- Estado de plan comercial acordado por conversación (router de planes).
-- Aislado por tenant_id; conversation_key es el conversation_id del host
-- (en Laravel: cart:{tenant}:{phone}). Almacena solo la clave del plan
-- (starter / negocio / pro): precio y capacidad se derivan del catálogo vigente
-- del tenant en cada turno, así el admin cambia el prompt y el estado no queda
-- con datos viejos.
CREATE TABLE IF NOT EXISTS conversation_plan_states (
    tenant_id         VARCHAR(50)  NOT NULL,
    conversation_key  VARCHAR(200) NOT NULL,
    plan_key          VARCHAR(80)  NOT NULL,
    updated_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_key)
);

CREATE INDEX IF NOT EXISTS conversation_plan_states_tenant_idx
    ON conversation_plan_states (tenant_id);
