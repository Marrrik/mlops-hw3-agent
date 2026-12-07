-- Agent database. Source of truth for identities, dialogs, requests, memory facts,
-- proposals and the knowledge-base corpus. Qdrant holds only derived vector indexes.

CREATE TABLE IF NOT EXISTS principals (
  namespace   text NOT NULL,
  user_id     text NOT NULL,
  tenant_id   text NOT NULL,
  role        text NOT NULL CHECK (role IN ('user', 'operator')),
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (namespace, user_id)
);

CREATE TABLE IF NOT EXISTS api_tokens (
  token_sha256 text PRIMARY KEY,
  namespace    text NOT NULL,
  user_id      text NOT NULL,
  source       text NOT NULL DEFAULT 'env',
  created_at   timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (namespace, user_id) REFERENCES principals (namespace, user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conversations (
  conversation_id uuid PRIMARY KEY,
  namespace       text NOT NULL,
  user_id         text NOT NULL,
  tenant_id       text NOT NULL,
  title           text,
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_owner ON conversations (namespace, user_id, created_at);

CREATE TABLE IF NOT EXISTS requests (
  request_id          uuid PRIMARY KEY,
  conversation_id     uuid NOT NULL REFERENCES conversations ON DELETE CASCADE,
  namespace           text NOT NULL,
  user_id             text NOT NULL,
  idempotency_key     text,
  attempt             int  NOT NULL DEFAULT 1,
  retry_of            uuid,
  input_text          text NOT NULL,
  input_sha256        text NOT NULL,
  state               text NOT NULL CHECK (state IN ('running', 'completed', 'cancelled', 'failed', 'limited')),
  state_reason        text,
  config_name         text NOT NULL,
  config_version      text NOT NULL,
  prompt_version      text NOT NULL,
  index_version       text,
  tool_schema_version text NOT NULL,
  app_version         text NOT NULL,
  model               text NOT NULL,
  trace_id            text,
  partial_text        text,
  final_text          text,
  sources             jsonb,
  started_at          timestamptz NOT NULL DEFAULT now(),
  first_token_at      timestamptz,
  finished_at         timestamptz,
  ttft_ms             double precision,
  duration_ms         double precision,
  llm_calls           int NOT NULL DEFAULT 0,
  llm_retries         int NOT NULL DEFAULT 0,
  tool_calls          int NOT NULL DEFAULT 0,
  input_tokens        int NOT NULL DEFAULT 0,
  output_tokens       int NOT NULL DEFAULT 0,
  cost_estimate       double precision,
  cost_note           text,
  metrics             jsonb NOT NULL DEFAULT '{}'::jsonb
);
-- At most one running request per conversation: the second one gets 409.
CREATE UNIQUE INDEX IF NOT EXISTS requests_one_running ON requests (conversation_id) WHERE state = 'running';
CREATE INDEX IF NOT EXISTS requests_ns ON requests (namespace, started_at);

-- Idempotency of user messages: key is unique per (namespace, user, conversation).
CREATE TABLE IF NOT EXISTS request_keys (
  namespace         text NOT NULL,
  user_id           text NOT NULL,
  conversation_id   uuid NOT NULL,
  idempotency_key   text NOT NULL,
  input_sha256      text NOT NULL,
  latest_request_id uuid NOT NULL,
  created_at        timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (namespace, user_id, conversation_id, idempotency_key)
);

-- History holds only completed turns; partial answers stay in requests.partial_text.
CREATE TABLE IF NOT EXISTS messages (
  message_id      bigserial PRIMARY KEY,
  conversation_id uuid NOT NULL REFERENCES conversations ON DELETE CASCADE,
  request_id      uuid NOT NULL,
  role            text NOT NULL CHECK (role IN ('user', 'assistant')),
  content         text NOT NULL,
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conv ON messages (conversation_id, message_id);

CREATE TABLE IF NOT EXISTS llm_calls (
  id             bigserial PRIMARY KEY,
  request_id     uuid NOT NULL,
  step           int  NOT NULL,
  attempt        int  NOT NULL,
  model          text,
  prompt_version text,
  params         jsonb,
  input_messages jsonb,
  output_text    text,
  tool_calls     jsonb,
  status         text NOT NULL,
  error          text,
  finish_reason  text,
  input_tokens   int,
  output_tokens  int,
  usage_source   text,
  ttft_ms        double precision,
  duration_ms    double precision,
  cost_estimate  double precision,
  created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS llm_calls_req ON llm_calls (request_id);

CREATE TABLE IF NOT EXISTS tool_calls (
  id          bigserial PRIMARY KEY,
  request_id  uuid,
  step        int,
  tool_name   text NOT NULL,
  arguments   jsonb,
  status      text NOT NULL,
  error_code  text,
  result      jsonb,
  duration_ms double precision,
  created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS tool_calls_req ON tool_calls (request_id);

CREATE TABLE IF NOT EXISTS retrievals (
  id            bigserial PRIMARY KEY,
  request_id    uuid,
  kind          text NOT NULL CHECK (kind IN ('kb', 'memory')),
  query         text,
  filters       jsonb,
  index_version text,
  status        text NOT NULL,
  results       jsonb,
  dropped       jsonb,
  duration_ms   double precision,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS retrievals_req ON retrievals (request_id);

-- Long-term memory: Postgres is the source of truth, Qdrant only an index.
CREATE TABLE IF NOT EXISTS memory_facts (
  fact_id    uuid PRIMARY KEY,
  namespace  text NOT NULL,
  user_id    text NOT NULL,
  memory_key text NOT NULL,
  value      text NOT NULL,
  version    int  NOT NULL DEFAULT 1,
  deleted    boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (namespace, user_id, memory_key)
);
CREATE TABLE IF NOT EXISTS memory_fact_versions (
  fact_id    uuid NOT NULL,
  version    int  NOT NULL,
  value      text NOT NULL,
  deleted    boolean NOT NULL,
  changed_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (fact_id, version)
);

CREATE TABLE IF NOT EXISTS proposals (
  proposal_id             uuid PRIMARY KEY,
  namespace               text NOT NULL,
  user_id                 text NOT NULL,
  tenant_id               text NOT NULL,
  conversation_id         uuid NOT NULL,
  request_id              uuid,
  payload                 jsonb NOT NULL,
  content_sha256          text NOT NULL,
  status                  text NOT NULL CHECK (status IN ('pending', 'superseded', 'expired', 'confirming', 'confirmed', 'failed')),
  status_reason           text,
  ticket_id               text,
  confirm_idempotency_key text,
  created_at              timestamptz NOT NULL DEFAULT now(),
  updated_at              timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS proposals_conv ON proposals (conversation_id, created_at);

-- Knowledge-base corpus and chunks (vectors live in Qdrant, keyed by point_id).
CREATE TABLE IF NOT EXISTS kb_documents (
  document_id    text NOT NULL,
  version        int  NOT NULL,
  title          text NOT NULL,
  text           text NOT NULL,
  scope          text NOT NULL,
  tenant_id      text,
  status         text NOT NULL,
  source_kind    text NOT NULL,
  content_sha256 text NOT NULL,
  active         boolean NOT NULL,
  index_version  text NOT NULL,
  indexed_at     timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (document_id, version)
);
CREATE TABLE IF NOT EXISTS kb_chunks (
  chunk_id      text PRIMARY KEY,
  point_id      uuid NOT NULL,
  document_id   text NOT NULL,
  version       int  NOT NULL,
  chunk_index   int  NOT NULL,
  text          text NOT NULL,
  start_char    int  NOT NULL,
  end_char      int  NOT NULL,
  active        boolean NOT NULL,
  collection    text NOT NULL,
  index_version text NOT NULL
);
CREATE TABLE IF NOT EXISTS index_state (
  name       text PRIMARY KEY,
  value      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Controlled fault injection, scoped to a test namespace.
CREATE TABLE IF NOT EXISTS faults (
  namespace  text NOT NULL,
  fault_type text NOT NULL,
  remaining  int  NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (namespace, fault_type)
);

CREATE TABLE IF NOT EXISTS releases (
  id             bigserial PRIMARY KEY,
  action         text NOT NULL,
  config_name    text NOT NULL,
  config_version text NOT NULL,
  app_version    text NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);
