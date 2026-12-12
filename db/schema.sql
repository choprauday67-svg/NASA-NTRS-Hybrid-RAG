-- NASA NTRS Hybrid RAG schema. Idempotent: safe to re-run.
-- Apply with: python -m scripts.init_db
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    ntrs_id            BIGINT PRIMARY KEY,
    report_number      TEXT NOT NULL,          -- e.g. NASA/TM-20240007860; falls back to NTRS-<id>
    other_report_numbers TEXT[] NOT NULL DEFAULT '{}',
    title              TEXT NOT NULL,
    pub_year           INT,
    center             TEXT,                   -- center code, e.g. GRC
    sti_type           TEXT,
    subject_categories TEXT[] NOT NULL DEFAULT '{}',
    abstract           TEXT,
    pdf_filename       TEXT,
    n_pages            INT,
    ingested_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. `strategy` lets the ablation compare chunkers on the same corpus
-- ('fixed' = token windows ignoring layout, 'layout' = heading/table-aware).
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        BIGSERIAL PRIMARY KEY,
    ntrs_id         BIGINT NOT NULL REFERENCES documents(ntrs_id) ON DELETE CASCADE,
    strategy        TEXT NOT NULL,
    chunk_index     INT NOT NULL,
    chunk_type      TEXT NOT NULL DEFAULT 'text',   -- 'text' | 'table'
    section_heading TEXT,
    section_path    TEXT,                           -- "3 Results > 3.2 Thrust"
    page_start      INT NOT NULL,
    page_end        INT NOT NULL,
    n_tokens        INT NOT NULL,
    content         TEXT NOT NULL,
    context_header  TEXT NOT NULL,                  -- "title > section_path > p. N" (contextual-header ablation)
    -- denormalised so the tsvector can weight them inside one generated column
    report_number   TEXT NOT NULL,
    title           TEXT NOT NULL,
    pub_year        INT,
    center          TEXT,
    embedding       vector(1024),                   -- embedding of content only
    embedding_ctx   vector(1024),                   -- embedding of context_header + content
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('simple',  coalesce(report_number, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(title, '')),         'B') ||
        setweight(to_tsvector('english', coalesce(content, '')),       'C')
    ) STORED,
    UNIQUE (ntrs_id, strategy, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_embedding_ctx_hnsw
    ON chunks USING hnsw (embedding_ctx vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin   ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_filter_idx ON chunks (strategy, pub_year, center);
CREATE INDEX IF NOT EXISTS documents_report_number_idx ON documents (lower(report_number));
