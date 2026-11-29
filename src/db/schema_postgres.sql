-- ============================================================================
-- SciAmHRAG - PostgreSQL schema
-- ============================================================================
-- Version: 1.0
-- Created: 2026-02-20
-- Purpose: Structured metadata storage for scientific articles
--
-- Stack: PostgreSQL 15+
-- Encoding: UTF-8
-- ============================================================================

-- ============================================================================
-- USAGE
-- ============================================================================
-- The database itself is created by the container (POSTGRES_DB in
-- docker-compose.yml). This file only creates objects inside it.
--
-- Mounted in /docker-entrypoint-initdb.d/ it runs automatically on the first
-- start with an empty data directory. To run it by hand:
--   psql -U postgres -d sciam_db -f src/db/schema_postgres.sql
--
-- Note: the original schema created the database with es_ES.UTF-8 collation.
-- The container default is used here, so plain text ORDER BY may sort
-- differently. Full-text search configs are explicit and are not affected.

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS pg_trgm;  -- Trigram similarity for fuzzy search
CREATE EXTENSION IF NOT EXISTS unaccent; -- Remove accents for search

-- ============================================================================
-- TABLES
-- ============================================================================

-- ----------------------------------------------------------------------------
-- Articles: Core article metadata
-- ----------------------------------------------------------------------------
CREATE TABLE articles (
    id SERIAL PRIMARY KEY,
    article_id VARCHAR(100) UNIQUE NOT NULL,  -- e.g., 'sciam_2010_03_quantum_computing'
    title TEXT NOT NULL,
    journal VARCHAR(50) NOT NULL,  -- 'Scientific American' or 'Investigación y Ciencia'
    language VARCHAR(2) NOT NULL CHECK (language IN ('en', 'es')),
    issue_date DATE NOT NULL,
    volume INT,
    issue_number INT,
    page_start INT,
    page_end INT,
    abstract TEXT,  -- Summary (NULL for magazines, original for papers, LLM-generated)
    abstract_source VARCHAR(20) CHECK (abstract_source IN ('original', 'generated')),
        -- 'original': from paper (e.g., arXiv)
        -- 'generated': LLM-generated summary for magazine articles
        -- NULL: no abstract available
    pdf_path TEXT NOT NULL,  -- Relative path from project root
    word_count INT,
    processing_status VARCHAR(20) DEFAULT 'pending' CHECK (processing_status IN ('pending', 'processing', 'completed', 'failed')),
    processing_error TEXT,  -- Error message if processing failed
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Add comment explaining article_id format
COMMENT ON COLUMN articles.article_id IS 'Format: {journal_abbrev}_{year}_{month}_{slug}. E.g., sciam_2010_03_quantum_computing';
COMMENT ON COLUMN articles.abstract_source IS 'Indicates abstract origin: original (from paper), generated (LLM summary), or NULL (no abstract)';

-- ----------------------------------------------------------------------------
-- Authors: Article authors
-- ----------------------------------------------------------------------------
CREATE TABLE authors (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) UNIQUE NOT NULL,
    affiliation TEXT,  -- Institution/organization
    orcid VARCHAR(19),  -- ORCID identifier (format: 0000-0001-2345-6789)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON COLUMN authors.orcid IS 'ORCID persistent identifier for researchers (https://orcid.org)';

-- ----------------------------------------------------------------------------
-- Article-Authors: Many-to-many relationship
-- ----------------------------------------------------------------------------
CREATE TABLE article_authors (
    article_id INT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    author_id INT NOT NULL REFERENCES authors(id) ON DELETE CASCADE,
    author_order INT NOT NULL,  -- Position in byline (1 = first author)
    PRIMARY KEY (article_id, author_id),
    CONSTRAINT positive_order CHECK (author_order > 0)
);

COMMENT ON TABLE article_authors IS 'Junction table for article-author many-to-many relationship with ordering';

-- ----------------------------------------------------------------------------
-- Sections: Article sections (Introduction, Methods, etc.)
-- ----------------------------------------------------------------------------
CREATE TABLE sections (
    id SERIAL PRIMARY KEY,
    article_id INT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    section_order INT NOT NULL,  -- Order within article
    title TEXT,  -- Section heading (can be NULL for unstructured content)
    content TEXT NOT NULL,
    token_count INT,  -- Approximate token count (for LLM context management)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT positive_section_order CHECK (section_order > 0)
);

COMMENT ON TABLE sections IS 'Article sections extracted from PDF structure';
COMMENT ON COLUMN sections.token_count IS 'Approximate tokens (using tiktoken cl100k_base encoding)';

-- ----------------------------------------------------------------------------
-- Chunks: Text chunks for embedding generation
-- ----------------------------------------------------------------------------
CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    article_id INT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    section_id INT REFERENCES sections(id) ON DELETE CASCADE,  -- NULL if chunk spans sections
    chunk_order INT NOT NULL,  -- Order within article
    content TEXT NOT NULL,
    token_count INT NOT NULL,
    embedding_id VARCHAR(100),  -- UUID reference to Qdrant vector DB
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT positive_chunk_order CHECK (chunk_order > 0),
    CONSTRAINT valid_token_count CHECK (token_count > 0 AND token_count <= 2000)
);

COMMENT ON TABLE chunks IS 'Text chunks for semantic search (embedded in Qdrant)';
COMMENT ON COLUMN chunks.embedding_id IS 'UUID pointing to corresponding vector in Qdrant collection';
COMMENT ON COLUMN chunks.token_count IS 'Actual token count of chunk content';

-- ============================================================================
-- INDEXES
-- ============================================================================

-- Articles
CREATE INDEX idx_articles_date ON articles(issue_date DESC);
CREATE INDEX idx_articles_journal ON articles(journal);
CREATE INDEX idx_articles_language ON articles(language);
CREATE INDEX idx_articles_status ON articles(processing_status);
CREATE INDEX idx_articles_year ON articles(EXTRACT(YEAR FROM issue_date));

-- Full-text search indexes (GIN)
CREATE INDEX idx_articles_title_fts_en ON articles USING gin(to_tsvector('english', title));
CREATE INDEX idx_articles_title_fts_es ON articles USING gin(to_tsvector('spanish', title)); 
CREATE INDEX idx_articles_abstract_fts_en ON articles USING gin(to_tsvector('english', coalesce(abstract, '')));
CREATE INDEX idx_articles_abstract_fts_es ON articles USING gin(to_tsvector('spanish', coalesce(abstract, '')));

-- Trigram indexes for fuzzy search
CREATE INDEX idx_articles_title_trgm ON articles USING gin(title gin_trgm_ops);

-- Authors
CREATE INDEX idx_authors_name ON authors(name);
CREATE INDEX idx_authors_name_trgm ON authors USING gin(name gin_trgm_ops);

-- Article-Authors
CREATE INDEX idx_article_authors_article ON article_authors(article_id);
CREATE INDEX idx_article_authors_author ON article_authors(author_id);
CREATE INDEX idx_article_authors_order ON article_authors(article_id, author_order);

-- Sections
CREATE INDEX idx_sections_article ON sections(article_id);
CREATE INDEX idx_sections_order ON sections(article_id, section_order);

-- Chunks
CREATE INDEX idx_chunks_article ON chunks(article_id);
CREATE INDEX idx_chunks_section ON chunks(section_id) WHERE section_id IS NOT NULL;
CREATE INDEX idx_chunks_embedding ON chunks(embedding_id) WHERE embedding_id IS NOT NULL;
CREATE INDEX idx_chunks_order ON chunks(article_id, chunk_order);

-- ============================================================================
-- TRIGGERS
-- ============================================================================

-- Auto-update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_articles_updated_at
    BEFORE UPDATE ON articles
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- VIEWS
-- ============================================================================

-- Convenient view: articles with author names
CREATE VIEW articles_with_authors AS
SELECT 
    a.id,
    a.article_id,
    a.title,
    a.journal,
    a.language,
    a.issue_date,
    a.volume,
    a.issue_number,
    STRING_AGG(au.name, ', ' ORDER BY aa.author_order) AS authors,
    a.abstract,
    a.word_count,
    a.processing_status
FROM articles a
LEFT JOIN article_authors aa ON a.id = aa.article_id
LEFT JOIN authors au ON aa.author_id = au.id
GROUP BY a.id;

COMMENT ON VIEW articles_with_authors IS 'Convenience view: articles with concatenated author names';

-- Statistics view
CREATE VIEW corpus_statistics AS
SELECT 
    COUNT(DISTINCT a.id) AS total_articles,
    COUNT(DISTINCT au.id) AS total_authors,
    COUNT(DISTINCT a.journal) AS total_journals,
    COUNT(*) FILTER (WHERE a.language = 'en') AS articles_en,
    COUNT(*) FILTER (WHERE a.language = 'es') AS articles_es,
    MIN(a.issue_date) AS earliest_article,
    MAX(a.issue_date) AS latest_article,
    SUM(a.word_count) AS total_words,
    COUNT(*) FILTER (WHERE a.processing_status = 'completed') AS processed_articles,
    COUNT(*) FILTER (WHERE a.processing_status = 'failed') AS failed_articles
FROM articles a
LEFT JOIN article_authors aa ON a.id = aa.article_id
LEFT JOIN authors au ON aa.author_id = au.id;

COMMENT ON VIEW corpus_statistics IS 'High-level statistics about the corpus';

-- ============================================================================
-- HELPER FUNCTIONS
-- ============================================================================

-- ============================================================================
-- Bilingual Search Function for Scientific American Knowledge Graph
-- ============================================================================
-- Replaces the original search_articles function with bilingual support
-- ============================================================================

-- Drop existing function
DROP FUNCTION IF EXISTS search_articles(TEXT, INT);

-- Bilingual search function
CREATE OR REPLACE FUNCTION search_articles(
    search_query TEXT, 
    result_limit INT DEFAULT 10,
    search_language VARCHAR(2) DEFAULT NULL  -- 'en', 'es', or NULL for auto-detect
)
RETURNS TABLE (
    article_id VARCHAR,
    title TEXT,
    language VARCHAR,
    relevance REAL
) AS $$
DECLARE
    detected_lang VARCHAR(10);
BEGIN
    -- Auto-detect language if not specified
    -- Simple heuristic: if query contains Spanish-specific characters, assume Spanish
    IF search_language IS NULL THEN
        IF search_query ~* '[áéíóúñ¿¡]' THEN
            detected_lang := 'es';
        ELSE
            -- Default to bilingual search
            detected_lang := 'both';
        END IF;
    ELSE
        detected_lang := search_language;
    END IF;

    -- Execute search based on language
    IF detected_lang = 'en' THEN
        -- English only
        RETURN QUERY
        SELECT 
            a.article_id,
            a.title,
            a.language,
            GREATEST(
                ts_rank(to_tsvector('english', a.title), plainto_tsquery('english', search_query)),
                ts_rank(to_tsvector('english', coalesce(a.abstract, '')), plainto_tsquery('english', search_query)) * 0.5,
                similarity(a.title, search_query)
            ) AS relevance
        FROM articles a
        WHERE 
            to_tsvector('english', a.title) @@ plainto_tsquery('english', search_query)
            OR to_tsvector('english', coalesce(a.abstract, '')) @@ plainto_tsquery('english', search_query)
            OR a.title % search_query  -- Trigram similarity
        ORDER BY relevance DESC
        LIMIT result_limit;
        
    ELSIF detected_lang = 'es' THEN
        -- Spanish only
        RETURN QUERY
        SELECT 
            a.article_id,
            a.title,
            a.language,
            GREATEST(
                ts_rank(to_tsvector('spanish', a.title), plainto_tsquery('spanish', search_query)),
                ts_rank(to_tsvector('spanish', coalesce(a.abstract, '')), plainto_tsquery('spanish', search_query)) * 0.5,
                similarity(a.title, search_query)
            ) AS relevance
        FROM articles a
        WHERE 
            to_tsvector('spanish', a.title) @@ plainto_tsquery('spanish', search_query)
            OR to_tsvector('spanish', coalesce(a.abstract, '')) @@ plainto_tsquery('spanish', search_query)
            OR a.title % search_query  -- Trigram similarity
        ORDER BY relevance DESC
        LIMIT result_limit;
        
    ELSE
        -- Bilingual search (search in both languages and merge results)
        RETURN QUERY
        WITH english_results AS (
            SELECT 
                a.article_id,
                a.title,
                a.language,
                GREATEST(
                    ts_rank(to_tsvector('english', a.title), plainto_tsquery('english', search_query)),
                    ts_rank(to_tsvector('english', coalesce(a.abstract, '')), plainto_tsquery('english', search_query)) * 0.5,
                    similarity(a.title, search_query)
                ) AS relevance
            FROM articles a
            WHERE 
                a.language = 'en'
                AND (
                    to_tsvector('english', a.title) @@ plainto_tsquery('english', search_query)
                    OR to_tsvector('english', coalesce(a.abstract, '')) @@ plainto_tsquery('english', search_query)
                    OR a.title % search_query
                )
        ),
        spanish_results AS (
            SELECT 
                a.article_id,
                a.title,
                a.language,
                GREATEST(
                    ts_rank(to_tsvector('spanish', a.title), plainto_tsquery('spanish', search_query)),
                    ts_rank(to_tsvector('spanish', coalesce(a.abstract, '')), plainto_tsquery('spanish', search_query)) * 0.5,
                    similarity(a.title, search_query)
                ) AS relevance
            FROM articles a
            WHERE 
                a.language = 'es'
                AND (
                    to_tsvector('spanish', a.title) @@ plainto_tsquery('spanish', search_query)
                    OR to_tsvector('spanish', coalesce(a.abstract, '')) @@ plainto_tsquery('spanish', search_query)
                    OR a.title % search_query
                )
        ),
        combined AS (
            SELECT * FROM english_results
            UNION ALL
            SELECT * FROM spanish_results
        )
        SELECT 
            combined.article_id,
            combined.title,
            combined.language,
            combined.relevance
        FROM combined
        ORDER BY relevance DESC
        LIMIT result_limit;
    END IF;
END;
$$ LANGUAGE plpgsql;

COMMENT ON FUNCTION search_articles IS 'Bilingual full-text + fuzzy search. Auto-detects language or searches both if not specified.';

-- ============================================================================
-- USAGE EXAMPLES
-- ============================================================================

-- Auto-detect language (searches both if ambiguous)
-- SELECT * FROM search_articles('quantum computing');

-- Force English search
-- SELECT * FROM search_articles('quantum computing', 10, 'en');

-- Force Spanish search
-- SELECT * FROM search_articles('computación cuántica', 10, 'es');

-- Search with Spanish characters (auto-detects Spanish)
-- SELECT * FROM search_articles('física cuántica');

-- Bilingual explicit search
-- SELECT * FROM search_articles('quantum', 10, NULL);

-- ============================================================================
-- PERFORMANCE NOTES
-- ============================================================================
-- - Uses GIN indexes for fast full-text search
-- - Title ranks higher than abstract (1.0 vs 0.5 weight)
-- - Trigram similarity catches typos and fuzzy matches
-- - Bilingual mode is slower (searches both indexes) but more comprehensive
-- ============================================================================

-- ============================================================================
-- INITIAL DATA (Optional - remove if not needed)
-- ============================================================================

-- Insert sample journal names for reference
-- COMMENT: Uncomment if you want to pre-populate reference data
/*
INSERT INTO articles (article_id, title, journal, language, issue_date, pdf_path, processing_status)
VALUES 
    ('sample_article', 'Sample Article for Testing', 'Scientific American', 'en', '2010-01-01', '/test/sample.pdf', 'pending')
ON CONFLICT (article_id) DO NOTHING;
*/

-- ============================================================================
-- GRANTS (Adjust according to your user setup)
-- ============================================================================

-- Grant all privileges to postgres user (default)
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO postgres;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO postgres;
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO postgres;

-- If using a dedicated app user (create separately):
-- CREATE USER sciam_app WITH PASSWORD 'your_secure_password';
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO sciam_app;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO sciam_app;

-- ============================================================================
-- VERIFICATION QUERIES
-- ============================================================================

-- Run these to verify schema creation:

-- List all tables
-- SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;

-- Check indexes
-- SELECT tablename, indexname FROM pg_indexes WHERE schemaname = 'public' ORDER BY tablename;

-- Verify views
-- SELECT viewname FROM pg_views WHERE schemaname = 'public';

-- Test statistics view
-- SELECT * FROM corpus_statistics;

-- ============================================================================
-- MAINTENANCE
-- ============================================================================

-- Regular maintenance (run periodically):
-- VACUUM ANALYZE articles;
-- VACUUM ANALYZE chunks;
-- REINDEX TABLE articles;

-- ============================================================================
-- END OF SCHEMA
-- ============================================================================
