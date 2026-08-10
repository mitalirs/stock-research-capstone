CREATE TABLE IF NOT EXISTS research_notes (
    id SERIAL PRIMARY KEY,
    email TEXT NOT NULL,
    symbol TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_research_notes_email_symbol 
ON research_notes (email, symbol);