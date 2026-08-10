CREATE TABLE IF NOT EXISTS analysis_reports (
    id SERIAL PRIMARY KEY,
    email TEXT NOT NULL,
    symbol TEXT NOT NULL,
    report TEXT NOT NULL,
    generated_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analysis_reports_email_symbol 
ON analysis_reports (email, symbol);