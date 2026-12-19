-- Run once as the database owner before enabling hosted accounts.
CREATE TABLE IF NOT EXISTS public.gridshield_accounts (
    account_id TEXT PRIMARY KEY, email_key TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL, password_hash TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
