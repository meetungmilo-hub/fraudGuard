CREATE TABLE IF NOT EXISTS predictions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    step bigint NOT NULL CHECK (step > 0),
    transaction_type text NOT NULL CHECK (transaction_type IN ('TRANSFER', 'CASH_OUT')),
    amount numeric NOT NULL CHECK (amount >= 0 AND amount < 'Infinity'::numeric),
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    threshold double precision NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    alert boolean GENERATED ALWAYS AS (score >= threshold) STORED,
    model text NOT NULL,
    version text NOT NULL
);

CREATE INDEX IF NOT EXISTS predictions_alert_id_idx ON predictions (alert, id DESC);
