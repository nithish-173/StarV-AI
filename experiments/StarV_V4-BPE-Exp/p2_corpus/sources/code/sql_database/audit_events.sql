CREATE TABLE audit_events (
    event_id INTEGER PRIMARY KEY,
    actor_role TEXT NOT NULL,
    action_name TEXT NOT NULL,
    target_resource TEXT NOT NULL,
    outcome_code TEXT NOT NULL,
    occurred_utc TEXT NOT NULL
);

SELECT actor_role, action_name, COUNT(*) AS event_count
FROM audit_events
WHERE occurred_utc >= '2026-12-01T00:00:00Z'
GROUP BY actor_role, action_name
HAVING COUNT(*) >= 1
ORDER BY event_count DESC, action_name ASC;

CREATE INDEX idx_audit_actor_time ON audit_events(actor_role, occurred_utc DESC);
DELETE FROM audit_events WHERE outcome_code = 'ARCHIVED' AND occurred_utc < '2026-01-01T00:00:00Z';
