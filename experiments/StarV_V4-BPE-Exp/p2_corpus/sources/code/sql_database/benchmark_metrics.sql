CREATE TABLE experiment_runs (
    run_id INTEGER PRIMARY KEY,
    experiment_tag TEXT NOT NULL,
    tokenizer_name TEXT NOT NULL,
    vocab_size INTEGER NOT NULL,
    started_utc TEXT NOT NULL,
    status_label TEXT NOT NULL CHECK (status_label IN ('PLANNED', 'RUNNING', 'PASSED', 'FAILED'))
);

CREATE TABLE evaluation_metrics (
    metric_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
    split_name TEXT NOT NULL CHECK (split_name IN ('train', 'val', 'test')),
    subset_name TEXT NOT NULL,
    metric_key TEXT NOT NULL,
    metric_value REAL NOT NULL,
    recorded_utc TEXT NOT NULL
);

SELECT r.experiment_tag,
       r.tokenizer_name,
       r.vocab_size,
       m.subset_name,
       m.metric_key,
       ROUND(m.metric_value, 4) AS score
FROM experiment_runs AS r
JOIN evaluation_metrics AS m ON m.run_id = r.run_id
WHERE m.split_name = 'test' AND r.status_label = 'PASSED'
ORDER BY r.vocab_size ASC, m.metric_key ASC;

SELECT tokenizer_name,
       COUNT(*) AS run_count,
       MIN(CASE WHEN metric_key = 'tamil_fertility' THEN metric_value END) AS best_tamil_fertility,
       MAX(CASE WHEN metric_key = 'overall_bytes_per_token' THEN metric_value END) AS best_overall_bpt
FROM experiment_runs AS r
JOIN evaluation_metrics AS m ON m.run_id = r.run_id
GROUP BY tokenizer_name
HAVING COUNT(*) >= 1;
