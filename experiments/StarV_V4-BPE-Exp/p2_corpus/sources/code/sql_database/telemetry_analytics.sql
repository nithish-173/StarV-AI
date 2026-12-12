CREATE TABLE sensors (
    sensor_id INTEGER PRIMARY KEY,
    facility_code TEXT NOT NULL,
    location_label TEXT NOT NULL,
    active_flag INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE telemetry_readings (
    reading_id INTEGER PRIMARY KEY,
    sensor_id INTEGER NOT NULL REFERENCES sensors(sensor_id),
    recorded_at TEXT NOT NULL,
    temperature_c REAL NOT NULL,
    humidity_pct REAL NOT NULL,
    watt_load REAL NOT NULL
);

CREATE TABLE maintenance_logs (
    log_id INTEGER PRIMARY KEY,
    sensor_id INTEGER NOT NULL REFERENCES sensors(sensor_id),
    checked_by TEXT NOT NULL,
    notes TEXT NOT NULL,
    checked_at TEXT NOT NULL
);

CREATE INDEX idx_telemetry_sensor_time ON telemetry_readings(sensor_id, recorded_at);

CREATE VIEW facility_hourly_summary AS
SELECT s.facility_code,
       SUBSTR(t.recorded_at, 1, 13) AS hour_bucket,
       COUNT(*) AS sample_count,
       ROUND(AVG(t.temperature_c), 2) AS avg_temp_c,
       ROUND(MAX(t.watt_load), 2) AS peak_watt_load
FROM telemetry_readings AS t
JOIN sensors AS s ON s.sensor_id = t.sensor_id
WHERE s.active_flag = 1
GROUP BY s.facility_code, SUBSTR(t.recorded_at, 1, 13);

WITH ranked_peaks AS (
    SELECT s.sensor_id,
           s.location_label,
           t.temperature_c,
           t.recorded_at,
           ROW_NUMBER() OVER (PARTITION BY s.sensor_id ORDER BY t.temperature_c DESC) AS rn
    FROM telemetry_readings AS t
    JOIN sensors AS s ON s.sensor_id = t.sensor_id
)
SELECT sensor_id, location_label, temperature_c, recorded_at
FROM ranked_peaks
WHERE rn = 1
ORDER BY temperature_c DESC;

SELECT m.log_id, s.facility_code, m.checked_by, m.checked_at
FROM maintenance_logs AS m
JOIN sensors AS s ON s.sensor_id = m.sensor_id
WHERE m.checked_at >= '2026-12-01T00:00:00Z'
ORDER BY m.checked_at DESC;
