CREATE TABLE notifications (
    notif_id INTEGER PRIMARY KEY,
    recipient_id INTEGER NOT NULL,
    channel_code TEXT NOT NULL CHECK (channel_code IN ('EMAIL', 'PUSH', 'IN_APP')),
    priority_level INTEGER NOT NULL DEFAULT 1,
    delivered_flag INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL
);

CREATE INDEX idx_notif_recipient_delivered ON notifications(recipient_id, delivered_flag);

SELECT recipient_id,
       channel_code,
       COUNT(*) AS pending_count,
       MAX(priority_level) AS highest_priority
FROM notifications
WHERE delivered_flag = 0
GROUP BY recipient_id, channel_code
ORDER BY highest_priority DESC, pending_count DESC;

UPDATE notifications
SET delivered_flag = 1
WHERE delivered_flag = 0 AND priority_level >= 3;
