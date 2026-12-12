import hmac
import json
import re
import uuid
from datetime import datetime, timedelta, timezone

from web.conversation_store import get_connection, utc_now


APPROVAL_STATUSES = {
    "pending",
    "approved",
    "rejected",
    "expired",
    "consumed",
}

DEFAULT_EXPIRY_SECONDS = 900
MAX_EXPIRY_SECONDS = 2592000


def _validate_user_id(user_id):
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("A valid authenticated user ID is required.")


def _validate_approval_id(approval_id):
    if (
        not isinstance(approval_id, str)
        or not approval_id.strip()
        or len(approval_id) > 100
    ):
        raise ValueError("Invalid approval ID.")


def _validate_fingerprint(fingerprint):
    if (
        not isinstance(fingerprint, str)
        or re.fullmatch(r"[a-fA-F0-9]{64}", fingerprint) is None
    ):
        raise ValueError("A valid SHA256 change-set fingerprint is required.")

    return fingerprint.lower()


def _record_event(
    connection,
    approval_id,
    user_id,
    event_type,
    fingerprint,
):
    connection.execute(
        """
        INSERT INTO self_development_approval_events (
            event_id,
            approval_id,
            user_id,
            event_type,
            fingerprint,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            approval_id,
            user_id,
            event_type,
            fingerprint,
            utc_now(),
        ),
    )


def init_db():
    """Initialize separate persistent self-development approval tables."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS self_development_approvals (
                approval_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                change_set_fingerprint TEXT NOT NULL
                    CHECK (
                        length(change_set_fingerprint) = 64
                    ),
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN (
                            'pending',
                            'approved',
                            'rejected',
                            'expired',
                            'consumed'
                        )
                    ),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                approved_at TEXT,
                rejected_at TEXT,
                consumed_at TEXT,
                summary_json TEXT,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(self_development_approvals)"
            ).fetchall()
        }
        if "summary_json" not in columns:
            connection.execute(
                "ALTER TABLE self_development_approvals ADD COLUMN summary_json TEXT"
            )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS self_development_approval_events (
                event_id TEXT PRIMARY KEY,
                approval_id TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (approval_id)
                    REFERENCES self_development_approvals(approval_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_self_dev_approvals_owner_status
            ON self_development_approvals(
                user_id, status, created_at DESC
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_self_dev_approval_events_approval
            ON self_development_approval_events(
                approval_id, created_at
            )
        """)


def _expire_if_needed(connection, approval_id, user_id):
    """Atomically expire pending or approved records past their deadline."""

    now = utc_now()

    cursor = connection.execute(
        """
        UPDATE self_development_approvals
        SET status = 'expired', updated_at = ?
        WHERE approval_id = ?
          AND user_id = ?
          AND status IN ('pending', 'approved')
          AND expires_at <= ?
        """,
        (now, approval_id, user_id, now),
    )

    if cursor.rowcount:
        row = connection.execute(
            """
            SELECT change_set_fingerprint
            FROM self_development_approvals
            WHERE approval_id = ? AND user_id = ?
            """,
            (approval_id, user_id),
        ).fetchone()

        if row:
            _record_event(
                connection,
                approval_id,
                user_id,
                "expired",
                row["change_set_fingerprint"],
            )

    return cursor.rowcount > 0


def create_approval(
    user_id,
    change_set_fingerprint,
    expires_in_seconds=DEFAULT_EXPIRY_SECONDS,
    summary=None,
):
    """Create a pending approval bound to one exact change-set fingerprint."""

    _validate_user_id(user_id)
    fingerprint = _validate_fingerprint(change_set_fingerprint)

    if (
        not isinstance(expires_in_seconds, int)
        or isinstance(expires_in_seconds, bool)
        or not 1 <= expires_in_seconds <= MAX_EXPIRY_SECONDS
    ):
        raise ValueError(
            "Expiry must be between 1 second and 30 days."
        )

    summary_text = None
    if summary is not None:
        if not isinstance(summary, dict):
            raise ValueError("Approval summary must be a dictionary.")
        summary_text = json.dumps(summary, ensure_ascii=False)

    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    expires_at = (
        now_dt + timedelta(seconds=expires_in_seconds)
    ).isoformat()

    approval_id = str(uuid.uuid4())

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO self_development_approvals (
                approval_id,
                user_id,
                change_set_fingerprint,
                status,
                created_at,
                updated_at,
                expires_at,
                summary_json
            )
            VALUES (?, ?, ?, 'pending', ?, ?, ?, ?)
            """,
            (
                approval_id,
                user_id,
                fingerprint,
                now,
                now,
                expires_at,
                summary_text,
            ),
        )

        _record_event(
            connection,
            approval_id,
            user_id,
            "created",
            fingerprint,
        )

    return approval_id


def get_approval(user_id, approval_id):
    """Retrieve an approval only for its authenticated owner."""

    _validate_user_id(user_id)
    _validate_approval_id(approval_id)

    with get_connection() as connection:
        _expire_if_needed(connection, approval_id, user_id)

        row = connection.execute(
            """
            SELECT *
            FROM self_development_approvals
            WHERE approval_id = ? AND user_id = ?
            """,
            (approval_id, user_id),
        ).fetchone()

    return dict(row) if row else None


def _transition_pending(
    user_id,
    approval_id,
    expected_fingerprint,
    new_status,
):
    _validate_user_id(user_id)
    _validate_approval_id(approval_id)

    fingerprint = _validate_fingerprint(expected_fingerprint)

    if new_status not in {"approved", "rejected"}:
        raise ValueError("Invalid pending approval transition.")

    now = utc_now()
    timestamp_column = (
        "approved_at" if new_status == "approved" else "rejected_at"
    )

    with get_connection() as connection:
        _expire_if_needed(connection, approval_id, user_id)

        cursor = connection.execute(
            f"""
            UPDATE self_development_approvals
            SET status = ?,
                updated_at = ?,
                {timestamp_column} = ?
            WHERE approval_id = ?
              AND user_id = ?
              AND status = 'pending'
              AND change_set_fingerprint = ?
              AND expires_at > ?
            """,
            (
                new_status,
                now,
                now,
                approval_id,
                user_id,
                fingerprint,
                now,
            ),
        )

        if cursor.rowcount != 1:
            return False

        _record_event(
            connection,
            approval_id,
            user_id,
            new_status,
            fingerprint,
        )

    return True


def approve_approval(user_id, approval_id, expected_fingerprint):
    """Approve only the exact pending change-set."""

    return _transition_pending(
        user_id,
        approval_id,
        expected_fingerprint,
        "approved",
    )


def reject_approval(user_id, approval_id, expected_fingerprint):
    """Reject only the exact pending change-set."""

    return _transition_pending(
        user_id,
        approval_id,
        expected_fingerprint,
        "rejected",
    )


def consume_approval(user_id, approval_id, expected_fingerprint):
    """
    Atomically consume an approved single-use record.

    The caller must supply the fingerprint of the currently verified
    change-set. This function does not execute or write any project files.
    """

    _validate_user_id(user_id)
    _validate_approval_id(approval_id)

    fingerprint = _validate_fingerprint(expected_fingerprint)
    now = utc_now()

    with get_connection() as connection:
        _expire_if_needed(connection, approval_id, user_id)

        cursor = connection.execute(
            """
            UPDATE self_development_approvals
            SET status = 'consumed',
                updated_at = ?,
                consumed_at = ?
            WHERE approval_id = ?
              AND user_id = ?
              AND status = 'approved'
              AND change_set_fingerprint = ?
              AND expires_at > ?
            """,
            (
                now,
                now,
                approval_id,
                user_id,
                fingerprint,
                now,
            ),
        )

        if cursor.rowcount != 1:
            return False

        _record_event(
            connection,
            approval_id,
            user_id,
            "consumed",
            fingerprint,
        )

    return True


def get_approval_events(user_id, approval_id):
    """Return audit events only to the approval owner."""

    _validate_user_id(user_id)
    _validate_approval_id(approval_id)

    with get_connection() as connection:
        owner = connection.execute(
            """
            SELECT approval_id
            FROM self_development_approvals
            WHERE approval_id = ? AND user_id = ?
            """,
            (approval_id, user_id),
        ).fetchone()

        if owner is None:
            return []

        return [
            dict(row)
            for row in connection.execute(
                """
                SELECT event_id, event_type, fingerprint, created_at
                FROM self_development_approval_events
                WHERE approval_id = ? AND user_id = ?
                ORDER BY created_at ASC, event_id ASC
                """,
                (approval_id, user_id),
            ).fetchall()
        ]


def list_approvals(user_id, status=None, limit=50):
    """List approval records owned by user_id after expiring stale items."""

    _validate_user_id(user_id)

    if status is not None and status not in APPROVAL_STATUSES:
        raise ValueError("Invalid approval status filter.")

    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
        raise ValueError("limit must be an integer between 1 and 200.")

    with get_connection() as connection:
        now = utc_now()
        overdue = connection.execute(
            """
            SELECT approval_id, change_set_fingerprint
            FROM self_development_approvals
            WHERE user_id = ?
              AND status IN ('pending', 'approved')
              AND expires_at <= ?
            """,
            (user_id, now),
        ).fetchall()

        for row in overdue:
            _expire_if_needed(connection, row["approval_id"], user_id)

        query = "SELECT * FROM self_development_approvals WHERE user_id = ?"
        params = [user_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        rows = connection.execute(query, params).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        raw_summary = item.pop("summary_json", None)
        if raw_summary:
            try:
                item["summary"] = json.loads(raw_summary)
            except json.JSONDecodeError:
                item["summary"] = None
        else:
            item["summary"] = None
        results.append(item)

    return results


def record_lifecycle_event(user_id, approval_id, event_type, expected_fingerprint):
    """Record an owner-scoped post-consumption lifecycle event such as rollback."""

    _validate_user_id(user_id)
    _validate_approval_id(approval_id)
    fingerprint = _validate_fingerprint(expected_fingerprint)

    if not isinstance(event_type, str) or not event_type.strip() or len(event_type) > 64:
        raise ValueError("Invalid event_type.")

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT change_set_fingerprint
            FROM self_development_approvals
            WHERE approval_id = ? AND user_id = ?
            """,
            (approval_id, user_id),
        ).fetchone()
        if row is None or not hmac.compare_digest(row["change_set_fingerprint"], fingerprint):
            raise PermissionError("Approval not found or fingerprint mismatch.")

        _record_event(connection, approval_id, user_id, event_type.strip(), fingerprint)
    return True