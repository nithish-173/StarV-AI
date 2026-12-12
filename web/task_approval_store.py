import json
import uuid

from web.conversation_store import get_connection, utc_now


APPROVAL_STATUSES = {
    "pending",
    "approved",
    "rejected",
    "changes_requested",
    "executing",
    "completed",
    "failed",
}

ALLOWED_TRANSITIONS = {
    "pending": {"approved", "rejected", "changes_requested"},
    "approved": {"executing"},
    "executing": {"completed", "failed"},
}


def init_db():
    """Create persistent task-specific approval storage."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS task_approvals (
                approval_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                agent_id TEXT NOT NULL DEFAULT 'main_chat',
                conversation_id TEXT,
                task_description TEXT NOT NULL,
                execution_plan TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN (
                            'pending',
                            'approved',
                            'rejected',
                            'changes_requested',
                            'executing',
                            'completed',
                            'failed'
                        )
                    ),
                feedback TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                executed_at TEXT,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # Migrate existing databases without deleting approval records.
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(task_approvals)"
            ).fetchall()
        }

        if "agent_id" not in columns:
            connection.execute("""
                ALTER TABLE task_approvals
                ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'main_chat'
            """)

        if "conversation_id" not in columns:
            connection.execute("""
                ALTER TABLE task_approvals
                ADD COLUMN conversation_id TEXT
            """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_task_approvals_user_status
            ON task_approvals(user_id, status, created_at DESC)
        """)


def create_approval(
    user_id,
    task_description,
    execution_plan,
    agent_id="main_chat",
    conversation_id=None,
):
    """Create a new pending approval record."""

    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("A valid authenticated user ID is required.")

    if not isinstance(task_description, str) or not task_description.strip():
        raise ValueError("Task description cannot be empty.")

    if (
        not isinstance(execution_plan, list)
        or not execution_plan
        or not all(isinstance(step, dict) for step in execution_plan)
    ):
        raise ValueError("Execution plan must be a non-empty list of dictionaries.")

    allowed_agent_ids = {
        "main_chat",
        "coding_agent",
        "research_agent",
        "memory_agent",
        "browser_agent",
        "task_agent",
        "system_agent",
    }

    if not isinstance(agent_id, str) or agent_id not in allowed_agent_ids:
        raise ValueError("Invalid agent ID.")

    if conversation_id is not None:
        if (
            not isinstance(conversation_id, str)
            or not conversation_id.strip()
            or len(conversation_id) > 100
        ):
            raise ValueError("Invalid conversation ID.")

    approval_id = str(uuid.uuid4())
    now = utc_now()
    serialized_plan = json.dumps(
        execution_plan,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO task_approvals (
                approval_id,
                user_id,
                agent_id,
                conversation_id,
                task_description,
                execution_plan,
                status,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (
            approval_id,
            user_id,
            agent_id,
            conversation_id,
            task_description.strip(),
            serialized_plan,
            now,
            now,
        ))

    return approval_id


def get_approval(user_id, approval_id):
    """Retrieve an approval only when it belongs to the requesting user."""

    with get_connection() as connection:
        row = connection.execute("""
            SELECT *
            FROM task_approvals
            WHERE approval_id = ? AND user_id = ?
        """, (approval_id, user_id)).fetchone()

    if row is None:
        return None

    result = dict(row)

    try:
        result["execution_plan"] = json.loads(
            result["execution_plan"]
        )
    except (TypeError, json.JSONDecodeError):
        raise ValueError("Stored execution plan is invalid.")

    return result


def transition_approval(
    user_id,
    approval_id,
    expected_status,
    new_status,
    feedback=None,
):
    """
    Atomically transition an approval owned by the user.

    Returns False if the record is missing, ownership differs,
    or another request already changed its status.
    """

    if expected_status not in APPROVAL_STATUSES:
        raise ValueError("Invalid expected approval status.")

    if new_status not in ALLOWED_TRANSITIONS.get(expected_status, set()):
        raise ValueError("Invalid approval status transition.")

    if feedback is not None and not isinstance(feedback, str):
        raise ValueError("Feedback must be a string or None.")

    now = utc_now()

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE task_approvals
            SET
                status = ?,
                feedback = COALESCE(?, feedback),
                updated_at = ?,
                executed_at = CASE
                    WHEN ? = 'executing' AND executed_at IS NULL THEN ?
                    ELSE executed_at
                END
            WHERE approval_id = ?
              AND user_id = ?
              AND status = ?
        """, (
            new_status,
            feedback,
            now,
            new_status,
            now,
            approval_id,
            user_id,
            expected_status,
        ))

        return cursor.rowcount == 1


def release_execution_claim(user_id, approval_id):
    """
    Release an execution claim when execution did not begin.

    Only the owning user can release an approval currently in
    executing state. The approval returns to approved and its
    execution timestamp is cleared.
    """

    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("A valid authenticated user ID is required.")

    now = utc_now()

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE task_approvals
            SET
                status = 'approved',
                updated_at = ?,
                executed_at = NULL
            WHERE approval_id = ?
              AND user_id = ?
              AND status = 'executing'
        """, (now, approval_id, user_id))

        return cursor.rowcount == 1
