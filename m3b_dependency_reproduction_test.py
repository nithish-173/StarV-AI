import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.agent import PersonalAIAgent

PLAN = [
    {
        "step": "step_1",
        "action": "create_file",
        "path": "must_not_execute.txt",
        "content": "test",
        "depends_on": ["step_2"],
    },
    {
        "step": "step_2",
        "action": "create_file",
        "path": "dependency.txt",
        "content": "test",
    },
]

events = []
executor_calls = []

agent = PersonalAIAgent.__new__(PersonalAIAgent)
agent.check_permissions = lambda plan: {"allowed": True}

def journal_callback(step_id, action, status, details):
    events.append({
        "step_id": step_id,
        "action": action,
        "status": status,
        "details": details,
    })

resume_state = {
    "plan": PLAN,
    "results": [],
    "journal_step_states": {
        "step_1": "VERIFIED",
        "step_2": "PENDING",
    },
    "journal_events": [],
}

with tempfile.TemporaryDirectory(prefix="m3b_dependency_") as temp_dir:
    result = agent.execute(
        plan=PLAN,
        resume_state=resume_state,
        action_journal_callback=journal_callback,
    )

    print("========== M3-B DEPENDENCY REPRODUCTION ==========")
    print("[OBSERVED] Result:", result)
    print("[OBSERVED] Journal events:", events)
    print("[OBSERVED] Temporary directory:", temp_dir)

    first_step_events = [
        event for event in events
        if event["step_id"] == "step_1"
    ]

    if any(event["status"] == "SKIPPED" for event in first_step_events):
        print("[CONFIRMED] VERIFIED step received an illegal SKIPPED event.")
    else:
        print("[NOT REPRODUCED] No SKIPPED event for VERIFIED step.")

    if result and any(
        item.get("verification_status") == "NEEDS_RECONCILIATION"
        for item in result
    ):
        print("[PASS] Agent returned reconciliation marker.")
    else:
        print("[OBSERVED] Agent did not return reconciliation marker.")

    print("Real file operations: NOT REQUESTED")
    print("Production checkpoint directory: NOT USED")
    print("Training: NOT STARTED")
