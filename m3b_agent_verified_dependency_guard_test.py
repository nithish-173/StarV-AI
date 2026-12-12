from agent.agent import PersonalAIAgent

plan = [
    {
        "step": "step_1",
        "action": "create_file",
        "path": "must_not_be_created.txt",
        "content": "This operation must not execute.",
        "depends_on": ["step_2"],
    },
    {
        "step": "step_2",
        "action": "create_file",
        "path": "dependency_file.txt",
        "content": "Dependency remains pending.",
    },
]

resume_state = {
    "plan": plan,
    "results": [],
    "journal_step_states": {
        "step_1": "VERIFIED",
        "step_2": "PENDING",
    },
}

state = {
    "permission_calls": 0,
    "journal_events": [],
    "checkpoint_calls": [],
}

agent = PersonalAIAgent.__new__(PersonalAIAgent)

def fake_permission_check(candidate_plan):
    state["permission_calls"] += 1
    return {"allowed": True, "reason": ""}

agent.check_permissions = fake_permission_check

def fake_journal_callback(step_id, action, status, details):
    state["journal_events"].append({
        "step_id": step_id,
        "action": action,
        "status": status,
        "details": details,
    })

def fake_checkpoint_callback(candidate_plan, results):
    state["checkpoint_calls"].append({
        "plan": candidate_plan,
        "results": results,
    })

results = agent.execute(
    plan,
    resume_state=resume_state,
    action_journal_callback=fake_journal_callback,
    checkpoint_callback=fake_checkpoint_callback,
)

assert isinstance(results, list) and len(results) == 1, results

result = results[0]

assert result["step_id"] == "step_1", result
assert result["verification_status"] == "NEEDS_RECONCILIATION", result
assert result["verified"] is False, result

assert state["permission_calls"] == 1, state
assert state["journal_events"] == [], state
assert state["checkpoint_calls"] == [], state

print("[PASS] VERIFIED step with unmet dependency detected")
print("[PASS] Agent returned NEEDS_RECONCILIATION")
print("[PASS] No illegal SKIPPED Journal event emitted")
print("[PASS] No checkpoint callback invoked")
print("[PASS] No side-effect execution reached")
print("[PASS] Isolated Agent instance used")
print("\nM3-B AGENT DEPENDENCY GUARD: PASS")
print("Real file operations: NOT INVOKED")
print("Production checkpoint directory: NOT USED")
print("Training: NOT STARTED")
