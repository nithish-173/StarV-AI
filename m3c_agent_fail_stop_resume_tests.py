import hashlib
from pathlib import Path

ROOT = Path.cwd()

EXPECTED_AGENT_HASH = (
    "EE2B679AC9940FC72FB1DB9B0918E901712D0604DD9357AC24C668EEE2BDD3F4"
)

agent_path = ROOT / "agent" / "agent.py"
actual_hash = hashlib.sha256(agent_path.read_bytes()).hexdigest().upper()

if actual_hash != EXPECTED_AGENT_HASH:
    raise RuntimeError(
        f"Agent source hash mismatch. Expected {EXPECTED_AGENT_HASH}, "
        f"got {actual_hash}. Tests aborted."
    )

from agent.agent import PersonalAIAgent


class FakeFiles:
    def __init__(self, state):
        self.state = state

    def create_file(self, path):
        self.state["executed_paths"].append(path)
        return {
            "status": "success",
            "action": "create_file",
            "path": path,
        }


class FakeVerifier:
    def __init__(self, state):
        self.state = state

    def verify(self, action, result, expected_content=None):
        self.state["verification_calls"] += 1

        mode = self.state["verification_mode"]

        if mode == "verified":
            return {
                "verified": True,
                "reason": "Fake independent verification passed.",
                "outcome": "verified",
            }

        if mode == "failed":
            return {
                "verified": False,
                "reason": "Fake verification failure.",
                "outcome": "failed",
            }

        if mode == "unconfirmed":
            return {
                "verified": False,
                "reason": "Fake verification inconclusive.",
                "outcome": "unconfirmed",
            }

        raise AssertionError(f"Unknown verifier mode: {mode}")


def make_agent(mode="verified"):
    state = {
        "executed_paths": [],
        "verification_calls": 0,
        "verification_mode": mode,
        "journal_events": [],
    }

    agent = PersonalAIAgent.__new__(PersonalAIAgent)

    agent.check_permissions = lambda candidate_plan: {
        "allowed": True,
        "reason": "",
    }

    agent.files = FakeFiles(state)
    agent.verifier = FakeVerifier(state)

    return agent, state


def make_plan():
    return [
        {
            "step": "step_1",
            "action": "create_file",
            "path": "fake_first.txt",
        },
        {
            "step": "step_2",
            "action": "create_file",
            "path": "fake_second.txt",
        },
    ]


def make_resume_state(plan, statuses):
    return {
        "plan": plan,
        "results": [],
        "journal_step_states": statuses,
    }


def make_journal_callback(state):
    def callback(step_id, action, status, details):
        state["journal_events"].append({
            "step_id": step_id,
            "action": action,
            "status": status,
            "details": details,
        })

    return callback


# ---------------------------------------------------------
# TEST 1: FAILED must stop all subsequent actions.
# ---------------------------------------------------------

def test_failed_global_stop():
    agent, state = make_agent("failed")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "PENDING", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["verification_status"] == "FAILED", results
    assert state["executed_paths"] == ["fake_first.txt"], state
    assert "fake_second.txt" not in state["executed_paths"]
    assert state["journal_events"][-1]["status"] == "FAILED"

    print("PASS: FAILED global fail-stop")


# ---------------------------------------------------------
# TEST 2: UNCONFIRMED must stop all subsequent actions.
# ---------------------------------------------------------

def test_unconfirmed_global_stop():
    agent, state = make_agent("unconfirmed")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "PENDING", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["verification_status"] == "UNCONFIRMED"
    assert state["executed_paths"] == ["fake_first.txt"], state
    assert "fake_second.txt" not in state["executed_paths"]
    assert state["journal_events"][-1]["status"] == "UNCONFIRMED"

    print("PASS: UNCONFIRMED global fail-stop")


# ---------------------------------------------------------
# TEST 3: IN_PROGRESS journal persistence failure must
#         prevent the executor from running.
# ---------------------------------------------------------

def test_journal_failure_blocks_executor():
    agent, state = make_agent("verified")
    plan = make_plan()

    def failing_journal_callback(step_id, action, status, details):
        raise OSError("Simulated isolated journal persistence failure.")

    try:
        agent.execute(
            plan,
            resume_state=make_resume_state(
                plan,
                {"step_1": "PENDING", "step_2": "PENDING"},
            ),
            action_journal_callback=failing_journal_callback,
        )
    except RuntimeError as exc:
        assert "journal persistence failed" in str(exc).lower()
    else:
        raise AssertionError("Expected journal persistence failure.")

    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0

    print("PASS: Journal persistence failure blocks executor")


# ---------------------------------------------------------
# TEST 4: Missing authoritative resume state must fail closed.
# ---------------------------------------------------------

def test_missing_resume_state_blocks_execution():
    agent, state = make_agent("verified")
    plan = make_plan()

    try:
        agent.execute(
            plan,
            action_journal_callback=make_journal_callback(state),
        )
    except ValueError as exc:
        assert "resume state is missing" in str(exc).lower()
    else:
        raise AssertionError("Expected missing resume-state rejection.")

    assert state["executed_paths"] == [], state

    print("PASS: Missing resume state fails closed")


# ---------------------------------------------------------
# TEST 5: Duplicate step IDs must fail closed.
# ---------------------------------------------------------

def test_duplicate_step_ids_block_execution():
    agent, state = make_agent("verified")

    plan = [
        {
            "step": "duplicate",
            "action": "create_file",
            "path": "fake_first.txt",
        },
        {
            "step": "duplicate",
            "action": "create_file",
            "path": "fake_second.txt",
        },
    ]

    resume_state = make_resume_state(
        plan,
        {"duplicate": "PENDING"},
    )

    try:
        agent.execute(
            plan,
            resume_state=resume_state,
            action_journal_callback=make_journal_callback(state),
        )
    except ValueError as exc:
        assert "duplicate step ids" in str(exc).lower()
    else:
        raise AssertionError("Expected duplicate step-ID rejection.")

    assert state["executed_paths"] == [], state

    print("PASS: Duplicate step IDs fail closed")


# ---------------------------------------------------------
# TEST 6: IN_PROGRESS resume must reconcile, never replay.
# ---------------------------------------------------------

def test_in_progress_resume_no_replay():
    agent, state = make_agent("verified")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "IN_PROGRESS", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert (
        results[0]["verification_status"] == "NEEDS_RECONCILIATION"
    ), results

    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert len(state["journal_events"]) == 1
    assert state["journal_events"][0]["status"] == (
        "NEEDS_RECONCILIATION"
    )

    print("PASS: IN_PROGRESS resume requires reconciliation; no replay")


# ---------------------------------------------------------
# TEST 7: VERIFIED resumable action requires independent
#         verification before reuse.
# ---------------------------------------------------------

def test_verified_resume_requires_independent_verification():
    agent, state = make_agent("verified")

    plan = [{
        "step": "step_1",
        "action": "create_file",
        "path": "previously_created_fake.txt",
    }]

    previous_result = {
        "status": "success",
        "action": "create_file",
        "path": "previously_created_fake.txt",
        "verified": True,
        "step_id": "step_1",
    }

    resume_state = {
        "plan": [dict(plan[0])],
        "results": [dict(previous_result)],
        "journal_step_states": {"step_1": "VERIFIED"},
    }

    results = agent.execute(
        plan,
        resume_state=resume_state,
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0].get("resumed") is True, results
    assert results[0].get("verified") is True, results
    assert state["verification_calls"] == 1
    assert state["executed_paths"] == [], state
    assert state["journal_events"] == [], state

    print("PASS: VERIFIED resume requires independent verification")


# ---------------------------------------------------------
# TEST 8: ACTION_COMPLETED resume must reconcile, never replay.
# ---------------------------------------------------------

def test_action_completed_resume_no_replay():
    agent, state = make_agent("verified")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "ACTION_COMPLETED", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["verification_status"] == "NEEDS_RECONCILIATION", results
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert state["journal_events"][-1]["status"] == "NEEDS_RECONCILIATION"

    print("PASS: ACTION_COMPLETED resume requires reconciliation; no replay")


# ---------------------------------------------------------
# TEST 9: VERIFIED resume with failed independent verification
#         must require reconciliation.
# ---------------------------------------------------------

def test_verified_resume_verification_failure_blocks_replay():
    agent, state = make_agent("failed")
    plan = [{
        "step": "step_1",
        "action": "create_file",
        "path": "previously_created_fake.txt",
    }]
    previous_result = {
        "status": "success",
        "action": "create_file",
        "path": "previously_created_fake.txt",
        "verified": True,
        "step_id": "step_1",
    }
    resume_state = {
        "plan": [dict(plan[0])],
        "results": [dict(previous_result)],
        "journal_step_states": {"step_1": "VERIFIED"},
    }

    results = agent.execute(
        plan,
        resume_state=resume_state,
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["verification_status"] == "NEEDS_RECONCILIATION", results
    assert state["verification_calls"] == 1
    assert state["executed_paths"] == [], state
    assert state["journal_events"] == [], state

    print("PASS: Failed independent verification blocks replay")


# ---------------------------------------------------------
# TEST 10: VERIFIED resume with verifier exception
#          must require reconciliation.
# ---------------------------------------------------------

def test_verified_resume_verifier_exception_blocks_replay():
    agent, state = make_agent("verified")

    def raising_verify(action, result, expected_content=None):
        state["verification_calls"] += 1
        raise RuntimeError("Simulated independent verifier failure.")

    agent.verifier.verify = raising_verify

    plan = [{
        "step": "step_1",
        "action": "create_file",
        "path": "previously_created_fake.txt",
    }]
    previous_result = {
        "status": "success",
        "action": "create_file",
        "path": "previously_created_fake.txt",
        "verified": True,
        "step_id": "step_1",
    }
    resume_state = {
        "plan": [dict(plan[0])],
        "results": [dict(previous_result)],
        "journal_step_states": {"step_1": "VERIFIED"},
    }

    results = agent.execute(
        plan,
        resume_state=resume_state,
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["verification_status"] == "NEEDS_RECONCILIATION", results
    assert state["verification_calls"] == 1
    assert state["executed_paths"] == [], state
    assert state["journal_events"] == [], state

    print("PASS: Verifier exception blocks replay")


# ---------------------------------------------------------
# TEST 11: Unverified dependency must skip the step.
# ---------------------------------------------------------

def test_unverified_dependency_skips_execution():
    agent, state = make_agent("verified")
    plan = [{
        "step": "step_1",
        "action": "create_file",
        "path": "must_not_execute.txt",
        "depends_on": ["missing_dependency"],
    }]

    results = agent.execute(
        plan,
        resume_state=make_resume_state(plan, {"step_1": "PENDING"}),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["status"] == "skipped", results
    assert results[0]["verification_status"] == "SKIPPED", results
    assert results[0]["skipped_due_to"] == ["missing_dependency"], results
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert state["journal_events"][-1]["status"] == "SKIPPED"

    print("PASS: Unverified dependency skips execution")


# ---------------------------------------------------------
# TEST 12: Previously VERIFIED step with unmet dependency
#          must require reconciliation and preserve history.
# ---------------------------------------------------------

def test_verified_step_with_unmet_dependency_requires_reconciliation():
    agent, state = make_agent("verified")
    plan = [{
        "step": "step_1",
        "action": "create_file",
        "path": "must_not_replay.txt",
        "depends_on": ["missing_dependency"],
    }]

    results = agent.execute(
        plan,
        resume_state=make_resume_state(plan, {"step_1": "VERIFIED"}),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["status"] == "blocked", results
    assert (
        results[0]["verification_status"] == "NEEDS_RECONCILIATION"
    ), results
    assert "Terminal Journal history was preserved" in results[0]["reason"]
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert state["journal_events"] == [], state

    print("PASS: VERIFIED history preserved on unmet dependency")


# ---------------------------------------------------------
# TEST 13: Permission revoked during execution must block
#          the step before the executor is called.
# ---------------------------------------------------------

def test_permission_revoked_before_side_effect_blocks_execution():
    agent, state = make_agent("verified")
    plan = make_plan()
    permission_calls = []

    def changing_permission(candidate_plan):
        permission_calls.append(candidate_plan)
        if len(permission_calls) == 1:
            return {"allowed": True, "reason": ""}
        return {
            "allowed": False,
            "reason": "Permission revoked before side effect.",
        }

    agent.check_permissions = changing_permission
    checkpoint_snapshots = []

    def checkpoint_callback(candidate_plan, results):
        checkpoint_snapshots.append({
            "plan": candidate_plan,
            "results": list(results),
        })

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "PENDING", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
        checkpoint_callback=checkpoint_callback,
    )

    assert len(permission_calls) == 2, permission_calls
    assert len(results) == 1, results
    assert results[0]["status"] == "blocked", results
    assert results[0]["verification_status"] == "FAILED", results
    assert (
        results[0]["reason"] == "Permission revoked before side effect."
    ), results
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert len(state["journal_events"]) == 1, state
    assert state["journal_events"][0]["status"] == "BLOCKED"
    assert len(checkpoint_snapshots) == 1, checkpoint_snapshots
    assert checkpoint_snapshots[0]["results"][0]["status"] == "blocked"

    print("PASS: Permission revocation blocks side effect")



# ---------------------------------------------------------
# TEST 14: BLOCKED Journal state must fail closed on resume.
# ---------------------------------------------------------

def test_blocked_resume_fails_closed():
    agent, state = make_agent("verified")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "BLOCKED", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["status"] == "blocked", results
    assert results[0]["verification_status"] == "BLOCKED", results
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert state["journal_events"] == [], state

    print("PASS: BLOCKED resume fails closed; no replay")


# ---------------------------------------------------------

# ---------------------------------------------------------
# TEST 15: SKIPPED Journal state must fail closed on resume.
# ---------------------------------------------------------

def test_skipped_resume_fails_closed():
    agent, state = make_agent("verified")
    plan = make_plan()

    results = agent.execute(
        plan,
        resume_state=make_resume_state(
            plan,
            {"step_1": "SKIPPED", "step_2": "PENDING"},
        ),
        action_journal_callback=make_journal_callback(state),
    )

    assert len(results) == 1, results
    assert results[0]["status"] == "blocked", results
    assert results[0]["verification_status"] == "SKIPPED", results
    assert state["executed_paths"] == [], state
    assert state["verification_calls"] == 0
    assert state["journal_events"] == [], state

    print("PASS: SKIPPED resume fails closed; no replay")


# RUN ALL TESTS
# ---------------------------------------------------------

tests = [
    test_failed_global_stop,
    test_unconfirmed_global_stop,
    test_journal_failure_blocks_executor,
    test_missing_resume_state_blocks_execution,
    test_duplicate_step_ids_block_execution,
    test_in_progress_resume_no_replay,
    test_verified_resume_requires_independent_verification,
    test_action_completed_resume_no_replay,
    test_verified_resume_verification_failure_blocks_replay,
    test_verified_resume_verifier_exception_blocks_replay,
    test_unverified_dependency_skips_execution,
    test_verified_step_with_unmet_dependency_requires_reconciliation,
    test_permission_revoked_before_side_effect_blocks_execution,
    test_blocked_resume_fails_closed,
    test_skipped_resume_fails_closed,
]

if __name__ == "__main__":
    print("========== M3-C AGENT TEST BATCH 1 ==========")
    print(f"Agent SHA256 verified: {actual_hash}")

    for test in tests:
        test()

    print("----------------------------------------------")
    print(f"M3-C AGENT TESTS: {len(tests)}/{len(tests)} PASS")
    print("Execution environment: Fake executor only")
    print("Production source files modified: NONE")
    print("Model training: NOT RUN")

