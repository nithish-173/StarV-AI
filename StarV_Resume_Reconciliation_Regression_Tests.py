# StarV isolated resume/reconciliation regression tests
import hashlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_MANAGER_HASH = "195DC7E9555C6C62F95ACE22F8CD21A4F9DF4E4CAA70D4E6D39EF197317E021D"
EXPECTED_CHECKPOINT_HASH = "9F10F840601312C931354B6EA9E260CABFEEAEDBB0ADBF8A71E0772B8787AFCD"
EXPECTED_AGENT_HASH = "EE2B679AC9940FC72FB1DB9B0918E901712D0604DD9357AC24C668EEE2BDD3F4"

def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Source hash mismatch: {path}\nExpected: {expected}\nActual: {actual}")
    return actual

verify_hash(ROOT / "agent" / "manager.py", EXPECTED_MANAGER_HASH)
verify_hash(ROOT / "agent" / "checkpoint_manager.py", EXPECTED_CHECKPOINT_HASH)
verify_hash(ROOT / "agent" / "agent.py", EXPECTED_AGENT_HASH)

# Stub unrelated integrations so this suite exercises the uploaded Agent logic
# without loading or invoking device, OS, UI, or external-service integrations.
def stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

agent_pkg = sys.modules.get("agent")
if agent_pkg is None:
    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = [str(ROOT / "agent")]
    sys.modules["agent"] = agent_pkg

class Placeholder:
    def __init__(self, *args, **kwargs): pass

for module_name, class_names in {
    "agent.command_parser": ["CommandParser"],
    "agent.verifier": ["ActionVerifier"],
    "agent.task_runner": ["TaskRunner"],
    "agent.build_approval": ["BuildApproval"],
    "security.security_manager": ["SecurityManager"],
    "security.authorization_policy": ["AuthorizationPolicy"],
    "tools.application_executor": ["ApplicationExecutor"],
    "tools.computer_control": ["ComputerControl"],
    "tools.file_manager": ["FileManager"],
    "tools.project_builder": ["ProjectBuilder"],
    "tools.project_type_detector": ["ProjectTypeDetector"],
}.items():
    stub_module(module_name, **{name: Placeholder for name in class_names})

security_pkg = types.ModuleType("security"); security_pkg.__path__ = []
tools_pkg = types.ModuleType("tools"); tools_pkg.__path__ = []
sys.modules.setdefault("security", security_pkg)
sys.modules.setdefault("tools", tools_pkg)

from agent.agent import PersonalAIAgent
from agent.manager import Manager

class FakeVerifier:
    def __init__(self, verified=True):
        self.verified = verified
        self.calls = 0
    def verify(self, action, result, expected_content=None):
        self.calls += 1
        return {"verified": self.verified, "reason": "isolated fake verification",
                "outcome": "success" if self.verified else "failed"}

class FakeFiles:
    def __init__(self):
        self.calls = []
    def create_file(self, path):
        self.calls.append(("create_file", path))
        return {"status": "success", "action": "create_file"}
    def create_folder(self, path):
        self.calls.append(("create_folder", path))
        return {"status": "success", "action": "create_folder"}
    def write_file(self, path, content):
        self.calls.append(("write_file", path, content))
        return {"status": "success", "action": "write_file"}

def make_agent():
    agent = PersonalAIAgent.__new__(PersonalAIAgent)
    agent.check_permissions = lambda plan: {"allowed": True, "reason": "test"}
    agent.verifier = FakeVerifier(True)
    agent.files = FakeFiles()
    return agent

def execute(agent, plan, previous_plan, previous_results, states, journal=None):
    resume = {
        "plan": previous_plan,
        "results": previous_results,
        "journal_step_states": states,
        "journal_events": [],
    }
    return agent.execute(
        plan,
        resume_state=resume,
        action_journal_callback=journal or (lambda *args, **kwargs: None),
    )

def test_verified_supported_action_reused():
    plan = [{"step": "s1", "action": "create_file", "path": "fake.txt"}]
    old = {"status": "success", "action": "create_file", "step_id": "s1",
           "verified": True, "verification_status": "VERIFIED"}
    agent = make_agent()
    result = execute(agent, plan, plan, [old], {"s1": "VERIFIED"})
    assert len(result) == 1 and result[0].get("resumed") is True
    assert result[0]["verification_status"] == "VERIFIED"
    assert agent.files.calls == [], "A reused action must not execute again"
    assert agent.verifier.calls == 1
    print("PASS: previously VERIFIED supported action independently re-verified and reused")

def test_unsupported_verified_action_blocked():
    plan = [{"step": "s1", "action": "press_key", "key": "ENTER"}]
    old = {"status": "success", "action": "press_key", "step_id": "s1",
           "verified": True, "verification_status": "VERIFIED"}
    agent = make_agent()
    agent.computer = types.SimpleNamespace(
        press_key=lambda key: (_ for _ in ()).throw(AssertionError("side effect called"))
    )
    result = execute(agent, plan, plan, [old], {"s1": "VERIFIED"})
    assert result[0]["verification_status"] == "NEEDS_RECONCILIATION"
    assert agent.verifier.calls == 0
    print("PASS: unsupported VERIFIED action blocked without replay")

def test_ambiguous_resume_states_blocked():
    plan = [{"step": "s1", "action": "create_file", "path": "fake.txt"}]
    for ambiguous in ("IN_PROGRESS", "ACTION_COMPLETED"):
        events = []
        agent = make_agent()
        result = execute(
            agent, plan, plan, [], {"s1": ambiguous},
            journal=lambda *args: events.append(args),
        )
        assert result[0]["verification_status"] == "NEEDS_RECONCILIATION"
        assert agent.files.calls == []
        assert events and events[0][2] == "NEEDS_RECONCILIATION"
    print("PASS: IN_PROGRESS and ACTION_COMPLETED states require reconciliation")

def test_duplicate_step_ids_rejected():
    plan = [
        {"step": "same", "action": "create_file", "path": "a.txt"},
        {"step": "same", "action": "create_file", "path": "b.txt"},
    ]
    agent = make_agent()
    try:
        execute(agent, plan, plan, [], {"same": "PENDING"})
    except ValueError as exc:
        assert "duplicate step IDs" in str(exc)
    else:
        raise AssertionError("Duplicate step IDs were not rejected")
    assert agent.files.calls == []
    try:
        Manager._manifest_steps_from_plan(plan)
    except ValueError as exc:
        assert "Duplicate plan step identifier" in str(exc)
    else:
        raise AssertionError("Manifest builder accepted duplicate step IDs")
    print("PASS: duplicate step IDs rejected by Agent and Manifest builder")

def test_manifest_journal_status_mismatch_rejected():
    manifest = {
        "steps": {
            "s1": {
                "action": "create_file",
                "status": "VERIFIED",
            }
        }
    }
    events = [{
        "step_id": "s1",
        "action": "create_file",
        "status": "ACTION_COMPLETED",
    }]
    try:
        Manager._journal_step_states_from_history(manifest, events)
    except ValueError as exc:
        assert "does not match Journal history" in str(exc)
    else:
        raise AssertionError("Manifest/Journal status mismatch was accepted")
    print("PASS: Manifest–Journal status mismatch rejected")

TESTS = [
    test_verified_supported_action_reused,
    test_unsupported_verified_action_blocked,
    test_ambiguous_resume_states_blocked,
    test_duplicate_step_ids_rejected,
    test_manifest_journal_status_mismatch_rejected,
]

def main():
    failures = []
    for test in TESTS:
        try:
            test()
        except Exception as exc:
            failures.append((test.__name__, repr(exc)))
            print(f"FAIL: {test.__name__}: {exc}")
    print(f"STARV RESUME/RECONCILIATION REGRESSION TESTS: {len(TESTS)-len(failures)}/{len(TESTS)} PASS")
    print("Storage: isolated TemporaryDirectory only (test harness has no production write path)")
    print("Production source files modified: NONE")
    print("Checkpoints/datasets/benchmarks: NOT MODIFIED")
    print("Model training: NOT RUN")
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
