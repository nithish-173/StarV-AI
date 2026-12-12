from pathlib import Path
import hashlib

source = Path("m3b_exception_reconciliation_test.py")
destination = Path("m3b_corrected_exception_reconciliation_test.py")

old_hash = "3D3434196576B9207F28F18F2BCB205B923080AFD49A569187F528775DA13835"
new_hash = "00C56E0EA7BF00B2E03D1A6B7477628412B64BCF600B1FDC31B210FD15FB720E"

if not source.is_file():
    raise RuntimeError("Original exception test is missing")
if destination.exists():
    raise RuntimeError("Corrected test already exists; refusing overwrite")

text = source.read_text(encoding="utf-8")

if text.count(old_hash) != 1:
    raise RuntimeError("Expected original Manager hash exactly once")

text = text.replace(old_hash, new_hash, 1)

old_assertions = '''        assert result.status == "ERROR", result.status
        assert manifest["steps"]["step_1"]["status"] == "IN_PROGRESS"
        assert [event["status"] for event in events] == ["IN_PROGRESS"]
'''

new_assertions = '''        assert result.status == "NEEDS_RECONCILIATION", result.status
        assert manifest["steps"]["step_1"]["status"] == "NEEDS_RECONCILIATION"
        assert [event["status"] for event in events] == [
            "IN_PROGRESS",
            "NEEDS_RECONCILIATION",
        ]
        assert result.error == "SIMULATED_EXECUTOR_EXCEPTION", result.error
'''

if text.count(old_assertions) != 1:
    raise RuntimeError("Exception test assertion anchor mismatch")

text = text.replace(old_assertions, new_assertions, 1)

text = text.replace(
    'print("[PASS] Manifest preserves IN_PROGRESS state")',
    'print("[PASS] Manifest reconciled to NEEDS_RECONCILIATION")',
)
text = text.replace(
    'print("[PASS] Journal preserves IN_PROGRESS event")',
    'print("[PASS] Journal records IN_PROGRESS then NEEDS_RECONCILIATION")',
)

destination.write_text(text, encoding="utf-8")

actual = hashlib.sha256(
    Path("agent/manager.py").read_bytes()
).hexdigest().upper()

if actual != new_hash:
    destination.unlink(missing_ok=True)
    raise RuntimeError("Current Manager source hash mismatch")

print("[CREATED]", destination.name)
print("[PASS] Manager source hash pin updated")
print("[PASS] Exception assertions updated")
print("[PASS] Original test unchanged")
