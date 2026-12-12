from pathlib import Path
import ast
import hashlib
import re
import sys

EXPECTED = {
    "agent/manager.py":
        "00C56E0EA7BF00B2E03D1A6B7477628412B64BCF600B1FDC31B210FD15FB720E",
    "agent/manager_with_recovery.py":
        "3D984149651640A9D65AFE1B5C79138CC85A0B77B35AC23731211A2ED6C5B5CF",
}

stage = Path(".m3c_global_failstop_stage")

def sha256(data):
    return hashlib.sha256(data).hexdigest().upper()

try:
    if stage.exists():
        raise RuntimeError("Stage directory already exists. Refusing overwrite.")

    originals = {}
    bom_flags = {}

    for name, expected in EXPECTED.items():
        raw = Path(name).read_bytes()
        actual = sha256(raw)

        if actual != expected:
            raise RuntimeError(
                f"Source hash mismatch: {name}\n"
                f"Expected: {expected}\nActual:   {actual}"
            )

        bom_flags[name] = raw.startswith(b"\xef\xbb\xbf")
        originals[name] = raw.decode("utf-8").replace("\r\n", "\n")
        print(f"SOURCE HASH PASS: {name}")

    # Manager: disable automatic recovery, retry and resume execution.
    name = "agent/manager.py"
    src = originals[name]

    old_constructor = (
        "        self.recovery = recovery\n"
        "        self.max_attempts = max(1, max_attempts)\n"
        "        self.resume_executor = resume_executor\n"
    )

    new_constructor = (
        "        # Global fail-stop: automatic recovery/retry/resume disabled.\n"
        "        self.recovery = None\n"
        "        self.max_attempts = 1\n"
        "        self.resume_executor = None\n"
    )

    if src.count(old_constructor) != 1:
        raise RuntimeError("Manager constructor anchor is not unique.")

    src = src.replace(old_constructor, new_constructor, 1)

    # Make retry authorization unconditionally false.
    pattern = (
        r"(?ms)^    @staticmethod\n"
        r"    def _retry_authorized\(.*?"
        r"(?=^    def |\Z)"
    )

    replacement = (
        "    @staticmethod\n"
        "    def _retry_authorized(recovery_result, plan=None):\n"
        '        """Automatic retry is disabled by global fail-stop policy."""\n'
        "        return False\n\n"
    )

    src, count = re.subn(pattern, replacement, src)

    if count != 1:
        raise RuntimeError(
            f"Manager retry method: expected 1 replacement, got {count}"
        )

    staged = {name: src}

    # RecoveryManager: preserve compatibility without RecoveryEngine.
    name = "agent/manager_with_recovery.py"

    recovery_wrapper = '''from agent.manager import Manager


class RecoveryManager(Manager):
    """
    Backward-compatible wrapper.
    Automatic RecoveryEngine execution and retry are disabled.
    """

    def __init__(
        self,
        planner=None,
        executor=None,
        verifier=None,
        max_attempts=3,
    ):
        super().__init__(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=None,
            max_attempts=1,
            resume_executor=None,
        )

    def _recover(self, plan, execution_result, verification_result):
        """Compatibility method; recovery is never authorized."""
        return {
            "updated_plan": plan,
            "retry": False,
            "stop": True,
            "reason": "Automatic recovery is disabled by global fail-stop policy.",
        }


def create_recovery_manager(
    planner=None,
    executor=None,
    verifier=None,
    max_attempts=3,
):
    return RecoveryManager(
        planner=planner,
        executor=executor,
        verifier=verifier,
        max_attempts=1,
    )
'''

    staged[name] = recovery_wrapper

    # Validate every staged source before writing any staged file.
    for name, content in staged.items():
        ast.parse(content.lstrip("\ufeff"), filename=name)
        print(f"AST VALIDATION PASS: {name}")

    stage.mkdir()

    for name, content in staged.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)

        original_newline = (
            "\r\n" if "\r\n" in originals[name] else "\n"
        )
        output = content.replace("\n", original_newline)

        if bom_flags[name]:
            output = "\ufeff" + output

        target.write_bytes(output.encode("utf-8"))

        print(f"STAGED: {name}")
        print(f"STAGED SHA256: {sha256(target.read_bytes())}")

    print("\nSTAGING COMPLETE")
    print("Original source files modified: NO")
    print("Existing backups overwritten: NO")
    print("Training started: NO")

except Exception as exc:
    print("\nSTAGING FAILED:", str(exc))
    print("Original source files modified: NO")
    sys.exit(1)