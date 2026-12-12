from pathlib import Path
import hashlib
import shutil

root = Path.cwd()

manager_hash = "00C56E0EA7BF00B2E03D1A6B7477628412B64BCF600B1FDC31B210FD15FB720E"
checkpoint_hash = "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293D27DDA6A39BA8C7E"
old_hash = "3D3434196576B9207F28F18F2BCB205B923080AFD49A569187F528775DA13835"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

manager = root / "agent" / "manager.py"
checkpoint = root / "agent" / "checkpoint_manager.py"

if sha(manager) != manager_hash:
    raise RuntimeError("Current Manager hash mismatch")
if sha(checkpoint) != checkpoint_hash:
    raise RuntimeError("CheckpointManager hash mismatch")

copies = [
    (
        root / "m3b_manager_m2_regression_tests.py",
        root / "m3b_corrected_manager_m2_regression_tests.py",
    ),
    (
        root / "m3b_manager_m3a_dedicated_tests.py",
        root / "m3b_corrected_manager_m3a_dedicated_tests.py",
    ),
]

for source, destination in copies:
    if not source.is_file():
        raise RuntimeError(f"Missing test source: {source.name}")
    if destination.exists():
        raise RuntimeError(f"Destination already exists; refusing overwrite: {destination.name}")

    content = source.read_text(encoding="utf-8")
    count = content.count(old_hash)
    if count != 1:
        raise RuntimeError(
            f"{source.name}: expected one old Manager hash, found {count}"
        )

    content = content.replace(old_hash, manager_hash, 1)
    destination.write_text(content, encoding="utf-8")

    if manager_hash not in destination.read_text(encoding="utf-8"):
        raise RuntimeError(f"Updated hash verification failed: {destination.name}")

    print(f"[CREATED] {destination.name}")
    print("[PASS] Updated Manager hash")

print("CORRECTED REGRESSION COPIES: READY")
print("Original test files: UNCHANGED")
print("Source files: UNCHANGED")
