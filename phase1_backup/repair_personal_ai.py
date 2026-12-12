from pathlib import Path

path = Path("ai_core/personal_ai.py")
source = path.read_text(encoding="utf-8-sig")

broken = '        return f"{prefix}\nUser question: {question}"'
correct = '        return f"{prefix}\\nUser question: {question}"'

count = source.count(broken)

if count != 1:
    raise SystemExit(
        f"STOP: Expected one broken f-string, found {count}. No changes made."
    )

source = source.replace(broken, correct, 1)
path.write_text(source, encoding="utf-8")

print("SUCCESS: Broken f-string repaired.")
