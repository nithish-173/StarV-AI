from pathlib import Path

path = Path("web-ui/src/App.jsx")
source = path.read_text(encoding="utf-8-sig")

old = 'body: JSON.stringify({ message: question }),'

new = '''body: JSON.stringify({
          message: question,
          conversation_id: activeIdRef.current,
          history: nextMessages.slice(0, -1).slice(-30),
        }),'''

count = source.count(old)

if count != 1:
    raise SystemExit(
        f"STOP: Expected one chat request body, found {count}. No changes made."
    )

source = source.replace(old, new, 1)
path.write_text(source, encoding="utf-8")

print("SUCCESS: Frontend now sends conversation ID and previous chat history.")
