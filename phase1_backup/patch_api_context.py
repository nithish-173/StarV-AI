from pathlib import Path
import re

path = Path("web/api_server.py")
source = path.read_text(encoding="utf-8-sig")

source = source.replace(
    "from pydantic import BaseModel, Field",
    "from pydantic import BaseModel, Field\nfrom typing import Literal"
)

source = source.replace(
    "from ai_core.personal_ai import PersonalAI",
    "from ai_core.personal_ai import PersonalAI, ConversationContext"
)

old_models = '''class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


class ChatResponse(BaseModel):
    answer: str
'''

new_models = '''class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=100)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=30)


class ChatResponse(BaseModel):
    answer: str
'''

if source.count(old_models) != 1:
    raise SystemExit("STOP: Could not uniquely locate the chat models.")

source = source.replace(old_models, new_models, 1)

old_chat = '''@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    try:
        answer = personal_ai.answer(question)
        return ChatResponse(answer=str(answer))
    except Exception:
        # Avoid exposing credentials or internal exception details to the browser.
        raise HTTPException(
            status_code=500,
            detail="Personal-AI could not process this message."
        )
'''

new_chat = '''@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    try:
        # Build an isolated context for this conversation request.
        conversation_context = ConversationContext(max_turns=3)

        history = [
            {"role": item.role, "content": item.content}
            for item in request.history
        ]

        answer = personal_ai.answer(
            question,
            recent_history=history,
            conversation_context=conversation_context,
        )

        return ChatResponse(answer=str(answer))

    except Exception:
        # Avoid exposing credentials or internal exception details to the browser.
        raise HTTPException(
            status_code=500,
            detail="Personal-AI could not process this message."
        )
'''

if source.count(old_chat) != 1:
    raise SystemExit("STOP: Could not uniquely locate the existing chat endpoint.")

source = source.replace(old_chat, new_chat, 1)

path.write_text(source, encoding="utf-8")
print("SUCCESS: Backend conversation context integration updated.")
