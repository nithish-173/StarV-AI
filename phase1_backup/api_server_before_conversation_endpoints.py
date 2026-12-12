from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
from starlette.middleware.sessions import SessionMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / '.env')

from ai_core.personal_ai import PersonalAI, ConversationContext
from web.auth_routes import router as auth_router, SESSION_SECRET

app = FastAPI(title="Personal-AI API")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="personal_ai_session",
    same_site="lax",
    https_only=False,  # Local HTTP development only; enable HTTPS in production.
    max_age=28800,
)
app.include_router(auth_router)

# Initialize the existing Personal-AI once when the API process starts.
personal_ai = PersonalAI()


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=100)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=30)


class ChatResponse(BaseModel):
    answer: str


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Personal-AI"}


@app.post("/api/chat", response_model=ChatResponse)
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
