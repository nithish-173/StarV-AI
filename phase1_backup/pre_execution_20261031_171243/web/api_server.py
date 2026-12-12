from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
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
from web.conversation_store import (
    init_db as init_conversation_db,
    save_conversation,
    list_conversations,
    get_conversation,
    delete_conversation,
)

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

# Ensure the conversation tables exist before serving API requests.
init_conversation_db()


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=100)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=30)


class ChatResponse(BaseModel):
    answer: str


class ConversationMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)


class ConversationSaveRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    messages: list[ConversationMessageInput] = Field(
        min_length=1,
        max_length=500
    )




def authenticated_user_id(request: Request) -> int:
    user = request.session.get("user")

    if not isinstance(user, dict) or not user.get("id"):
        raise HTTPException(
            status_code=401,
            detail="Sign in to access server-saved conversations."
        )

    try:
        return int(user["id"])
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid authenticated session."
        )


@app.get("/api/conversations")
def api_list_conversations(request: Request):
    user_id = authenticated_user_id(request)

    try:
        return {"conversations": list_conversations(user_id)}
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not load conversations."
        )


@app.get("/api/conversations/{conversation_id}")
def api_get_conversation(conversation_id: str, request: Request):
    user_id = authenticated_user_id(request)

    try:
        conversation = get_conversation(user_id, conversation_id)
        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )
        return conversation
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not load this conversation."
        )


@app.post("/api/conversations")
def api_save_conversation(
    request_data: ConversationSaveRequest,
    request: Request
):
    user_id = authenticated_user_id(request)

    title = request_data.title.strip()
    if not title:
        raise HTTPException(
            status_code=422,
            detail="Conversation title cannot be empty."
        )

    messages = [
        {"role": item.role, "content": item.content}
        for item in request_data.messages
    ]

    try:
        saved = save_conversation(
            user_id,
            request_data.conversation_id,
            title,
            messages,
        )

        if not saved:
            raise HTTPException(
                status_code=403,
                detail="You cannot modify this conversation."
            )

        return {
            "status": "saved",
            "conversation_id": request_data.conversation_id,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not save this conversation."
        )


@app.delete("/api/conversations/{conversation_id}")
def api_delete_conversation(conversation_id: str, request: Request):
    user_id = authenticated_user_id(request)

    try:
        deleted = delete_conversation(user_id, conversation_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )
        return {"status": "deleted", "conversation_id": conversation_id}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not delete this conversation."
        )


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
