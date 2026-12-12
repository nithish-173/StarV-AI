from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from starlette.middleware.sessions import SessionMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / '.env')

from ai_core.personal_ai import PersonalAI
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


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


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
        answer = personal_ai.answer(question)
        return ChatResponse(answer=str(answer))
    except Exception:
        # Avoid exposing credentials or internal exception details to the browser.
        raise HTTPException(
            status_code=500,
            detail="Personal-AI could not process this message."
        )
