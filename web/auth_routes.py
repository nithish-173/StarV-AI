import os
import secrets
import warnings

from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import RedirectResponse
from web.user_store import upsert_user, update_profile

router = APIRouter(prefix="/api/auth", tags=["authentication"])
oauth = OAuth()

GOOGLE_METADATA = "https://accounts.google.com/.well-known/openid-configuration"
APPLE_METADATA = "https://appleid.apple.com/.well-known/openid-configuration"

# A process-local fallback is for development only.
# Set AUTH_SESSION_SECRET in .env before relying on sessions across restarts.
SESSION_SECRET = os.getenv("AUTH_SESSION_SECRET", "")
if not SESSION_SECRET:
    SESSION_SECRET = secrets.token_urlsafe(48)
    warnings.warn(
        "AUTH_SESSION_SECRET is unset. Sessions will not survive API restarts. "
        "Set a persistent random secret in .env.",
        RuntimeWarning,
    )


def provider_configured(provider: str) -> bool:
    if provider == "google":
        return bool(
            os.getenv("GOOGLE_CLIENT_ID")
            and os.getenv("GOOGLE_CLIENT_SECRET")
        )

    if provider == "apple":
        return bool(
            os.getenv("APPLE_CLIENT_ID")
            and os.getenv("APPLE_CLIENT_SECRET")
        )

    return False


def get_provider(provider: str):
    if not provider_configured(provider):
        raise HTTPException(
            status_code=503,
            detail=f"{provider.title()} sign-in is not configured yet.",
        )

    if provider == "google":
        metadata_url = GOOGLE_METADATA
        client_id = os.environ["GOOGLE_CLIENT_ID"]
        client_secret = os.environ["GOOGLE_CLIENT_SECRET"]
        scope = "openid email profile"
    else:
        metadata_url = APPLE_METADATA
        client_id = os.environ["APPLE_CLIENT_ID"]
        # Apple requires a valid developer-signed client-secret JWT.
        client_secret = os.environ["APPLE_CLIENT_SECRET"]
        scope = "openid email name"

    name = f"personal_ai_{provider}"

    # Register once per process.
    client = oauth.create_client(name)
    if client is None:
        oauth.register(
            name=name,
            server_metadata_url=metadata_url,
            client_id=client_id,
            client_secret=client_secret,
            client_kwargs={"scope": scope},
        )
        client = oauth.create_client(name)

    return client


@router.get("/status")
async def auth_status():
    return {
        "google_configured": provider_configured("google"),
        "apple_configured": provider_configured("apple"),
        "login_ready": (
            provider_configured("google")
            or provider_configured("apple")
        ),
    }


@router.get("/me")
async def current_user(request: Request):
    user = request.session.get("user")
    if not user:
        return {"authenticated": False, "user": None}

    return {"authenticated": True, "user": user}


@router.get("/{provider}/login")
async def start_login(provider: str, request: Request):
    if provider not in {"google", "apple"}:
        raise HTTPException(status_code=404, detail="Unknown sign-in provider.")

    client = get_provider(provider)
    redirect_uri = os.getenv(
        f"{provider.upper()}_REDIRECT_URI",
        f"http://localhost:8000/api/auth/{provider}/callback",
    )

    # Apple web sign-in normally posts its response to the callback.
    # Production Apple sign-in also requires its appropriate HTTPS setup.
    extra = {"response_mode": "form_post"} if provider == "apple" else {}
    return await client.authorize_redirect(
        request,
        redirect_uri,
        **extra,
    )


async def finish_login(provider: str, request: Request):
    client = get_provider(provider)
    token = await client.authorize_access_token(request)

    userinfo = token.get("userinfo")
    if not userinfo:
        userinfo = await client.parse_id_token(request, token)

    if not userinfo or not userinfo.get("sub"):
        raise HTTPException(
            status_code=401,
            detail="The identity provider did not return a verified identity.",
        )

    # Persist the verified provider identity in SQLite.
    db_user = upsert_user(
        provider=provider,
        subject=str(userinfo["sub"]),
        email=userinfo.get("email"),
        email_verified=userinfo.get("email_verified", False),
        name=userinfo.get("name"),
    )

    request.session.clear()
    request.session["user"] = {
        "id": db_user["id"],
        "provider": db_user["provider"],
        "subject": db_user["provider_subject"],
        "email": db_user["email"],
        "email_verified": bool(db_user["email_verified"]),
        "name": db_user["name"],
        "username": db_user["username"],
        "date_of_birth": db_user["date_of_birth"],
    }

    frontend_url = os.getenv(
        "PERSONAL_AI_FRONTEND_URL",
        "http://localhost:5173",
    )
    return RedirectResponse(url=frontend_url, status_code=303)


@router.get("/google/callback")
async def google_callback(request: Request):
    return await finish_login("google", request)


@router.get("/apple/callback")
async def apple_callback_get(request: Request):
    return await finish_login("apple", request)


@router.post("/apple/callback")
async def apple_callback_post(request: Request):
    return await finish_login("apple", request)


@router.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return {"ok": True}



class ProfileUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    username: str = Field(min_length=3, max_length=30)
    date_of_birth: str | None = None


@router.post("/profile")
async def save_user_profile(data: ProfileUpdate, request: Request):
    user = request.session.get("user")

    if not user:
        raise HTTPException(status_code=401, detail="Please sign in first.")

    name = data.name.strip()
    username = data.username.strip().lstrip("@")

    if not name:
        raise HTTPException(status_code=422, detail="Name cannot be empty.")

    if not username.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(status_code=422, detail="Username can contain letters, numbers, underscores and hyphens.")

    dob = data.date_of_birth
    if dob:
        from datetime import date
        try:
            date.fromisoformat(dob)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid date of birth.")

    saved = update_profile(
        provider=user["provider"],
        subject=user["subject"],
        name=name,
        username=username,
        date_of_birth=dob or None,
    )

    if not saved:
        raise HTTPException(status_code=404, detail="User account not found.")

    request.session["user"].update({
        "name": saved["name"],
        "username": saved["username"],
        "date_of_birth": saved["date_of_birth"],
    })

    return {
        "ok": True,
        "user": request.session["user"],
    }
