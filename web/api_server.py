from contextlib import asynccontextmanager
from pathlib import Path
import asyncio
import json
import queue
import secrets
import sys
from datetime import datetime, timezone
import psutil

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, SecretStr
from typing import Literal

AgentId = Literal[
    "main_chat",
    "coding_agent",
    "research_agent",
    "memory_agent",
    "browser_agent",
    "task_agent",
    "system_agent",
]
from dotenv import load_dotenv
from starlette.middleware.sessions import SessionMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from ai_core.personal_ai import StarV, PersonalAI, ConversationContext
from eco_ai.snapshot import collect_eco_snapshot
from eco_ai.history_store import (
    init_db as init_eco_ai_history_db,
    save_snapshot as save_eco_ai_snapshot,
    list_snapshots as list_eco_ai_snapshots,
)
from orchestrator.jarvis_orchestrator import JarvisOrchestrator
from orchestrator.background_supervisor import AlwaysOnBackgroundSupervisor
from orchestrator.change_set_manager import ChangeSetManager
from orchestrator.self_development_approval import (
    init_db as init_self_development_approval_db,
    create_approval as create_sd_approval,
    get_approval as get_sd_approval,
    approve_approval as approve_sd_approval,
    reject_approval as reject_sd_approval,
    get_approval_events as get_sd_approval_events,
    list_approvals as list_sd_approvals,
)
from orchestrator.self_development_backup_manager import (
    SelfDevelopmentBackupManager,
)
from orchestrator.self_development_executor import SelfDevelopmentExecutor
from learning.knowledge_promotion import KnowledgePromotionManager
from learning.self_improvement import SelfImprovement
from tools.android_device_manager import (
    AndroidDeviceError,
    AndroidDeviceManager,
    MAX_DEVICES,
)

from web.auth_routes import router as auth_router, SESSION_SECRET
from web.user_store import init_db as init_user_db, get_user_by_id
from web.task_approval_store import init_db as init_task_approval_db
from web.task_approval_store import (
    create_approval as create_task_approval,
    get_approval as get_task_approval,
    transition_approval as transition_task_approval,
)
from web.conversation_store import (
    init_db as init_conversation_db,
    save_conversation,
    list_conversations,
    get_conversation,
    delete_conversation,
)
from web.progress_hub import progress_hub


# =============================================
# APPLICATION INITIALIZATION
# =============================================

@asynccontextmanager
async def starv_lifespan(_app: FastAPI):
    background_supervisor.start()
    try:
        yield
    finally:
        background_supervisor.stop()


app = FastAPI(title="StarV API", lifespan=starv_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://10.0.2.2:8000",
        "https://appassets.androidplatform.net",
    ],
    allow_origin_regex=r"^https?://(192\.168|10\.|172\.(1[6-9]|2\d|3[01]))\.[0-9.]+(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="personal_ai_session",
    same_site="lax",
    https_only=False,
    max_age=28800,
)

app.include_router(auth_router)

def _verify_registered_user_identity(user_id, purpose):
    """Production identity verifier backed by SQLite users table."""
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
        or not isinstance(purpose, str)
        or not purpose.strip()
    ):
        return False
    return get_user_by_id(user_id) is not None


# Initialize StarV exactly once.
starv = StarV()
personal_ai = starv

# Reuse the existing StarV agent and wire SQLite identity verification.
jarvis_orchestrator = JarvisOrchestrator(
    starv,
    memory_identity_verifier=_verify_registered_user_identity,
)


# Android device manager is initialized only when an authenticated
# Android endpoint is used. It does not connect to devices on startup.
_android_device_manager = None


def get_android_device_manager():
    global _android_device_manager

    if _android_device_manager is None:
        try:
            _android_device_manager = AndroidDeviceManager()
        except AndroidDeviceError:
            raise HTTPException(
                status_code=503,
                detail="Android device service is unavailable.",
            )

    return _android_device_manager


# Initialize user database before dependent conversation tables.
init_user_db()
init_eco_ai_history_db()
init_conversation_db()
init_task_approval_db()
init_self_development_approval_db()

sd_change_set_manager = ChangeSetManager(
    project_root=PROJECT_ROOT,
    engine=jarvis_orchestrator.self_development_engine,
)
sd_backup_manager = SelfDevelopmentBackupManager(
    project_root=PROJECT_ROOT,
    change_set_manager=sd_change_set_manager,
)
sd_executor = SelfDevelopmentExecutor(
    project_root=PROJECT_ROOT,
    change_set_manager=sd_change_set_manager,
    backup_manager=sd_backup_manager,
)
sd_self_improvement = SelfImprovement(
    history_file=PROJECT_ROOT / "data" / "self_improvement_history.json"
)
sd_knowledge_promotion = KnowledgePromotionManager(
    unknown_questions=personal_ai.unknown_questions,
    knowledge_file=PROJECT_ROOT / "knowledge" / "knowledge.json",
    memory_integration=jarvis_orchestrator.memory_integration,
    knowledge_graph=personal_ai.rag_graph.graph,
    on_promoted=personal_ai.reload_knowledge,
)


def _probe_self_dev_state() -> dict:
    try:
        return {"pending_approvals": len(list_sd_approvals(status="pending"))}
    except Exception:
        return {"pending_approvals": 0}


def _probe_android_state() -> dict:
    apk_ready = (PROJECT_ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk").is_file()
    devices = 0
    if _android_device_manager is not None:
        try:
            devices = len(_android_device_manager.list_devices())
        except Exception:
            devices = 0
    return {"devices": devices, "apk_ready": apk_ready}


def _probe_eco_ai_state() -> dict:
    try:
        snaps = list_eco_ai_snapshots(limit=1)
        return {"snapshots": len(snaps), "latest_score": snaps[0].get("eco_score") if snaps else None}
    except Exception:
        return {"snapshots": 0}


background_supervisor = AlwaysOnBackgroundSupervisor(
    starv=starv,
    orchestrator=jarvis_orchestrator,
    project_root=PROJECT_ROOT,
    interval_seconds=10.0,
    external_refresh_interval_seconds=120.0,
    android_probe=_probe_android_state,
    self_dev_probe=_probe_self_dev_state,
    eco_ai_probe=_probe_eco_ai_state,
)


# =============================================
# REQUEST / RESPONSE MODELS
# =============================================

class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=100)
    agent_id: AgentId = "main_chat"
    history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=30,
    )


class ChatResponse(BaseModel):
    answer: str


class ConversationMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)


class ConversationSaveRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    agent_id: AgentId = "main_chat"
    messages: list[ConversationMessageInput] = Field(
        min_length=1,
        max_length=500,
    )



class SecuritySettingUpdate(BaseModel):
    enabled: StrictBool

class ApprovalFeedbackRequest(BaseModel):
    feedback: str | None = Field(default=None, max_length=5000)


class AndroidRegisterExistingRequest(BaseModel):
    serial: str = Field(min_length=1, max_length=100)
    slot: int = Field(ge=1, le=5)
    label: str = Field(min_length=1, max_length=60)

class AndroidPairRequest(BaseModel):
    label: str = Field(min_length=1, max_length=60)
    host: str = Field(min_length=1, max_length=45)
    pairing_port: int = Field(ge=1, le=65535)
    connect_port: int = Field(ge=1, le=65535)
    pairing_code: SecretStr = Field(min_length=1, max_length=20)


class OllamaConfigRequest(BaseModel):
    enabled: StrictBool | None = None
    model: str | None = Field(default=None, max_length=200)
    host: str | None = Field(default=None, max_length=300)


class ClaudeResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    sync_to_supabase: StrictBool = False


class SupabaseAuthRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: SecretStr = Field(min_length=6, max_length=200)


# =============================================
# AUTHENTICATION
# =============================================

def authenticated_user_id(request: Request) -> int:
    user = request.session.get("user")

    if not isinstance(user, dict) or not user.get("id"):
        raise HTTPException(
            status_code=401,
            detail="Sign in to access server-saved conversations.",
        )

    try:
        return int(user["id"])
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid authenticated session.",
        )


# =============================================
# CONVERSATION ENDPOINTS
# =============================================

@app.get("/api/conversations")
def api_list_conversations(
    request: Request,
    agent_id: AgentId = "main_chat",
):
    user_id = authenticated_user_id(request)

    try:
        return {
            "conversations": list_conversations(user_id, agent_id)
        }
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not load conversations.",
        )


@app.get("/api/conversations/{conversation_id}")
def api_get_conversation(
    conversation_id: str,
    request: Request,
    agent_id: AgentId = "main_chat",
):
    user_id = authenticated_user_id(request)

    try:
        conversation = get_conversation(
            user_id, conversation_id, agent_id
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return conversation

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not load this conversation.",
        )


@app.post("/api/conversations")
def api_save_conversation(
    request_data: ConversationSaveRequest,
    request: Request,
):
    user_id = authenticated_user_id(request)

    title = request_data.title.strip()

    if not title:
        raise HTTPException(
            status_code=422,
            detail="Conversation title cannot be empty.",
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
            request_data.agent_id,
        )

        if not saved:
            raise HTTPException(
                status_code=403,
                detail="You cannot modify this conversation.",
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
            detail="Could not save this conversation.",
        )


@app.delete("/api/conversations/{conversation_id}")
def api_delete_conversation(
    conversation_id: str,
    request: Request,
    agent_id: AgentId = "main_chat",
):
    user_id = authenticated_user_id(request)

    try:
        deleted = delete_conversation(
            user_id, conversation_id, agent_id
        )

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return {
            "status": "deleted",
            "conversation_id": conversation_id,
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not delete this conversation.",
        )


# =============================================
# TASK APPROVAL ENDPOINTS
# =============================================

@app.get("/api/approvals/{approval_id}")
def api_get_task_approval(approval_id: str, request: Request):
    user_id = authenticated_user_id(request)

    try:
        approval = get_task_approval(user_id, approval_id)

        if approval is None:
            raise HTTPException(status_code=404, detail="Approval not found.")

        return approval

    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=500, detail="Stored approval data is invalid.")
    except Exception:
        raise HTTPException(status_code=500, detail="Could not load approval.")


@app.post("/api/approvals/{approval_id}/approve")
def api_approve_task_approval(approval_id: str, request: Request):
    user_id = authenticated_user_id(request)

    try:
        approval = get_task_approval(user_id, approval_id)

        if approval is None:
            raise HTTPException(status_code=404, detail="Approval not found.")

        if approval["status"] != "pending":
            raise HTTPException(status_code=409, detail="Approval is no longer pending.")

        updated = transition_task_approval(
            user_id, approval_id, "pending", "approved"
        )

        if not updated:
            raise HTTPException(status_code=409, detail="Approval state changed. Refresh and try again.")

        return {"approval_id": approval_id, "status": "approved"}

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Could not approve task.")


@app.post("/api/approvals/{approval_id}/reject")
def api_reject_task_approval(
    approval_id: str,
    request: Request,
    request_data: ApprovalFeedbackRequest | None = None,
):
    user_id = authenticated_user_id(request)
    feedback = request_data.feedback if request_data else None

    try:
        approval = get_task_approval(user_id, approval_id)

        if approval is None:
            raise HTTPException(status_code=404, detail="Approval not found.")

        if approval["status"] != "pending":
            raise HTTPException(status_code=409, detail="Approval is no longer pending.")

        updated = transition_task_approval(
            user_id, approval_id, "pending", "rejected", feedback
        )

        if not updated:
            raise HTTPException(status_code=409, detail="Approval state changed. Refresh and try again.")

        return {"approval_id": approval_id, "status": "rejected"}

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Could not reject task.")


@app.post("/api/approvals/{approval_id}/request-changes")
def api_request_task_changes(
    approval_id: str,
    request: Request,
    request_data: ApprovalFeedbackRequest,
):
    user_id = authenticated_user_id(request)
    feedback = request_data.feedback

    if not feedback or not feedback.strip():
        raise HTTPException(status_code=422, detail="Feedback is required.")

    try:
        approval = get_task_approval(user_id, approval_id)

        if approval is None:
            raise HTTPException(status_code=404, detail="Approval not found.")

        if approval["status"] != "pending":
            raise HTTPException(status_code=409, detail="Approval is no longer pending.")

        updated = transition_task_approval(
            user_id, approval_id, "pending", "changes_requested", feedback.strip()
        )

        if not updated:
            raise HTTPException(status_code=409, detail="Approval state changed. Refresh and try again.")

        return {"approval_id": approval_id, "status": "changes_requested"}

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Could not request task changes.")




def _map_manager_reconciliation_result(manager_result, normalized):
    """Expose uncertain execution as an explicit reconciliation requirement."""
    if manager_result.status not in {"UNCONFIRMED", "NEEDS_RECONCILIATION"}:
        return normalized

    return {
        "status": "reconciliation_required",
        "route": "action",
        "message": (
            "Previous execution is uncertain. Manual reconciliation is "
            "required; automatic replay is prohibited."
        ),
        "data": {
            "reconciliation_required": True,
            "manager_status": manager_result.status,
            "manager_error": manager_result.error,
            "checkpoint_status": manager_result.checkpoint_status,
            "checkpoint_error": manager_result.checkpoint_error,
            "checkpoint_task_id": manager_result.checkpoint_task_id,
        },
    }


@app.post("/api/approvals/{approval_id}/execute")
def api_execute_approved_task(approval_id: str, request: Request):
    user_id = authenticated_user_id(request)
    execution_claimed = False

    # Attach only to a stream owned by this authenticated session.
    progress_request_id = request.headers.get("X-Progress-Request-ID")
    progress_owner = None

    if (
        isinstance(progress_request_id, str)
        and 16 <= len(progress_request_id) <= 256
    ):
        try:
            candidate_owner = _progress_owner_key(request)

            if progress_hub.get_queue(
                progress_request_id,
                candidate_owner,
            ) is not None:
                progress_owner = candidate_owner
        except Exception:
            progress_owner = None

    def _publish_execution_progress(stage, message, details=None):
        if progress_owner is None:
            return

        try:
            progress_hub.publish(
                progress_request_id,
                progress_owner,
                stage,
                message,
                details,
            )
        except Exception:
            # Reporting must never interrupt actual task execution.
            pass

    def _finish_execution_progress(status, message):
        if progress_owner is None:
            return

        try:
            progress_hub.finish(
                progress_request_id,
                progress_owner,
                status,
                message,
            )
        except Exception:
            pass

    try:
        # -------------------------------------------------
        # OWNER AND APPROVAL STATUS CHECK
        # -------------------------------------------------

        approval = get_task_approval(user_id, approval_id)

        if approval is None:
            raise HTTPException(
                status_code=404,
                detail="Approval not found.",
            )

        if approval.get("status") != "approved":
            raise HTTPException(
                status_code=409,
                detail="Task must be approved before execution.",
            )

        plan = approval.get("execution_plan")

        if (
            not isinstance(plan, list)
            or not plan
            or not all(isinstance(step, dict) for step in plan)
        ):
            raise HTTPException(
                status_code=500,
                detail="Stored execution plan is invalid.",
            )

        agent = jarvis_orchestrator.agent

        # -------------------------------------------------
        # STORED AGENT CAPABILITY REVALIDATION
        # -------------------------------------------------

        from orchestrator.agent_registry import authorize_agent_plan

        stored_agent_id = approval.get('agent_id') or 'main_chat'

        try:
            capability_check = authorize_agent_plan(
                stored_agent_id,
                plan,
            )
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=403,
                detail='The stored approval has an invalid agent identity.',
            )

        if capability_check.get('allowed') is not True:
            raise HTTPException(
                status_code=403,
                detail=capability_check.get(
                    'reason',
                    'The stored agent is not authorized for this plan.',
                ),
            )

        # The owner-scoped task approval is authoritative for this
        # exact stored plan. Legacy in-memory BuildApproval remains
        # required only for non-API/local execution paths.

        # -------------------------------------------------
        # CURRENT AUTHORIZATION CHECK
        # -------------------------------------------------

        permission_check = agent.check_permissions(plan)

        if (
            not isinstance(permission_check, dict)
            or permission_check.get("allowed") is not True
        ):
            reason = (
                permission_check.get("reason", "Action permission denied.")
                if isinstance(permission_check, dict)
                else "Authorization check returned an invalid result."
            )

            raise HTTPException(
                status_code=403,
                detail=reason,
            )

        # -------------------------------------------------
        # ATOMIC EXECUTION CLAIM
        # -------------------------------------------------

        claimed = transition_task_approval(
            user_id,
            approval_id,
            "approved",
            "executing",
        )

        if not claimed:
            raise HTTPException(
                status_code=409,
                detail="Approval state changed. Refresh and try again.",
            )

        execution_claimed = True

        # -------------------------------------------------
        # EXECUTE THROUGH THE SHARED MANAGER + CHECKPOINT FLOW
        # -------------------------------------------------

        android_actions = {
            "open_android_application",
            "close_android_application",
        }

        contains_android_action = any(
            step.get("action") in android_actions
            for step in plan
        )

        android_manager = (
            get_android_device_manager()
            if contains_android_action
            else None
        )

        execution_context = {
            "user_id": user_id,
            "android_device_manager": android_manager,
            "progress_callback": _publish_execution_progress,
            "approved_task_context": {
                "owner_id": user_id,
                "approval_id": approval_id,
                "status": "executing",
            },
        }

        manager_result = jarvis_orchestrator.manager.run_prepared_plan(
            approval.get("task_description") or "Approved task",
            plan,
            task_id=approval_id,
            owner_id=user_id,
            agent_id=stored_agent_id,
            execution_context=execution_context,
        )

        original_exception = getattr(
            manager_result,
            "exception",
            None,
        )

        if isinstance(original_exception, HTTPException):
            raise original_exception

        raw_result = manager_result.execution_result
        normalized = jarvis_orchestrator._normalize_action_result(
            raw_result
        )

        normalized = _map_manager_reconciliation_result(
            manager_result,
            normalized,
        )

        # A successful raw Agent result is not sufficient if Manager
        # verification or checkpoint persistence did not succeed.
        if (
            manager_result.status != "SUCCESS"
            and normalized.get("status") == "success"
        ):
            normalized = {
                "status": "error",
                "route": "action",
                "message": (
                    manager_result.error
                    or "Manager verification or checkpoint persistence failed."
                ),
                "data": {
                    "manager_status": manager_result.status,
                    "checkpoint_status": manager_result.checkpoint_status,
                    "checkpoint_error": manager_result.checkpoint_error,
                },
            }

        result_status = normalized.get("status")

        # -------------------------------------------------
        # RELEASE IF EXECUTION DID NOT BEGIN
        # -------------------------------------------------

        if result_status in {"waiting_for_approval", "blocked"}:
            # Manager has already created and finalized a checkpoint for this
            # claimed execution. Do not return the approval to "approved":
            # replaying it would collide with that terminal checkpoint.
            _finish_execution_progress(
                "failed",
                normalized.get("message") or "Execution was blocked.",
            )

            if result_status == "waiting_for_approval":
                raise HTTPException(
                    status_code=409,
                    detail={
                        "status": "waiting_for_approval",
                        "message": normalized.get("message"),
                        "approval_status": "failed",
                    },
                )

            raise HTTPException(
                status_code=403,
                detail=normalized.get(
                    "message",
                    "Action permission denied.",
                ),
            )

        # -------------------------------------------------
        # FINALIZE EXECUTION STATUS
        # -------------------------------------------------

        final_status = (
            "completed"
            if result_status == "success"
            else "failed"
        )

        updated = transition_task_approval(
            user_id,
            approval_id,
            "executing",
            final_status,
        )

        if not updated:
            raise RuntimeError(
                "Execution finished but approval status could not be finalized."
            )

        execution_claimed = False

        _finish_execution_progress(
            final_status,
            normalized.get("message") or "Execution finished.",
        )

        response_payload = {
            "approval_id": approval_id,
            "status": final_status,
            "result": normalized,
            "execution": {
                "manager_status": manager_result.status,
                "checkpoint_status": manager_result.checkpoint_status,
                "checkpoint_task_id": manager_result.checkpoint_task_id,
                "attempts": manager_result.attempts,
                "memory_errors": list(manager_result.memory_errors),
            },
        }

        if result_status == "reconciliation_required":
            return JSONResponse(
                status_code=409,
                content=response_payload,
            )

        return response_payload

    except HTTPException:
        _finish_execution_progress(
            "failed",
            "Approved action could not be completed.",
        )

        # If an HTTPException occurs after execution was claimed,
        # mark the execution as failed before preserving the response.
        if execution_claimed:
            try:
                transition_task_approval(
                    user_id,
                    approval_id,
                    "executing",
                    "failed",
                )
            except Exception:
                pass

        raise

    except Exception:
        _finish_execution_progress(
            "failed",
            "An unexpected execution error occurred.",
        )

        # Once execution has been claimed, an unexpected error
        # must not leave the task available for automatic replay.
        if execution_claimed:
            try:
                transition_task_approval(
                    user_id,
                    approval_id,
                    "executing",
                    "failed",
                )
            except Exception:
                pass

        raise HTTPException(
            status_code=500,
            detail="Could not safely execute the approved task.",
        )

# =============================================

# =============================================
# AI SECURITY SETTINGS
# =============================================

@app.get("/api/security/settings")
def get_security_settings(request: Request):
    authenticated_user_id(request)

    return {
        "settings": personal_ai.security_manager.get_settings()
    }


@app.put("/api/security/settings/{setting_name}")
def update_security_setting(
    setting_name: str,
    data: SecuritySettingUpdate,
    request: Request,
):
    authenticated_user_id(request)

    security_manager = personal_ai.security_manager
    current_settings = security_manager.get_settings()

    if setting_name not in current_settings:
        raise HTTPException(
            status_code=404,
            detail="Unknown security setting.",
        )

    try:
        if data.enabled:
            security_manager.enable(setting_name)
        else:
            security_manager.disable(setting_name)

        return {
            "success": True,
            "settings": security_manager.get_settings(),
        }

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid security setting.",
        )


# =============================================
# AUTHENTICATED ANDROID DEVICE MANAGEMENT
# =============================================

@app.post("/api/android/register-existing")
def api_android_register_existing_device(
    request: Request,
    request_data: AndroidRegisterExistingRequest,
):
    user_id = authenticated_user_id(request)

    try:
        result = get_android_device_manager().register_existing_device(
            user_id=user_id,
            serial=request_data.serial,
            slot=request_data.slot,
            label=request_data.label,
        )

        return {
            "device_id": result["device_id"],
            "slot": result["slot"],
            "label": result["label"],
            "serial": result["serial"],
            "model": result["model"],
            "status": result["status"],
            "message": result["message"],
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Existing Android device registration failed.",
        )

@app.get("/api/android/available")
def api_android_available_devices(request: Request):
    user_id = authenticated_user_id(request)

    try:
        devices = get_android_device_manager().detect_connected_devices(user_id)
        return {"devices": devices}
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Available Android devices could not be retrieved.",
        )

@app.get("/api/android/devices")
def api_android_list_devices(request: Request):
    user_id = authenticated_user_id(request)

    try:
        devices = get_android_device_manager().list_devices(user_id)
        return {
            "devices": devices,
            "max_devices": MAX_DEVICES,
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android devices could not be retrieved.",
        )


@app.get("/api/android/devices/{device_id}/info")
def api_android_device_info(
    device_id: str,
    request: Request,
):
    user_id = authenticated_user_id(request)

    try:
        return get_android_device_manager().get_device_info(
            user_id=user_id,
            device_id=device_id,
        )
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android device information could not be retrieved.",
        )


@app.post("/api/android/pair")
def api_android_pair_device(
    request: Request,
    request_data: AndroidPairRequest,
):
    user_id = authenticated_user_id(request)

    try:
        result = get_android_device_manager().pair_and_connect(
            user_id=user_id,
            label=request_data.label,
            host=request_data.host,
            pairing_port=request_data.pairing_port,
            connect_port=request_data.connect_port,
            pairing_code=request_data.pairing_code.get_secret_value(),
        )

        # Never return the pairing code or raw ADB output.
        return {
            "device_id": result["device_id"],
            "slot": result["slot"],
            "label": result["label"],
            "serial": result["serial"],
            "status": result["status"],
            "message": result["message"],
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android device pairing failed.",
        )


@app.post("/api/android/devices/{device_id}/reconnect")
def api_android_reconnect_device(
    device_id: str,
    request: Request,
):
    user_id = authenticated_user_id(request)

    try:
        result = get_android_device_manager().reconnect(
            user_id,
            device_id,
        )

        return {
            "device_id": result["device_id"],
            "status": result["status"],
            "message": result["message"],
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android device reconnection failed.",
        )


@app.post("/api/android/devices/{device_id}/disconnect")
def api_android_disconnect_device(
    device_id: str,
    request: Request,
):
    user_id = authenticated_user_id(request)

    try:
        result = get_android_device_manager().disconnect(
            user_id,
            device_id,
        )

        return {
            "device_id": result["device_id"],
            "status": result["status"],
            "authorization_revoked": result["authorization_revoked"],
            "message": result["message"],
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android device disconnection failed.",
        )


@app.post("/api/android/devices/{device_id}/remove")
def api_android_remove_device(
    device_id: str,
    request: Request,
):
    user_id = authenticated_user_id(request)

    try:
        result = get_android_device_manager().remove_device(
            user_id,
            device_id,
        )

        return {
            "device_id": result["device_id"],
            "slot": result["slot"],
            "status": result["status"],
            "message": result["message"],
        }
    except AndroidDeviceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Android device removal failed.",
        )


# =============================================
# AUTHENTICATED LIVE DASHBOARD STATUS
# =============================================

@app.get("/api/dashboard/status")
def dashboard_status(request: Request):
    authenticated_user_id(request)

    try:
        process = psutil.Process()
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(str(PROJECT_ROOT))
        inference = personal_ai.inference
        model = getattr(inference, "model", None)
        memory_store = personal_ai.memory
        agent = personal_ai.agent

        agent_components = {
            "parser": hasattr(agent, "parser"),
            "verifier": hasattr(agent, "verifier"),
            "executor": hasattr(agent, "executor"),
            "computer_control": hasattr(agent, "computer"),
            "file_manager": hasattr(agent, "files"),
            "project_builder": hasattr(agent, "project_builder"),
            "task_runner": hasattr(agent, "task_runner"),
        }

        memory_items = memory_store.get_all_memory()

        return {
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": {
                "status": "online",
                "service": "Personal-AI",
            },
            "system": {
                "cpu_percent": psutil.cpu_percent(interval=0.1),
                "ram_percent": memory.percent,
                "ram_used_gb": round(memory.used / (1024 ** 3), 2),
                "ram_total_gb": round(memory.total / (1024 ** 3), 2),
                "disk_percent": disk.percent,
                "disk_used_gb": round(disk.used / (1024 ** 3), 2),
                "disk_total_gb": round(disk.total / (1024 ** 3), 2),
                "process_ram_mb": round(
                    process.memory_info().rss / (1024 ** 2), 2
                ),
                "python_version": sys.version.split()[0],
            },
            "model": {
                "loaded": model is not None,
                "evaluation_mode": (
                    not model.training if model is not None else False
                ),
                "device": str(getattr(inference, "device", "unknown")),
                "model_file": Path(
                    getattr(
                        inference,
                        "model_path",
                        PROJECT_ROOT / "ai_core" / "personal_ai_model.pt",
                    )
                ).name,
                "checkpoint_exists": Path(
                    getattr(
                        inference,
                        "model_path",
                        PROJECT_ROOT / "ai_core" / "personal_ai_model.pt",
                    )
                ).is_file(),
                "vocabulary_size": len(
                    getattr(
                        getattr(inference, "tokenizer", None),
                        "vocab",
                        {}
                    )
                ),
            },
            "orchestrator": {
                "initialized": jarvis_orchestrator is not None,
                "agent_reused": (
                    jarvis_orchestrator.agent is personal_ai.agent
                ),
                "components": agent_components,
            },
            "memory": {
                "initialized": memory_store is not None,
                "entries": (
                    len(memory_items)
                    if isinstance(memory_items, dict)
                    else None
                ),
                "storage": "local JSON",
            },
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Dashboard status could not be collected.",
        )


# =============================================
# AUTHENTICATED READ-ONLY ECO-AI SNAPSHOT
# =============================================

@app.get("/api/eco-ai/snapshot")
def eco_ai_snapshot(request: Request):
    authenticated_user_id(request)

    try:
        return collect_eco_snapshot()
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Eco-AI snapshot could not be collected.",
        )


@app.post("/api/eco-ai/history/capture")
def eco_ai_capture_history(request: Request):
    user_id = authenticated_user_id(request)

    try:
        snapshot = collect_eco_snapshot()
        save_eco_ai_snapshot(user_id, snapshot)
        return snapshot
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Eco-AI history capture could not be completed.",
        )


@app.get("/api/eco-ai/history")
def eco_ai_get_history(request: Request, limit: int = 100):
    user_id = authenticated_user_id(request)

    try:
        records = list_eco_ai_snapshots(user_id, limit=limit)
        return {"records": records}
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid Eco-AI history limit.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Eco-AI history could not be retrieved.",
        )


# =============================================
# SELF-DEVELOPMENT V2 & KNOWLEDGE PROMOTION
# =============================================

class SelfDevInspectRequest(BaseModel):
    max_files: int = Field(default=1000, ge=1, le=5000)


class SelfDevProposedChange(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    content: str


class SelfDevPlanRequest(BaseModel):
    request: str = Field(min_length=1, max_length=2000)
    target_files: list[str] = Field(default_factory=list)
    proposed_changes: list[SelfDevProposedChange] = Field(default_factory=list)
    expires_in_seconds: int = Field(default=900, ge=1, le=2592000)


class SelfDevFingerprintRequest(BaseModel):
    expected_fingerprint: str = Field(min_length=64, max_length=64)


class SelfDevChangeSetActionRequest(BaseModel):
    change_set: dict


class SelfDevRollbackRequest(BaseModel):
    expected_fingerprint: str | None = Field(default=None, min_length=64, max_length=64)


class KnowledgeApproveRequest(BaseModel):
    topic_name: str | None = Field(default=None, max_length=300)
    description: str | None = Field(default=None, max_length=4000)
    agent_id: AgentId = "main_chat"
    store_in_knowledge_memory: bool = True


class KnowledgeRejectRequest(BaseModel):
    reason: str = Field(default="", max_length=1000)


class SelfDevVoiceStartRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=2000)
    max_files: int = Field(default=1000, ge=1, le=5000)


@app.post("/api/self-development/inspect")
def self_dev_inspect(request: Request, payload: SelfDevInspectRequest | None = None):
    authenticated_user_id(request)
    max_files = payload.max_files if payload is not None else 1000
    result = jarvis_orchestrator.inspect_self_development_project(max_files=max_files)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message", "Inspection failed."))
    return result


@app.post("/api/self-development/plan")
def self_dev_plan(request: Request, payload: SelfDevPlanRequest):
    user_id = authenticated_user_id(request)
    targets = list(payload.target_files or [])
    if not targets and payload.proposed_changes:
        targets = [item.path for item in payload.proposed_changes]

    plan_resp = jarvis_orchestrator.prepare_self_development_plan(
        request=payload.request,
        target_files=targets,
    )
    if plan_resp.get("status") == "blocked":
        return JSONResponse(status_code=403, content=plan_resp)
    if plan_resp.get("status") == "error":
        raise HTTPException(status_code=400, detail=plan_resp.get("message", "Plan failed."))

    change_set = None
    approval_id = None
    if payload.proposed_changes:
        try:
            changes_list = [
                {"path": item.path, "content": item.content}
                for item in payload.proposed_changes
            ]
            change_set = sd_change_set_manager.prepare_change_set(changes_list)
            summary = {
                "request": payload.request.strip(),
                "file_count": change_set["file_count"],
                "paths": [c["path"] for c in change_set["changes"]],
                "operations": {c["path"]: c["operation"] for c in change_set["changes"]},
            }
            approval_id = create_sd_approval(
                user_id,
                change_set["change_set_sha256"],
                expires_in_seconds=payload.expires_in_seconds,
                summary=summary,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    return {
        "status": "plan_ready",
        "plan": plan_resp.get("data"),
        "change_set": change_set,
        "approval_id": approval_id,
    }


@app.post("/api/self-development/voice-start")
def self_dev_voice_start(
    request: Request,
    payload: SelfDevVoiceStartRequest,
):
    """Automatically start a read-only self-development inspect & plan cycle via JARVIS."""
    authenticated_user_id(request)
    instruction = payload.instruction.strip()
    if not instruction:
        raise HTTPException(status_code=422, detail="Voice instruction cannot be empty.")

    res = jarvis_orchestrator.run_self_development_from_instruction(
        instruction,
        max_files=payload.max_files,
    )
    if res.get("status") == "blocked":
        data = res.get("data") or {}
        return JSONResponse(
            status_code=403,
            content={
                "status": "blocked",
                "route": "self_development",
                "message": res.get("message"),
                "data": data,
                "spoken_summary": res.get("message"),
            },
        )
    if res.get("status") == "error":
        raise HTTPException(
            status_code=400,
            detail=res.get("message", "Voice self-development start failed."),
        )

    data = res.get("data") or {}
    return {
        "status": "started",
        "auto_started": True,
        "voice_instruction": data.get("voice_instruction", instruction),
        "matched_targets": data.get("matched_targets", []),
        "inspection": data.get("inspection"),
        "plan": data.get("plan"),
        "spoken_summary": data.get("spoken_summary", res.get("message")),
    }


@app.get("/api/self-development/approvals")
def self_dev_list_approvals(
    request: Request,
    status: str | None = None,
    limit: int = 50,
):
    user_id = authenticated_user_id(request)
    try:
        approvals = list_sd_approvals(user_id, status=status, limit=limit)
        backups = sd_backup_manager.list_backup_records(user_id, limit=limit)
        return {"approvals": approvals, "backups": backups}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/self-development/approvals/{approval_id}")
def self_dev_get_approval_detail(request: Request, approval_id: str):
    user_id = authenticated_user_id(request)
    try:
        record = get_sd_approval(user_id, approval_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if record is None:
        raise HTTPException(status_code=404, detail="Self-development approval not found.")

    events = get_sd_approval_events(user_id, approval_id)
    rollback_status = None
    try:
        rollback_status = sd_backup_manager.prepare_rollback(
            user_id,
            approval_id,
            expected_fingerprint=record["change_set_fingerprint"],
        )
    except (ValueError, PermissionError, FileNotFoundError):
        rollback_status = None

    return {
        "approval": record,
        "events": events,
        "rollback_status": rollback_status,
    }


@app.post("/api/self-development/approvals/{approval_id}/approve")
def self_dev_approve(
    request: Request,
    approval_id: str,
    payload: SelfDevFingerprintRequest,
):
    user_id = authenticated_user_id(request)
    try:
        ok = approve_sd_approval(user_id, approval_id, payload.expected_fingerprint)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not ok:
        raise HTTPException(
            status_code=409,
            detail="Approval cannot be approved (expired, mismatched fingerprint, or not pending).",
        )
    return {"ok": True, "approval": get_sd_approval(user_id, approval_id)}


@app.post("/api/self-development/approvals/{approval_id}/reject")
def self_dev_reject(
    request: Request,
    approval_id: str,
    payload: SelfDevFingerprintRequest,
):
    user_id = authenticated_user_id(request)
    try:
        ok = reject_sd_approval(user_id, approval_id, payload.expected_fingerprint)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not ok:
        raise HTTPException(
            status_code=409,
            detail="Approval cannot be rejected (expired, mismatched fingerprint, or not pending).",
        )
    return {"ok": True, "approval": get_sd_approval(user_id, approval_id)}


@app.post("/api/self-development/approvals/{approval_id}/backup")
def self_dev_create_backup(
    request: Request,
    approval_id: str,
    payload: SelfDevChangeSetActionRequest,
):
    user_id = authenticated_user_id(request)
    try:
        result = sd_backup_manager.create_verified_backup(
            user_id,
            approval_id,
            payload.change_set,
        )
        return result
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except (ValueError, FileExistsError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/self-development/approvals/{approval_id}/execute")
def self_dev_execute(
    request: Request,
    approval_id: str,
    payload: SelfDevChangeSetActionRequest,
):
    user_id = authenticated_user_id(request)
    try:
        return sd_executor.execute_change_set(
            user_id,
            approval_id,
            payload.change_set,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/self-development/approvals/{approval_id}/rollback")
def self_dev_rollback(
    request: Request,
    approval_id: str,
    payload: SelfDevRollbackRequest | None = None,
):
    user_id = authenticated_user_id(request)
    expected_fp = payload.expected_fingerprint if payload is not None else None
    try:
        return sd_executor.rollback_change_set(
            user_id,
            approval_id,
            expected_fingerprint=expected_fp,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/learning/unknown-questions")
def learning_list_unknown_questions(
    request: Request,
    status: str | None = None,
    include_legacy: bool = False,
):
    authenticated_user_id(request)
    items = sd_knowledge_promotion.list_candidates(
        status=status,
        include_legacy=include_legacy,
    )
    return {"questions": items}


@app.post("/api/learning/unknown-questions/{question_id}/approve")
def learning_approve_unknown_question(
    request: Request,
    question_id: int,
    payload: KnowledgeApproveRequest,
):
    user_id = authenticated_user_id(request)
    try:
        return sd_knowledge_promotion.approve_and_promote(
            question_id,
            owner_id=user_id,
            agent_id=payload.agent_id,
            topic_name=payload.topic_name,
            description=payload.description,
            store_in_knowledge_memory=payload.store_in_knowledge_memory,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/learning/unknown-questions/{question_id}/reject")
def learning_reject_unknown_question(
    request: Request,
    question_id: int,
    payload: KnowledgeRejectRequest | None = None,
):
    user_id = authenticated_user_id(request)
    reason = payload.reason if payload is not None else ""
    try:
        item = sd_knowledge_promotion.reject_candidate(
            question_id,
            owner_id=user_id,
            reason=reason,
        )
        return {"ok": True, "question": item}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/learning/knowledge-graph")
def learning_knowledge_graph(request: Request):
    authenticated_user_id(request)
    graph = personal_ai.rag_graph.graph
    return {
        "nodes": graph.graph.get("nodes", []),
        "relationships": graph.graph.get("relationships", []),
    }


@app.get("/api/learning/self-improvement/summary")
def learning_self_improvement_summary(request: Request):
    authenticated_user_id(request)
    return {
        "performance": sd_self_improvement.analyze_performance(),
        "failures": sd_self_improvement.identify_failures(),
        "suggestions": sd_self_improvement.suggest_improvements(),
        "history": sd_self_improvement.get_history(),
    }


# =============================================
# OLLAMA LOCAL LLM STATUS & CONFIG
# =============================================

@app.get("/api/llm/ollama/status")
def llm_ollama_status(refresh: bool = False):
    status = personal_ai.ollama_status(force_refresh=bool(refresh))
    status["local_model"] = getattr(personal_ai.inference, "version_name", None) or "StarV Local"
    return status


@app.post("/api/llm/ollama/config")
def llm_ollama_config(payload: OllamaConfigRequest, request: Request):
    authenticated_user_id(request)
    host_val = payload.host
    if host_val is not None:
        from urllib.parse import urlparse

        cleaned_host = host_val.strip()
        if cleaned_host and not cleaned_host.startswith(("http://", "https://")):
            cleaned_host = f"http://{cleaned_host}"
        if cleaned_host:
            parsed = urlparse(cleaned_host)
            if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise HTTPException(
                    status_code=422,
                    detail="Ollama host must point to localhost or 127.0.0.1.",
                )
        host_val = cleaned_host or None
    status = personal_ai.configure_ollama(
        enabled=payload.enabled,
        model=payload.model,
        host=host_val,
    )
    status["local_model"] = getattr(personal_ai.inference, "version_name", None) or "StarV Local"
    return status


# =============================================
# REAL-TIME ONLINE DATA STATUS & PERMISSION
# =============================================

@app.get("/api/realtime/status")
def realtime_status(refresh: bool = False):
    return personal_ai.realtime_status(force_refresh=bool(refresh))


@app.post("/api/realtime/permission")
def realtime_permission_update(payload: SecuritySettingUpdate, request: Request):
    authenticated_user_id(request)
    if payload.enabled:
        personal_ai.permissions.allow("Web Research")
    else:
        personal_ai.permissions.deny("Web Research")
    return personal_ai.realtime_status(force_refresh=True)


# =============================================
# AUTOMATION, MAPS, RESEARCH & VISION SUITE
# =============================================

@app.get("/api/capabilities/suite")
def capabilities_suite_status():
    return personal_ai.capabilities_suite_status()


@app.get("/api/background/status")
def background_supervisor_status():
    return background_supervisor.get_status()


@app.post("/api/background/run-now")
def background_supervisor_run_now(request: Request):
    authenticated_user_id(request)
    return background_supervisor.run_cycle_now(refresh_external=True, trigger="manual_api")


_ALLOWED_SUPABASE_TABLES = frozenset({
    "starv_knowledge",
    "starv_live_telemetry",
    "starv_research_runs",
})


@app.post("/api/supabase/auth")
def supabase_sign_in(payload: SupabaseAuthRequest, request: Request):
    authenticated_user_id(request)
    try:
        personal_ai.supabase.sign_in_with_password(
            payload.email,
            payload.password.get_secret_value(),
        )
        return {"ok": True, "supabase_status": personal_ai.supabase.status()}
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Supabase sign-in failed: {type(exc).__name__}")


@app.post("/api/supabase/signup")
def supabase_sign_up(payload: SupabaseAuthRequest, request: Request):
    authenticated_user_id(request)
    try:
        res = personal_ai.supabase.sign_up_with_password(
            payload.email,
            payload.password.get_secret_value(),
        )
        status = personal_ai.supabase.status()
        return {
            "ok": True,
            "supabase_status": status,
            "email_confirmation_required": not bool(res.get("access_token")),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Supabase registration failed: {type(exc).__name__}")


@app.post("/api/supabase/signout")
def supabase_sign_out(request: Request):
    authenticated_user_id(request)
    personal_ai.supabase.sign_out()
    return {"ok": True, "supabase_status": personal_ai.supabase.status()}


@app.get("/api/supabase/records")
def supabase_select_records(
    request: Request,
    table: str = "starv_knowledge",
    limit: int = 20,
):
    authenticated_user_id(request)
    clean_table = table.strip()
    if clean_table not in _ALLOWED_SUPABASE_TABLES:
        raise HTTPException(status_code=422, detail="Unsupported Supabase table.")
    try:
        rows = personal_ai.supabase.select(clean_table, limit=max(1, min(100, int(limit))))
        return {"table": clean_table, "rows": rows, "supabase_status": personal_ai.supabase.status()}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Supabase query failed: {type(exc).__name__}")


@app.get("/api/maps/query")
def maps_query(
    q: str = "",
    origin: str | None = None,
    destination: str | None = None,
):
    if not personal_ai.permissions.is_allowed("Web Research"):
        raise HTTPException(status_code=403, detail="Web Research permission is disabled.")
    res = personal_ai.maps.query(q, origin=origin, destination=destination)
    if res is None:
        raise HTTPException(status_code=404, detail="No map or route result found.")
    return {
        "query": res.query,
        "mode": res.mode,
        "summary": res.summary,
        "google_maps_url": res.google_maps_url,
        "coordinates": res.coordinates,
        "distance_km": res.distance_km,
        "duration_min": res.duration_min,
        "provider": res.provider,
    }


@app.post("/api/research/claude")
def research_claude_style(payload: ClaudeResearchRequest, request: Request):
    authenticated_user_id(request)
    from integrations.supabase_langchain import StarVResearchChain

    chain = StarVResearchChain(
        supabase=personal_ai.supabase,
        research_fn=personal_ai.claude_research.research,
    )
    return chain.invoke(payload.query, sync_to_supabase=bool(payload.sync_to_supabase))


@app.get("/api/screen/observe")
def screen_observe(request: Request, run_ocr: bool = True):
    authenticated_user_id(request)
    try:
        obs = personal_ai.screen_observer.observe(run_ocr=bool(run_ocr))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    return {
        "width": obs.width,
        "height": obs.height,
        "capture_backend": obs.capture_backend,
        "vision_backend": obs.vision_backend,
        "ocr_backend": obs.ocr_backend,
        "active_window": obs.active_window,
        "mean_brightness": obs.mean_brightness,
        "edge_density": obs.edge_density,
        "regions_count": len(obs.detected_regions),
        "extracted_text": obs.extracted_text[:1000],
        "observed_at": obs.observed_at,
    }


# HEALTH CHECK
# =============================================

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "Personal-AI",
    }



# =============================================
# UNIVERSAL LIVE PROGRESS STREAM
# =============================================

def _progress_owner_key(request: Request) -> str:
    """Resolve progress ownership from the authenticated or guest session."""
    user = request.session.get("user")

    if isinstance(user, dict) and user.get("id") is not None:
        try:
            return f"user:{int(user['id'])}"
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=401,
                detail="Invalid authenticated session.",
            )

    guest_id = request.session.get("progress_guest_id")

    if not isinstance(guest_id, str) or len(guest_id) < 32:
        guest_id = secrets.token_urlsafe(32)
        request.session["progress_guest_id"] = guest_id

    return f"guest:{guest_id}"


@app.get("/api/progress")
async def progress_stream(request: Request):
    """Open a session-owned SSE stream and announce its request ID."""
    owner = _progress_owner_key(request)

    try:
        request_id = progress_hub.create(owner)
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="The progress service is currently busy.",
        )

    events = progress_hub.get_queue(request_id, owner)

    if events is None:
        progress_hub.discard(request_id, owner)
        raise HTTPException(
            status_code=503,
            detail="Could not initialize the progress stream.",
        )

    async def event_stream():
        try:
            ready_payload = json.dumps(
                {"request_id": request_id},
                separators=(",", ":"),
            )
            yield f"event: ready\ndata: {ready_payload}\n\n"

            while True:
                if await request.is_disconnected():
                    break

                try:
                    event = await asyncio.to_thread(
                        events.get,
                        True,
                        15,
                    )
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue

                event_type = event.get("type", "progress")
                payload = json.dumps(
                    event,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )

                yield f"event: {event_type}\ndata: {payload}\n\n"

                if event_type == "finished":
                    break
        finally:
            # Disconnecting the browser cleans up the stream only.
            # It does not cancel the underlying task.
            progress_hub.discard(request_id, owner)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================
# NORMAL PERSONAL-AI CHAT
# =============================================

@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest, raw_request: Request):
    question = request.message.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    try:
        conversation_context = ConversationContext(max_turns=3)

        history = [
            {"role": item.role, "content": item.content}
            for item in request.history
        ]

        memory_context = None
        session_user = raw_request.session.get("user") if hasattr(raw_request, "session") else None
        if isinstance(session_user, dict) and session_user.get("id"):
            try:
                owner_id = int(session_user["id"])
                answer_kwargs = jarvis_orchestrator._build_answer_kwargs(
                    question,
                    recent_history=history,
                    conversation_context=conversation_context,
                    owner_id=owner_id,
                    agent_id=request.agent_id,
                )
                memory_context = answer_kwargs.get("memory_context")
            except (TypeError, ValueError):
                memory_context = None

        answer = personal_ai.answer(
            question,
            recent_history=history,
            conversation_context=conversation_context,
            memory_context=memory_context,
        )

        return ChatResponse(answer=str(answer))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Personal-AI could not process this message.",
        )


# =============================================
# MULTI-DEVICE CONTROLLER TASK EXECUTION
# =============================================

@app.post("/api/execute")
def execute_task(request_data: ChatRequest, request: Request):
    question = request_data.message.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Task message cannot be empty.",
        )

    user_id = authenticated_user_id(request)

    try:
        conversation_context = ConversationContext(max_turns=3)

        history = [
            {"role": item.role, "content": item.content}
            for item in request_data.history
        ]

        result = jarvis_orchestrator.prepare_request(
            question,
            recent_history=history,
            conversation_context=conversation_context,
            agent_id=request_data.agent_id,
            owner_id=user_id,
        )

        if not isinstance(result, dict):
            raise HTTPException(
                status_code=500,
                detail="The orchestrator returned an invalid response.",
            )

        if result.get("route") != "action":
            return result

        if result.get("status") != "pending_approval":
            return result

        data = result.get("data")
        plan = data.get("plan") if isinstance(data, dict) else None

        if not isinstance(plan, list) or not plan:
            raise HTTPException(
                status_code=500,
                detail="The orchestrator returned an invalid action plan.",
            )

        approval_id = create_task_approval(
            user_id,
            question,
            plan,
            agent_id=request_data.agent_id,
            conversation_id=request_data.conversation_id,
        )

        return {
            "status": "pending_approval",
            "route": "action",
            "message": "Your action plan is saved and waiting for approval.",
            "data": {
                "approval_id": approval_id,
                "task_description": question,
                "plan": plan,
                "approval_status": "pending",
            },
        }

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Personal-AI could not prepare this task safely.",
        )


# =============================================
# BUILT WEB UI STATIC BUNDLE (DESKTOP & ANDROID)
# =============================================

_WEB_DIST_DIR = PROJECT_ROOT / "web-ui" / "dist"
_WEB_ASSETS_DIR = _WEB_DIST_DIR / "assets"
if _WEB_ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_WEB_ASSETS_DIR)), name="web_ui_assets")


@app.get("/", include_in_schema=False)
def serve_web_ui_index():
    index_file = _WEB_DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {"status": "ok", "service": "StarV API"}



