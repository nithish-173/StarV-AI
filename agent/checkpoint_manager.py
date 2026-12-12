import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class CheckpointManager:
    TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
    SCHEMA_VERSION = 3
    FAILURE_MARKER_SCHEMA_VERSION = 1
    FAILURE_MARKER_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


    MANIFEST_SCHEMA_VERSION = 1

    MANIFEST_STATUSES = frozenset({
        "PENDING",
        "IN_PROGRESS",
        "ACTION_COMPLETED",
        "VERIFIED",
        "FAILED",
        "UNCONFIRMED",
        "NEEDS_RECONCILIATION",
        "BLOCKED",
        "SKIPPED",
    })

    MANIFEST_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")

    def __init__(self, checkpoint_dir=None):
        if checkpoint_dir is None:
            checkpoint_dir = (
                Path(__file__).resolve().parent.parent
                / "logs" / "checkpoints"
            )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _task_lock(self, path):
        """Serialize checkpoint access across threads and processes."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(path.suffix + ".lock")

        with open(lock_path, "a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _valid_owner_id(owner_id):
        return (
            isinstance(owner_id, int)
            and not isinstance(owner_id, bool)
            and owner_id > 0
        )

    @staticmethod
    def _valid_agent_id(agent_id):
        return (
            isinstance(agent_id, str)
            and bool(agent_id.strip())
            and len(agent_id.strip()) <= 128
        )

    @classmethod
    def _require_identity(cls, owner_id, agent_id):
        if not cls._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")

        if not cls._valid_agent_id(agent_id):
            raise ValueError("A valid agent_id is required.")

        return agent_id.strip()

    def _path(self, task_id, owner_id, agent_id):
        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        if (
            not isinstance(task_id, str)
            or not self.TASK_ID_PATTERN.fullmatch(task_id)
        ):
            raise ValueError("Invalid checkpoint task_id.")

        agent_hash = hashlib.sha256(
            normalized_agent_id.encode("utf-8")
        ).hexdigest()

        return (
            self.checkpoint_dir
            / f"owner_{owner_id}"
            / f"agent_{agent_hash}"
            / f"{task_id}.json"
        )

    @staticmethod
    def _fingerprint(value):
        canonical = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _failure_marker_path(checkpoint_path):
        return checkpoint_path.with_name(
            checkpoint_path.stem + ".failure.json"
        )

    @classmethod
    def _validate_failure_marker(
        cls, marker, *, task_id, owner_id, agent_id
    ):
        required = {
            "schema_version",
            "task_id",
            "owner_id",
            "agent_id",
            "failed_checkpoint_revision",
            "checkpoint_fingerprint",
            "failure_stage",
            "failure_type",
            "failure_message",
            "created_at",
            "integrity_sha256",
        }
        if not isinstance(marker, dict) or set(marker) != required:
            return False, "Failure marker fields are invalid."

        if marker.get("schema_version") != cls.FAILURE_MARKER_SCHEMA_VERSION:
            return False, "Unsupported failure marker schema."

        if marker.get("task_id") != task_id:
            return False, "Failure marker task identity mismatch."
        if (
            not cls._valid_owner_id(marker.get("owner_id"))
            or marker.get("owner_id") != owner_id
        ):
            return False, "Failure marker owner identity mismatch."
        if (
            not cls._valid_agent_id(marker.get("agent_id"))
            or marker.get("agent_id").strip() != agent_id.strip()
        ):
            return False, "Failure marker agent identity mismatch."

        revision = marker.get("failed_checkpoint_revision")
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision < 0
        ):
            return False, "Failure marker checkpoint revision is invalid."

        fingerprint = marker.get("checkpoint_fingerprint")
        if (
            not isinstance(fingerprint, str)
            or not cls.FAILURE_MARKER_HASH_PATTERN.fullmatch(fingerprint)
        ):
            return False, "Failure marker checkpoint fingerprint is invalid."

        for field, limit in (
            ("failure_stage", 128),
            ("failure_type", 256),
            ("failure_message", 4096),
        ):
            value = marker.get(field)
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > limit
            ):
                return False, f"Failure marker {field} is invalid."

        timestamp = marker.get("created_at")
        if not isinstance(timestamp, str) or not timestamp.strip():
            return False, "Failure marker timestamp is invalid."
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            return False, "Failure marker timestamp is invalid."
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return False, "Failure marker timestamp lacks timezone information."

        integrity = marker.get("integrity_sha256")
        if (
            not isinstance(integrity, str)
            or not cls.FAILURE_MARKER_HASH_PATTERN.fullmatch(integrity)
        ):
            return False, "Failure marker integrity hash is invalid."

        content = {
            key: value for key, value in marker.items()
            if key != "integrity_sha256"
        }
        if cls._fingerprint(content) != integrity:
            return False, "Failure marker integrity checksum mismatch."

        return True, "Failure marker schema valid."

    def _load_failure_marker_unlocked(
        self, task_id, *, owner_id, agent_id
    ):
        checkpoint_path = self._path(task_id, owner_id, agent_id)
        marker_path = self._failure_marker_path(checkpoint_path)
        if not marker_path.exists():
            return None

        try:
            with marker_path.open("r", encoding="utf-8") as file:
                marker = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Failure marker is corrupt or unreadable; task is blocked."
            ) from exc

        valid, reason = self._validate_failure_marker(
            marker,
            task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )
        if not valid:
            raise ValueError(
                "Failure marker validation failed; task is blocked: " + reason
            )
        return marker

    def _assert_no_failure_marker_unlocked(
        self, task_id, *, owner_id, agent_id
    ):
        marker = self._load_failure_marker_unlocked(
            task_id, owner_id=owner_id, agent_id=agent_id
        )
        if marker is not None:
            raise RuntimeError(
                "Task is blocked by a durable failure marker. "
                "Manual reconciliation is required."
            )

    def _create_failure_marker_unlocked(
        self,
        task_id,
        *,
        owner_id,
        agent_id,
        failed_checkpoint_revision,
        checkpoint_fingerprint,
        failure_stage,
        failure_type,
        failure_message,
    ):
        normalized_agent_id = self._require_identity(owner_id, agent_id)
        checkpoint_path = self._path(
            task_id, owner_id, normalized_agent_id
        )
        marker_path = self._failure_marker_path(checkpoint_path)

        if (
            not isinstance(failed_checkpoint_revision, int)
            or isinstance(failed_checkpoint_revision, bool)
            or failed_checkpoint_revision < 0
        ):
            raise ValueError("Invalid failed checkpoint revision.")

        marker = {
            "schema_version": self.FAILURE_MARKER_SCHEMA_VERSION,
            "task_id": task_id,
            "owner_id": owner_id,
            "agent_id": normalized_agent_id,
            "failed_checkpoint_revision": failed_checkpoint_revision,
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "failure_stage": failure_stage,
            "failure_type": failure_type,
            "failure_message": failure_message,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        marker["integrity_sha256"] = self._fingerprint(marker)

        valid, reason = self._validate_failure_marker(
            marker,
            task_id=task_id,
            owner_id=owner_id,
            agent_id=normalized_agent_id,
        )
        if not valid:
            raise ValueError("Cannot create invalid failure marker: " + reason)

        marker_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(
                marker,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )

        descriptor = os.open(
            str(marker_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as file:
            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())

        return marker

    def load_failure_marker(self, task_id, *, owner_id, agent_id):
        checkpoint_path = self._path(task_id, owner_id, agent_id)
        with self._task_lock(checkpoint_path):
            return self._load_failure_marker_unlocked(
                task_id, owner_id=owner_id, agent_id=agent_id
            )


    def create_failure_marker(
        self,
        task_id,
        *,
        owner_id,
        agent_id,
        expected_revision,
        failure_stage,
        failure_type,
        failure_message,
    ):
        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 0
        ):
            raise ValueError("A valid expected checkpoint revision is required.")

        failure_fields = (
            ("failure_stage", failure_stage, 128),
            ("failure_type", failure_type, 256),
            ("failure_message", failure_message, 4096),
        )

        for field_name, value, maximum_length in failure_fields:
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > maximum_length
            ):
                raise ValueError(
                    f"Invalid {field_name} for failure marker."
                )

        checkpoint_path = self._path(
            task_id, owner_id, normalized_agent_id
        )

        with self._task_lock(checkpoint_path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            checkpoint = self._load_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            if checkpoint is None:
                raise RuntimeError(
                    "Cannot create failure marker without a valid durable checkpoint."
                )

            actual_revision = checkpoint.get("revision")

            if actual_revision != expected_revision:
                raise RuntimeError(
                    "Failure marker checkpoint revision conflict: "
                    f"expected {expected_revision}, found {actual_revision}."
                )

            checkpoint_fingerprint = self._fingerprint(checkpoint)

            return self._create_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
                failed_checkpoint_revision=actual_revision,
                checkpoint_fingerprint=checkpoint_fingerprint,
                failure_stage=failure_stage,
                failure_type=failure_type,
                failure_message=failure_message,
            )
    @staticmethod
    def _is_json_serializable(value):
        try:
            json.dumps(value, ensure_ascii=False)
            return True
        except (TypeError, ValueError, OverflowError):
            return False

    @classmethod
    def validate_checkpoint(
        cls,
        checkpoint,
        expected_task_id=None,
        owner_id=None,
        agent_id=None,
    ):
        if not isinstance(checkpoint, dict):
            return False, "Checkpoint root must be an object."

        if checkpoint.get("schema_version") != cls.SCHEMA_VERSION:
            return False, "Unsupported or legacy checkpoint schema."

        revision = checkpoint.get("revision", 0)
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision < 0
        ):
            return False, "Invalid checkpoint revision."

        if not cls._valid_owner_id(owner_id):
            return False, "A valid owner_id is required."

        if not cls._valid_agent_id(agent_id):
            return False, "A valid agent_id is required."

        normalized_agent_id = agent_id.strip()

        task_id = checkpoint.get("task_id")

        if (
            not isinstance(task_id, str)
            or not cls.TASK_ID_PATTERN.fullmatch(task_id)
        ):
            return False, "Invalid checkpoint task_id."

        if expected_task_id is not None and task_id != expected_task_id:
            return False, "Checkpoint task_id does not match."

        stored_owner_id = checkpoint.get("owner_id")
        if not cls._valid_owner_id(stored_owner_id):
            return False, "Checkpoint owner_id is invalid."
        if stored_owner_id != owner_id:
            return False, "Checkpoint owner does not match."

        if checkpoint.get("agent_id") != normalized_agent_id:
            return False, "Checkpoint agent does not match."

        if not isinstance(checkpoint.get("request"), str):
            return False, "Checkpoint request must be a string."

        if not isinstance(checkpoint.get("stage"), str):
            return False, "Checkpoint stage must be a string."

        if not isinstance(checkpoint.get("completed_steps"), list):
            return False, "completed_steps must be a list."

        if not isinstance(checkpoint.get("pending_steps"), list):
            return False, "pending_steps must be a list."

        if not cls._is_json_serializable(checkpoint):
            return False, "Checkpoint contains non-JSON data."

        expected_request_hash = cls._fingerprint(
            checkpoint["request"]
        )

        if checkpoint.get("request_fingerprint") != expected_request_hash:
            return False, "Request fingerprint mismatch."

        plan = checkpoint.get("plan")

        if plan is not None:
            if not isinstance(plan, list):
                return False, "Resumable plan must be a list."

            if not all(isinstance(step, dict) for step in plan):
                return False, "Every plan step must be an object."

            if checkpoint.get("plan_fingerprint") != cls._fingerprint(plan):
                return False, "Plan fingerprint mismatch."

            # Strict partition checks apply to revisioned M3C checkpoints.
            # Legacy schema-V3 files without a revision retain their original
            # validation behavior and remain readable/updatable.
            if "revision" in checkpoint:
                plan_ids = [
                    str(step.get("step", index))
                    for index, step in enumerate(plan, start=1)
                ]
                if len(plan_ids) != len(set(plan_ids)):
                    return False, "Plan contains duplicate step identifiers."

                completed = checkpoint.get("completed_steps")
                pending = checkpoint.get("pending_steps")
                if not all(isinstance(item, str) for item in completed + pending):
                    return False, "Checkpoint step identifiers must be strings."
                if len(completed) != len(set(completed)):
                    return False, "completed_steps contains duplicates."
                if len(pending) != len(set(pending)):
                    return False, "pending_steps contains duplicates."
                if set(completed).intersection(pending):
                    return False, "Completed and pending steps overlap."
                if set(completed).union(pending) != set(plan_ids):
                    return False, "Completed/pending steps do not match the plan."

        return True, "Checkpoint schema valid."

    def save(
        self,
        task_id,
        request,
        stage,
        completed_steps=None,
        pending_steps=None,
        plan=None,
        execution_state=None,
        create_only=False,
        *,
        owner_id,
        agent_id,
        expected_revision=None,
    ):
        path = self._path(task_id, owner_id, agent_id)
        with self._task_lock(path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
            return self._save_unlocked(
                task_id,
                request,
                stage,
                completed_steps=completed_steps,
                pending_steps=pending_steps,
                plan=plan,
                execution_state=execution_state,
                create_only=create_only,
                owner_id=owner_id,
                agent_id=agent_id,
                expected_revision=expected_revision,
            )

    def _save_unlocked(
        self,
        task_id,
        request,
        stage,
        completed_steps=None,
        pending_steps=None,
        plan=None,
        execution_state=None,
        create_only=False,
        *,
        owner_id,
        agent_id,
        expected_revision=None,
    ):
        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        path = self._path(
            task_id, owner_id, normalized_agent_id
        )

        if not isinstance(request, str):
            raise ValueError("Checkpoint request must be a string.")

        if not isinstance(stage, str):
            raise ValueError("Checkpoint stage must be a string.")

        if not isinstance(create_only, bool):
            raise ValueError("create_only must be a boolean.")

        if expected_revision is not None and (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a non-negative integer.")

        completed_steps = (
            [] if completed_steps is None else completed_steps
        )
        pending_steps = (
            [] if pending_steps is None else pending_steps
        )

        if not isinstance(completed_steps, list):
            raise ValueError("completed_steps must be a list.")

        if not isinstance(pending_steps, list):
            raise ValueError("pending_steps must be a list.")

        current_revision = 0
        if path.exists():
            if create_only:
                raise FileExistsError(
                    "A checkpoint already exists for this task."
                )
            try:
                with open(path, "r", encoding="utf-8") as existing_file:
                    existing_checkpoint = json.load(existing_file)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "Existing checkpoint is unreadable; refusing to overwrite it."
                ) from exc

            valid_existing, reason = self.validate_checkpoint(
                existing_checkpoint,
                expected_task_id=task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )
            if not valid_existing:
                raise ValueError(
                    "Existing checkpoint is invalid; refusing to overwrite it: "
                    + reason
                )

            current_revision = existing_checkpoint.get("revision", 0)

        elif expected_revision is not None:
            raise RuntimeError(
                "Checkpoint revision conflict: expected an existing checkpoint."
            )

        if expected_revision is not None and expected_revision != current_revision:
            raise RuntimeError(
                "Checkpoint revision conflict: expected "
                f"{expected_revision}, found {current_revision}."
            )

        checkpoint = {
            "schema_version": self.SCHEMA_VERSION,
            "revision": current_revision + 1,
            "task_id": task_id,
            "owner_id": owner_id,
            "agent_id": normalized_agent_id,
            "request": request,
            "request_fingerprint": self._fingerprint(request),
            "stage": stage,
            "completed_steps": completed_steps,
            "pending_steps": pending_steps,
            "plan": plan,
            "plan_fingerprint": (
                self._fingerprint(plan) if plan is not None else None
            ),
            "execution_state": execution_state,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        valid, reason = self.validate_checkpoint(
            checkpoint,
            expected_task_id=task_id,
            owner_id=owner_id,
            agent_id=normalized_agent_id,
        )

        if not valid:
            raise ValueError(reason)

        if not self._is_json_serializable(checkpoint):
            raise ValueError(
                "Checkpoint contains non-JSON-serializable data."
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None

        try:
            for attempt in range(5):
                try:
                    file_descriptor, temp_name = tempfile.mkstemp(
                        prefix=f".{task_id}_",
                        suffix=".tmp",
                        dir=str(path.parent),
                    )

                    temp_path = Path(temp_name)

                    with os.fdopen(
                        file_descriptor, "w", encoding="utf-8"
                    ) as file:
                        json.dump(
                            checkpoint,
                            file,
                            indent=4,
                            ensure_ascii=False,
                        )
                        file.flush()
                        os.fsync(file.fileno())

                    if create_only:
                        os.link(temp_path, path)
                        temp_path.unlink()
                    else:
                        temp_path.replace(path)

                    temp_path = None
                    return checkpoint

                except PermissionError:
                    if temp_path is not None and temp_path.exists():
                        try:
                            temp_path.unlink()
                        except OSError:
                            pass

                    temp_path = None

                    if attempt == 4:
                        raise

                    time.sleep(0.2 * (attempt + 1))

        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def load(self, task_id, *, owner_id, agent_id):
        path = self._path(task_id, owner_id, agent_id)
        with self._task_lock(path):
            return self._load_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

    def _load_unlocked(self, task_id, *, owner_id, agent_id):
        path = self._path(task_id, owner_id, agent_id)

        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as file:
                checkpoint = json.load(file)

            valid, _reason = self.validate_checkpoint(
                checkpoint,
                expected_task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            return checkpoint if valid else None

        except (json.JSONDecodeError, OSError):
            return None

    def load_validated(self, task_id, *, owner_id, agent_id):
        return self.load(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

    def load_for_resume(
        self,
        task_id,
        request,
        plan,
        *,
        owner_id,
        agent_id,
    ):
        checkpoint_path = self._path(task_id, owner_id, agent_id)

        with self._task_lock(checkpoint_path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
            checkpoint = self._load_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

        if checkpoint is None:
            return None

        if not isinstance(request, str):
            return None

        if checkpoint["request"] != request:
            return None

        if not isinstance(plan, list):
            return None

        if checkpoint.get("plan_fingerprint") != self._fingerprint(plan):
            return None

        saved_plan = checkpoint.get("plan")

        if not isinstance(saved_plan, list):
            return None

        if saved_plan != plan:
            return None

        execution_state = checkpoint.get("execution_state")

        if not isinstance(execution_state, dict):
            return None

        if execution_state.get("plan") != saved_plan:
            return None

        results = execution_state.get("results")

        if not isinstance(results, list):
            return None

        plan_ids = []

        for index, step in enumerate(saved_plan, start=1):
            step_id = str(step.get("step", index))

            if not step_id or step_id in plan_ids:
                return None

            plan_ids.append(step_id)

        for result in results:
            if not isinstance(result, dict):
                return None

            step_id = result.get("step_id")

            if step_id not in plan_ids:
                return None

        return checkpoint



    # ---------------------------------------------------------
    # TASK MANIFEST V1
    # ---------------------------------------------------------

    def _manifest_path(self, task_id, owner_id, agent_id):
        checkpoint_path = self._path(
            task_id,
            owner_id,
            agent_id,
        )
        return checkpoint_path.with_name(
            f"{task_id}.manifest.json"
        )

    def _manifest_revision_path(
        self, task_id, owner_id, agent_id, revision
    ):
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision < 1
        ):
            raise ValueError("Invalid manifest revision.")

        checkpoint_path = self._path(task_id, owner_id, agent_id)
        return checkpoint_path.with_name(
            f"{task_id}.manifest.rev{revision:06d}.json"
        )

    def _persist_manifest_json_unlocked(
        self, path, manifest, *, immutable
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            manifest, indent=4, ensure_ascii=False
        ).encode("utf-8")

        if immutable and path.exists():
            if path.read_bytes() != payload:
                raise ValueError("Immutable revision content conflict.")
            return

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}_",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temp_path = Path(temp_name)

        try:
            with os.fdopen(fd, "wb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())

            if immutable:
                try:
                    os.link(temp_path, path)
                except FileExistsError:
                    if path.read_bytes() != payload:
                        raise ValueError("Immutable revision conflict.")
            else:
                temp_path.replace(path)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def _load_manifest_revision_unlocked(
        self,
        task_id,
        revision,
        *,
        owner_id,
        agent_id,
        expected_sha256=None,
    ):
        path = self._manifest_revision_path(
            task_id, owner_id, agent_id, revision
        )

        if not path.is_file():
            raise ValueError(
                f"Manifest revision {revision} is missing."
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Historical manifest is corrupt.") from exc

        valid, reason = self.validate_manifest(
            manifest,
            expected_task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if not valid:
            raise ValueError(
                "Historical manifest validation failed: " + str(reason)
            )

        if manifest.get("revision") != revision:
            raise ValueError("Historical revision mismatch.")

        # Legacy V1 snapshots have no history marker.
        if manifest.get("history_schema_version") not in (None, 1):
            raise ValueError("Unsupported manifest history version.")

        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or not self.MANIFEST_HASH_PATTERN.fullmatch(expected_sha256)
            ):
                raise ValueError("Invalid expected SHA-256.")

            if self._manifest_fingerprint(manifest) != expected_sha256:
                raise ValueError("Historical manifest SHA-256 mismatch.")

        return manifest

    def _manifest_fingerprint(self, manifest):
        return self._fingerprint(manifest)

    @classmethod
    def validate_manifest(
        cls,
        manifest,
        expected_task_id=None,
        owner_id=None,
        agent_id=None,
    ):
        if not isinstance(manifest, dict):
            return False, "Manifest root must be an object."

        if manifest.get("schema_version") != cls.MANIFEST_SCHEMA_VERSION:
            return False, "Unsupported manifest schema version."

        revision = manifest.get("revision")
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision < 1
        ):
            return False, "Invalid manifest revision."

        if not cls._valid_owner_id(owner_id):
            return False, "A valid owner_id is required."

        if not cls._valid_agent_id(agent_id):
            return False, "A valid agent_id is required."

        task_id = manifest.get("task_id")
        if (
            not isinstance(task_id, str)
            or not cls.TASK_ID_PATTERN.fullmatch(task_id)
        ):
            return False, "Invalid manifest task_id."

        if expected_task_id is not None and task_id != expected_task_id:
            return False, "Manifest task_id mismatch."

        if manifest.get("owner_id") != owner_id:
            return False, "Manifest owner identity mismatch."

        if manifest.get("agent_id") != agent_id.strip():
            return False, "Manifest agent identity mismatch."

        plan_fingerprint = manifest.get("plan_fingerprint")
        if (
            not isinstance(plan_fingerprint, str)
            or not cls.MANIFEST_HASH_PATTERN.fullmatch(plan_fingerprint)
        ):
            return False, "Invalid manifest plan fingerprint."

        steps = manifest.get("steps")
        if not isinstance(steps, dict):
            return False, "Manifest steps must be an object."

        for step_id, step in steps.items():
            if (
                not isinstance(step_id, str)
                or not step_id.strip()
                or len(step_id) > 128
            ):
                return False, "Invalid manifest step identifier."

            if not isinstance(step, dict):
                return False, "Manifest step must be an object."

            action = step.get("action")
            if (
                not isinstance(action, str)
                or not action.strip()
                or len(action) > 128
            ):
                return False, "Invalid manifest action."

            if not isinstance(step.get("resource"), dict):
                return False, "Manifest resource must be an object."

            if step.get("status") not in cls.MANIFEST_STATUSES:
                return False, "Invalid manifest step status."

            if not isinstance(step.get("pre_execution_evidence"), dict):
                return False, "Pre-execution evidence must be an object."

            post_evidence = step.get("post_execution_evidence")
            if post_evidence is not None and not isinstance(post_evidence, dict):
                return False, "Post-execution evidence must be an object or null."

        timestamp = manifest.get("updated_at")
        if not isinstance(timestamp, str) or not timestamp.strip():
            return False, "Invalid manifest timestamp."

        try:
            parsed = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )
        except ValueError:
            return False, "Manifest timestamp must be valid ISO-8601."

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return False, "Manifest timestamp must include timezone information."

        if not cls._is_json_serializable(manifest):
            return False, "Manifest contains non-JSON data."

        return True, "Manifest schema valid."

    def _load_task_manifest_unlocked(
        self, task_id, *, owner_id, agent_id
    ):
        path = self._manifest_path(task_id, owner_id, agent_id)

        if not path.exists():
            return None

        try:
            with path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Manifest corrupt or unreadable. Fail-closed recovery required."
            ) from exc

        valid, reason = self.validate_manifest(
            manifest,
            expected_task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if not valid:
            raise ValueError("Manifest validation failed: " + str(reason))

        history_version = manifest.get("history_schema_version")

        # Keep existing legacy manifest readable until its next save.
        if history_version is None:
            return manifest

        if history_version != 1:
            raise ValueError("Unsupported manifest history schema.")

        snapshot = self._load_manifest_revision_unlocked(
            task_id,
            manifest["revision"],
            owner_id=owner_id,
            agent_id=agent_id,
            expected_sha256=self._manifest_fingerprint(manifest),
        )

        if snapshot != manifest:
            raise ValueError(
                "Latest manifest differs from immutable revision."
            )

        return manifest

    def load_task_manifest(
        self,
        task_id,
        *,
        owner_id,
        agent_id,
        expected_revision=None,
        expected_sha256=None,
    ):
        checkpoint_path = self._path(
            task_id,
            owner_id,
            agent_id,
        )

        with self._task_lock(checkpoint_path):
            manifest = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

        if manifest is None:
            if expected_revision is not None or expected_sha256 is not None:
                raise ValueError(
                    "Referenced manifest is missing. Fail-closed recovery required."
                )
            return None

        if expected_revision is not None:
            if (
                not isinstance(expected_revision, int)
                or isinstance(expected_revision, bool)
                or manifest["revision"] != expected_revision
            ):
                raise ValueError("Manifest revision reference mismatch.")

        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or not self.MANIFEST_HASH_PATTERN.fullmatch(expected_sha256)
            ):
                raise ValueError("Invalid expected manifest SHA-256.")

            actual_hash = self._manifest_fingerprint(manifest)
            if actual_hash != expected_sha256:
                raise ValueError("Manifest SHA-256 reference mismatch.")

        return manifest

    def save_task_manifest(
        self,
        task_id,
        plan_fingerprint,
        steps,
        *,
        owner_id,
        agent_id,
        expected_revision,
    ):
        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 0
        ):
            raise ValueError(
                "expected_revision must be a non-negative integer."
            )

        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        if (
            not isinstance(plan_fingerprint, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(plan_fingerprint)
        ):
            raise ValueError("Invalid plan fingerprint.")

        if not isinstance(steps, dict):
            raise ValueError("Manifest steps must be a dictionary.")

        if not self._is_json_serializable(steps):
            raise ValueError("Manifest steps contain non-JSON data.")

        checkpoint_path = self._path(
            task_id, owner_id, normalized_agent_id
        )
        manifest_path = self._manifest_path(
            task_id, owner_id, normalized_agent_id
        )

        with self._task_lock(checkpoint_path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )
            existing = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            current_revision = (
                existing["revision"] if existing is not None else 0
            )

            if current_revision != expected_revision:
                raise RuntimeError(
                    "Manifest revision conflict: expected "
                    f"{expected_revision}, found {current_revision}."
                )

            # Preserve the old legacy revision exactly as stored.
            if (
                existing is not None
                and existing.get("history_schema_version") is None
            ):
                legacy_path = self._manifest_revision_path(
                    task_id,
                    owner_id,
                    normalized_agent_id,
                    current_revision,
                )
                self._persist_manifest_json_unlocked(
                    legacy_path, existing, immutable=True
                )

            manifest = {
                "schema_version": self.MANIFEST_SCHEMA_VERSION,
                "history_schema_version": 1,
                "task_id": task_id,
                "owner_id": owner_id,
                "agent_id": normalized_agent_id,
                "revision": current_revision + 1,
                "plan_fingerprint": plan_fingerprint,
                "steps": steps,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }

            valid, reason = self.validate_manifest(
                manifest,
                expected_task_id=task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            if not valid:
                raise ValueError(str(reason))

            revision_path = self._manifest_revision_path(
                task_id,
                owner_id,
                normalized_agent_id,
                manifest["revision"],
            )

            # Immutable revision first; latest manifest second.
            self._persist_manifest_json_unlocked(
                revision_path, manifest, immutable=True
            )

            self._persist_manifest_json_unlocked(
                manifest_path, manifest, immutable=False
            )

            return manifest

    def verify_task_manifest(
        self,
        task_id,
        *,
        owner_id,
        agent_id,
        expected_revision,
        expected_sha256,
    ):
        manifest = self.load_task_manifest(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
            expected_revision=expected_revision,
            expected_sha256=expected_sha256,
        )

        if manifest is None:
            raise ValueError("Manifest is missing.")

        return True

    # ---------------------------------------------------------
    # DURABLE ACTION JOURNAL
    # ---------------------------------------------------------

    JOURNAL_SCHEMA_VERSION = 2

    JOURNAL_STATUSES = frozenset({
        "PENDING",
        "IN_PROGRESS",
        "ACTION_COMPLETED",
        "VERIFIED",
        "FAILED",
        "UNCONFIRMED",
        "NEEDS_RECONCILIATION",
        "BLOCKED",
        "SKIPPED",
    })

    MAX_JOURNAL_DETAILS_BYTES = 64 * 1024

    JOURNAL_TRANSITIONS = {
        None: {"PENDING", "IN_PROGRESS", "BLOCKED", "SKIPPED"},
        "PENDING": {"IN_PROGRESS", "BLOCKED", "SKIPPED"},
        "IN_PROGRESS": {
            "ACTION_COMPLETED", "NEEDS_RECONCILIATION",
            "FAILED", "UNCONFIRMED",
        },
        "ACTION_COMPLETED": {
            "VERIFIED", "FAILED", "UNCONFIRMED",
            "NEEDS_RECONCILIATION",
        },
        "NEEDS_RECONCILIATION": {
            "VERIFIED", "FAILED", "UNCONFIRMED",
        },
        "VERIFIED": set(),
        "FAILED": set(),
        "UNCONFIRMED": set(),
        "BLOCKED": set(),
        "SKIPPED": set(),
    }

    def _journal_path(self, task_id, owner_id, agent_id):
        checkpoint_path = self._path(
            task_id,
            owner_id,
            agent_id,
        )

        return checkpoint_path.with_name(
            f"{task_id}.journal.jsonl"
        )

    def _validate_journal_transition(self, events, event):
        step_id = event["step_id"]
        action = event["action"]
        new_status = event["status"]

        previous_events = [
            item for item in events
            if item["step_id"] == step_id
        ]

        previous_status = None

        if previous_events:
            previous_event = previous_events[-1]

            if previous_event["action"] != action:
                raise ValueError(
                    "Journal action mismatch for existing step_id."
                )

            previous_status = previous_event["status"]

        allowed = self.JOURNAL_TRANSITIONS.get(previous_status)

        if allowed is None or new_status not in allowed:
            raise ValueError(
                f"Invalid journal transition: "
                f"{previous_status} -> {new_status}"
            )

    def _validate_journal_event(
        self,
        event,
        expected_sequence,
        task_id,
        owner_id,
        agent_id,
    ):
        if not isinstance(event, dict):
            raise ValueError("Journal event must be an object.")

        if event.get("schema_version") != self.JOURNAL_SCHEMA_VERSION:
            raise ValueError("Unsupported journal schema version.")

        sequence = event.get("sequence")

        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence != expected_sequence
        ):
            raise ValueError("Invalid journal sequence.")

        if event.get("task_id") != task_id:
            raise ValueError("Journal task identity mismatch.")

        if event.get("owner_id") != owner_id:
            raise ValueError("Journal owner identity mismatch.")

        if event.get("agent_id") != agent_id.strip():
            raise ValueError("Journal agent identity mismatch.")

        step_id = event.get("step_id")
        action = event.get("action")

        if (
            not isinstance(step_id, str)
            or not step_id.strip()
            or len(step_id) > 128
        ):
            raise ValueError("Invalid journal step_id.")

        if (
            not isinstance(action, str)
            or not action.strip()
            or len(action) > 128
        ):
            raise ValueError("Invalid journal action.")

        if event.get("status") not in self.JOURNAL_STATUSES:
            raise ValueError("Invalid journal event status.")

        manifest_revision = event.get("manifest_revision")
        if (
            not isinstance(manifest_revision, int)
            or isinstance(manifest_revision, bool)
            or manifest_revision < 1
        ):
            raise ValueError("Invalid journal manifest revision.")

        manifest_sha256 = event.get("manifest_sha256")
        if (
            not isinstance(manifest_sha256, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(manifest_sha256)
        ):
            raise ValueError("Invalid journal manifest SHA-256.")

        timestamp = event.get("timestamp")

        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError("Invalid journal timestamp.")

        try:
            parsed_timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                "Journal timestamp must be valid ISO-8601."
            ) from exc

        if (
            parsed_timestamp.tzinfo is None
            or parsed_timestamp.utcoffset() is None
        ):
            raise ValueError(
                "Journal timestamp must include timezone information."
            )

        if not isinstance(event.get("details"), dict):
            raise ValueError("Journal details must be an object.")

        details_size = len(
            json.dumps(
                event["details"],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )

        if details_size > self.MAX_JOURNAL_DETAILS_BYTES:
            raise ValueError(
                "Journal event details exceed the 64 KB limit."
            )

        if not self._is_json_serializable(event):
            raise ValueError("Journal event contains non-JSON data.")

    def _validate_journal_manifest_binding_unlocked(
        self,
        event,
        *,
        expected_sequence,
        task_id,
        owner_id,
        agent_id,
    ):
        expected_revision = expected_sequence + 1
        if event["manifest_revision"] != expected_revision:
            raise ValueError(
                "Journal manifest revision sequence is inconsistent."
            )

        manifest = self._load_manifest_revision_unlocked(
            task_id,
            event["manifest_revision"],
            owner_id=owner_id,
            agent_id=agent_id,
            expected_sha256=event["manifest_sha256"],
        )

        if manifest.get("history_schema_version") != 1:
            raise ValueError(
                "Journal events require an immutable manifest revision."
            )

        step = manifest.get("steps", {}).get(event["step_id"])
        if not isinstance(step, dict):
            raise ValueError(
                "Journal step_id is absent from its referenced manifest."
            )

        if step.get("action") != event["action"]:
            raise ValueError(
                "Journal action does not match its manifest revision."
            )

        if step.get("status") != event["status"]:
            raise ValueError(
                "Journal status does not match its manifest revision."
            )

        return manifest

    def _read_action_journal_unlocked(
        self,
        journal_path,
        task_id,
        owner_id,
        agent_id,
    ):
        if not journal_path.exists():
            return []

        raw = journal_path.read_bytes()

        if not raw:
            return []

        # A partial final record is ambiguous. Fail closed.
        if not raw.endswith(b"\n"):
            raise ValueError(
                "Journal has an incomplete final record. "
                "Manual reconciliation is required."
            )

        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Journal encoding is invalid."
            ) from exc

        events = []

        for line_number, line in enumerate(
            content.splitlines(),
            start=1,
        ):
            if not line.strip():
                raise ValueError(
                    f"Journal contains an empty record at line {line_number}."
                )

            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Journal record {line_number} is invalid."
                ) from exc

            self._validate_journal_event(
                event,
                expected_sequence=line_number,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            self._validate_journal_manifest_binding_unlocked(
                event,
                expected_sequence=line_number,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            self._validate_journal_transition(events, event)
            events.append(event)

        return events

    def load_action_journal(
        self,
        task_id,
        *,
        owner_id,
        agent_id,
    ):
        checkpoint_path = self._path(
            task_id,
            owner_id,
            agent_id,
        )

        journal_path = self._journal_path(
            task_id,
            owner_id,
            agent_id,
        )

        with self._task_lock(checkpoint_path):
            events = self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

            latest_manifest = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if events:
                if latest_manifest is None:
                    raise ValueError(
                        "Journal exists but its latest manifest is missing."
                    )
                expected_latest_revision = events[-1]["manifest_revision"]
                if latest_manifest.get("revision") != expected_latest_revision:
                    raise ValueError(
                        "Latest manifest and journal are out of sync. "
                        "Fail-closed reconciliation is required."
                    )
            elif latest_manifest is not None:
                if latest_manifest.get("revision") != 1:
                    raise ValueError(
                        "Manifest has an unjournaled revision. "
                        "Fail-closed reconciliation is required."
                    )

            return events

    def append_action_event(
        self,
        task_id,
        step_id,
        action,
        status,
        *,
        owner_id,
        agent_id,
        manifest_revision,
        manifest_sha256,
        details=None,
    ):
        checkpoint_path = self._path(
            task_id,
            owner_id,
            agent_id,
        )

        journal_path = self._journal_path(
            task_id,
            owner_id,
            agent_id,
        )

        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("A valid step_id is required.")

        if not isinstance(action, str) or not action.strip():
            raise ValueError("A valid action is required.")

        if status not in self.JOURNAL_STATUSES:
            raise ValueError("Unsupported journal status.")

        if (
            not isinstance(manifest_revision, int)
            or isinstance(manifest_revision, bool)
            or manifest_revision < 1
        ):
            raise ValueError("A valid manifest_revision is required.")

        if (
            not isinstance(manifest_sha256, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(manifest_sha256)
        ):
            raise ValueError("A valid manifest_sha256 is required.")

        if details is None:
            details = {}

        if not isinstance(details, dict):
            raise ValueError("Journal details must be a dictionary.")

        with self._task_lock(checkpoint_path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
            events = self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

            expected_revision = len(events) + 2
            if manifest_revision != expected_revision:
                raise ValueError(
                    "Manifest revision does not follow the journal sequence."
                )

            latest_manifest = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if latest_manifest is None:
                raise ValueError(
                    "Manifest is missing; journal append is blocked."
                )

            if latest_manifest.get("revision") != manifest_revision:
                raise ValueError(
                    "Journal reference is not the latest manifest revision."
                )

            if latest_manifest.get("history_schema_version") != 1:
                raise ValueError(
                    "Journal append requires immutable manifest history."
                )

            latest_hash = self._manifest_fingerprint(latest_manifest)
            if latest_hash != manifest_sha256:
                raise ValueError(
                    "Latest manifest SHA-256 does not match journal reference."
                )

            event_binding = {
                "manifest_revision": manifest_revision,
                "manifest_sha256": manifest_sha256,
                "step_id": step_id.strip(),
                "action": action.strip(),
                "status": status,
            }

            self._validate_journal_manifest_binding_unlocked(
                event_binding,
                expected_sequence=len(events) + 1,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            event = {
                "schema_version": self.JOURNAL_SCHEMA_VERSION,
                "sequence": len(events) + 1,
                "task_id": task_id,
                "owner_id": owner_id,
                "agent_id": agent_id.strip(),
                "step_id": step_id.strip(),
                "action": action.strip(),
                "status": status,
                "manifest_revision": manifest_revision,
                "manifest_sha256": manifest_sha256,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "details": details,
            }

            self._validate_journal_transition(events, event)

            self._validate_journal_event(
                event,
                expected_sequence=len(events) + 1,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            journal_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            encoded = (
                json.dumps(
                    event,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )

            # Append and fsync before returning to the executor.
            with open(journal_path, "ab") as journal_file:
                journal_file.write(encoded)
                journal_file.flush()
                os.fsync(journal_file.fileno())

            return event

    def exists(self, task_id, *, owner_id, agent_id):
        return self._path(
            task_id, owner_id, agent_id
        ).is_file()

    def delete(self, task_id, *, owner_id, agent_id):
        path = self._path(
            task_id,
            owner_id,
            agent_id,
        )
        journal_path = self._journal_path(
            task_id,
            owner_id,
            agent_id,
        )

        with self._task_lock(path):
            self._assert_no_failure_marker_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
            if journal_path.exists():
                raise ValueError(
                    "Cannot delete checkpoint while its action "
                    "journal exists. Journal evidence must be "
                    "preserved for recovery and audit."
                )

            if path.is_file():
                path.unlink()
                return True

            return False

    def list_checkpoints(self, *, owner_id, agent_id):
        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        agent_hash = hashlib.sha256(
            normalized_agent_id.encode("utf-8")
        ).hexdigest()

        directory = (
            self.checkpoint_dir
            / f"owner_{owner_id}"
            / f"agent_{agent_hash}"
        )

        if not directory.is_dir():
            return []

        return sorted(
            path.stem
            for path in directory.glob("*.json")
            if self.TASK_ID_PATTERN.fullmatch(path.stem)
        )
