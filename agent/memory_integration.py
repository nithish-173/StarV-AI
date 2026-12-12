import copy
import math
import re
from datetime import datetime, timedelta, timezone

from memory.memory_manager import MemoryManager
from memory.family_membership import FamilyMembershipManager


class MemoryIntegration:
    """
    Owner/agent-scoped memory integration with orthogonal cognitive and domain
    categories. Legacy cognitive helpers intentionally remain unclassified.
    """

    DOMAIN_CATEGORIES = ("knowledge", "family", "personal", "task")
    MEMORY_SCHEMA_VERSION = 2
    TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

    def __init__(
        self,
        memory_dir=None,
        *,
        identity_verifier=None,
        now_provider=None,
    ):
        self.memory = MemoryManager(memory_dir=memory_dir)
        self.identity_verifier = identity_verifier
        self.family_memberships = FamilyMembershipManager(
            memory_dir=self.memory.memory_dir,
            identity_verifier=identity_verifier,
        )
        self.now_provider = now_provider or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _valid_owner_id(owner_id):
        return (
            isinstance(owner_id, int)
            and not isinstance(owner_id, bool)
            and owner_id > 0
        )

    @staticmethod
    def _valid_agent_id(agent_id):
        return isinstance(agent_id, str) and bool(agent_id.strip())

    @classmethod
    def _validate_task_id(cls, task_id):
        if task_id is not None and (
            not isinstance(task_id, str)
            or not cls.TASK_ID_PATTERN.fullmatch(task_id)
        ):
            raise ValueError("Invalid task_id.")

    def _now(self):
        value = self.now_provider()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("now_provider must return a timezone-aware datetime.")
        return value.astimezone(timezone.utc)

    def _now_iso(self):
        return self._now().isoformat()

    @staticmethod
    def _parse_datetime(value):
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)

    def _require_identity(self, owner_id, agent_id):
        if not self._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")
        if not self._valid_agent_id(agent_id):
            raise ValueError("A valid agent_id is required.")
        return agent_id.strip()

    @staticmethod
    def _validate_domain(domain_category):
        if domain_category not in MemoryIntegration.DOMAIN_CATEGORIES:
            raise ValueError(
                f"Unknown domain_category: {domain_category!r}. "
                f"Expected one of: {', '.join(MemoryIntegration.DOMAIN_CATEGORIES)}"
            )

    @staticmethod
    def _validate_cognitive_type(memory_type):
        if memory_type not in MemoryManager.MEMORY_TYPES:
            raise ValueError(
                f"Unknown cognitive memory type: {memory_type!r}."
            )

    @staticmethod
    def _normalize_allowed_agents(agent_id, allowed_agents=None):
        if allowed_agents is None:
            return [agent_id]
        if (
            not isinstance(allowed_agents, (list, tuple, set))
            or not allowed_agents
        ):
            raise ValueError("allowed_agents must be a non-empty collection.")
        normalized = []
        for item in allowed_agents:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Every allowed_agents item must be a non-empty string.")
            item = item.strip()
            if item not in normalized:
                normalized.append(item)
        return normalized

    def _build_metadata(self, source, owner_id, agent_id, task_id=None):
        """Backward-compatible metadata for existing cognitive writers."""
        normalized_agent_id = self._require_identity(owner_id, agent_id)
        self._validate_task_id(task_id)
        now = self._now_iso()
        return {
            "schema_version": self.MEMORY_SCHEMA_VERSION,
            "domain_category": None,
            "classification_status": "unclassified",
            "source": source,
            "owner": {"owner_id": owner_id, "owner_type": "user"},
            "agent_id": normalized_agent_id,
            "task_id": task_id,
            "timestamps": {"updated_at": now},
            "access": {
                "visibility": "private",
                "family_group_id": None,
                "allowed_agents": [normalized_agent_id],
            },
            "lifecycle": {
                "status": "active",
                "expires_at": None,
                "expired_at": None,
                "logical_deleted": False,
            },
            "permissions": {
                "memory_storage": True,
                "model_training": False,
                "training_consent": {
                    "status": "not_granted",
                    "actor_owner_id": None,
                    "updated_at": None,
                    "history": [],
                },
            },
        }

    def _build_domain_metadata(
        self,
        source,
        owner_id,
        agent_id,
        domain_category,
        *,
        task_id=None,
        visibility=None,
        family_group_id=None,
        allowed_agents=None,
        expires_at=None,
    ):
        normalized_agent_id = self._require_identity(owner_id, agent_id)
        self._validate_task_id(task_id)
        self._validate_domain(domain_category)

        if domain_category == "family":
            if not isinstance(family_group_id, str) or not family_group_id.strip():
                raise ValueError("Family Memory requires family_group_id.")
            if not self.family_memberships.is_accepted_member(
                family_group_id, owner_id
            ):
                raise ValueError("Only an accepted family member may store Family Memory.")
            visibility = "family"
        elif domain_category in {"personal", "task"}:
            if family_group_id is not None:
                raise ValueError("family_group_id is only valid for Family Memory.")
            visibility = "private"
        elif domain_category == "knowledge":
            if family_group_id is not None:
                raise ValueError("family_group_id is only valid for Family Memory.")
            visibility = visibility or "knowledge_shared"
            if visibility not in {"private", "knowledge_shared"}:
                raise ValueError("Knowledge Memory visibility must be private or knowledge_shared.")

        if domain_category == "task":
            if expires_at is None:
                raise ValueError("Task Memory requires explicit future expiry.")
            expiry = self._parse_datetime(expires_at)
            if expiry is None or expiry <= self._now():
                raise ValueError("Task Memory requires explicit future expiry.")
            expires_at = expiry.isoformat()
        elif expires_at is not None:
            raise ValueError("expires_at is only valid for Task Memory.")

        now = self._now_iso()
        return {
            "schema_version": self.MEMORY_SCHEMA_VERSION,
            "domain_category": domain_category,
            "classification_status": "classified",
            "source": source,
            "owner": {"owner_id": owner_id, "owner_type": "user"},
            "agent_id": normalized_agent_id,
            "task_id": task_id,
            "timestamps": {"updated_at": now},
            "access": {
                "visibility": visibility,
                "family_group_id": family_group_id,
                "allowed_agents": self._normalize_allowed_agents(
                    normalized_agent_id, allowed_agents
                ),
            },
            "lifecycle": {
                "status": "active",
                "expires_at": expires_at,
                "expired_at": None,
                "logical_deleted": False,
            },
            "permissions": {
                "memory_storage": True,
                "model_training": False,
                "training_consent": {
                    "status": "not_granted",
                    "actor_owner_id": None,
                    "updated_at": None,
                    "history": [],
                },
            },
        }

    # Existing cognitive writer API: intentionally remains unclassified.
    def start_task(self, request, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("manager", owner_id, agent_id, task_id)
        return self.memory.add("working", {"request": request, "status": "started"}, metadata)

    def finish_task(self, request, status, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("manager", owner_id, agent_id, task_id)
        return self.memory.add(
            "working",
            {"request": request, "status": str(status).strip().lower()},
            metadata,
        )

    def record_episode(self, request, result, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("manager", owner_id, agent_id, task_id)
        return self.memory.add("episodic", {"request": request, "result": result}, metadata)

    def record_procedure(self, procedure, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("successful_workflow", owner_id, agent_id, task_id)
        return self.memory.add("procedural", procedure, metadata)

    def store_fact(self, fact, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("learning", owner_id, agent_id, task_id)
        return self.memory.add("semantic", fact, metadata)

    def store_preference(self, preference, owner_id=None, agent_id=None, task_id=None):
        metadata = self._build_metadata("user", owner_id, agent_id, task_id)
        return self.memory.add("preferences", preference, metadata)

    def _store_domain_memory(
        self,
        cognitive_type,
        content,
        domain_category,
        *,
        owner_id,
        agent_id,
        task_id=None,
        source="user",
        visibility=None,
        family_group_id=None,
        allowed_agents=None,
        expires_at=None,
    ):
        self._validate_cognitive_type(cognitive_type)
        metadata = self._build_domain_metadata(
            source,
            owner_id,
            agent_id,
            domain_category,
            task_id=task_id,
            visibility=visibility,
            family_group_id=family_group_id,
            allowed_agents=allowed_agents,
            expires_at=expires_at,
        )
        return self.memory.add(cognitive_type, content, metadata)

    def store_knowledge_memory(
        self, content, *, owner_id, agent_id, task_id=None,
        cognitive_type="semantic", visibility="knowledge_shared",
        allowed_agents=None, source="knowledge",
    ):
        return self._store_domain_memory(
            cognitive_type, content, "knowledge",
            owner_id=owner_id, agent_id=agent_id, task_id=task_id,
            source=source, visibility=visibility, allowed_agents=allowed_agents,
        )

    def store_family_memory(
        self, content, *, owner_id, agent_id, family_group_id, task_id=None,
        cognitive_type="episodic", allowed_agents=None, source="family",
    ):
        return self._store_domain_memory(
            cognitive_type, content, "family",
            owner_id=owner_id, agent_id=agent_id, task_id=task_id,
            source=source, family_group_id=family_group_id,
            allowed_agents=allowed_agents,
        )

    def store_personal_memory(
        self, content, *, owner_id, agent_id, task_id=None,
        cognitive_type="preferences", allowed_agents=None, source="personal",
    ):
        return self._store_domain_memory(
            cognitive_type, content, "personal",
            owner_id=owner_id, agent_id=agent_id, task_id=task_id,
            source=source, allowed_agents=allowed_agents,
        )

    def _resolve_task_expiry(self, expires_at=None, ttl_seconds=None):
        now = self._now()
        if expires_at is None and ttl_seconds is None:
            raise ValueError(
                "Task memory requires explicit future expiry (expires_at or positive ttl_seconds)."
            )
        expiry_from_absolute = None
        expiry_from_ttl = None
        if expires_at is not None:
            expiry_from_absolute = self._parse_datetime(expires_at)
            if expiry_from_absolute is None or expiry_from_absolute <= now:
                raise ValueError(
                    "Task memory requires explicit future expiry (expires_at or positive ttl_seconds)."
                )
        if ttl_seconds is not None:
            if (
                isinstance(ttl_seconds, bool)
                or not isinstance(ttl_seconds, (int, float))
                or not math.isfinite(float(ttl_seconds))
                or ttl_seconds <= 0
            ):
                raise ValueError(
                    "Task memory requires explicit future expiry (expires_at or positive ttl_seconds)."
                )
            expiry_from_ttl = now + timedelta(seconds=float(ttl_seconds))
        if (
            expiry_from_absolute is not None
            and expiry_from_ttl is not None
            and abs((expiry_from_absolute - expiry_from_ttl).total_seconds()) > 1.0
        ):
            raise ValueError("expires_at and ttl_seconds are inconsistent.")
        return (expiry_from_absolute or expiry_from_ttl).isoformat()

    def store_task_memory(
        self, content, *, owner_id, agent_id, task_id=None,
        cognitive_type="working", expires_at=None, ttl_seconds=None,
        source="manager",
    ):
        resolved_expiry = self._resolve_task_expiry(expires_at, ttl_seconds)
        return self._store_domain_memory(
            cognitive_type, content, "task",
            owner_id=owner_id, agent_id=agent_id, task_id=task_id,
            source=source, expires_at=resolved_expiry,
        )

    def _entry_owner_id(self, metadata):
        owner = metadata.get("owner") if isinstance(metadata, dict) else None
        if not isinstance(owner, dict):
            return None
        value = owner.get("owner_id")
        return value if self._valid_owner_id(value) else None

    def _entry_is_expired(self, metadata):
        lifecycle = metadata.get("lifecycle")
        # Pre-B1 owned records have no lifecycle object; preserve their legacy
        # cognitive recall path while keeping classified Task Memory fail-closed.
        if not isinstance(lifecycle, dict):
            return metadata.get("domain_category") == "task"
        if lifecycle.get("logical_deleted") is True or lifecycle.get("status") == "expired":
            return True
        if metadata.get("domain_category") == "task":
            expiry = self._parse_datetime(lifecycle.get("expires_at"))
            if expiry is None or self._now() >= expiry:
                return True
        return False

    def _entry_visible(self, entry, owner_id, agent_id, domain_category=None):
        if not isinstance(entry, dict):
            return False
        metadata = entry.get("metadata")
        if not isinstance(metadata, dict):
            return False

        stored_owner_id = self._entry_owner_id(metadata)
        if stored_owner_id is None:
            return False

        access = metadata.get("access")
        permissions = metadata.get("permissions")
        if not isinstance(access, dict) or not isinstance(permissions, dict):
            return False
        if permissions.get("memory_storage") is not True:
            return False
        model_training = permissions.get("model_training", False)
        if not isinstance(model_training, bool):
            return False
        if not self._valid_agent_id(agent_id):
            return False
        normalized_agent_id = agent_id.strip()
        allowed_agents = access.get("allowed_agents")
        if (
            not isinstance(allowed_agents, list)
            or normalized_agent_id not in allowed_agents
        ):
            return False

        stored_domain = metadata.get("domain_category")
        classification = metadata.get("classification_status")
        if domain_category is not None:
            if stored_domain != domain_category or classification != "classified":
                return False
        elif stored_domain is not None and classification != "classified":
            return False

        if self._entry_is_expired(metadata):
            return False

        visibility = access.get("visibility")
        if stored_domain == "family" or visibility == "family":
            group_id = access.get("family_group_id")
            if not isinstance(group_id, str) or not self.family_memberships.is_accepted_member(
                group_id, owner_id
            ):
                return False
        elif stored_domain == "knowledge" and visibility == "knowledge_shared":
            # Explicitly shared knowledge is readable by authenticated owners,
            # still constrained by the per-agent ACL above.
            pass
        else:
            if stored_owner_id != owner_id:
                return False
            if visibility != "private":
                return False

        return True

    def recall(
        self,
        memory_type,
        query,
        owner_id=None,
        agent_id=None,
        *,
        domain_category=None,
    ):
        self._validate_cognitive_type(memory_type)
        if not self._valid_owner_id(owner_id) or not self._valid_agent_id(agent_id):
            return []
        if domain_category is not None:
            self._validate_domain(domain_category)
        candidates = self.memory.search(memory_type, query)
        return [
            entry for entry in candidates
            if self._entry_visible(entry, owner_id, agent_id, domain_category)
        ]

    def get_domain_memories(
        self, domain_category, *, owner_id, agent_id,
        cognitive_type=None, query=None,
    ):
        self._validate_domain(domain_category)
        self._require_identity(owner_id, agent_id)
        memory_types = (
            [cognitive_type] if cognitive_type is not None
            else list(MemoryManager.MEMORY_TYPES)
        )
        for item in memory_types:
            self._validate_cognitive_type(item)
        results = []
        for memory_type in memory_types:
            entries = (
                self.memory.search(memory_type, query)
                if query is not None
                else self.memory.get(memory_type)
            )
            results.extend(
                entry for entry in entries
                if self._entry_visible(entry, owner_id, agent_id, domain_category)
            )
        return results

    def summary(self, owner_id=None, agent_id=None, *, domain_category=None):
        empty = {memory_type: 0 for memory_type in MemoryManager.MEMORY_TYPES}
        if not self._valid_owner_id(owner_id) or not self._valid_agent_id(agent_id):
            return empty
        if domain_category is not None:
            self._validate_domain(domain_category)
        result = dict(empty)
        for memory_type in MemoryManager.MEMORY_TYPES:
            result[memory_type] = sum(
                1 for entry in self.memory.get(memory_type)
                if self._entry_visible(entry, owner_id, agent_id, domain_category)
            )
        return result

    def list_pending_domain_reviews(
        self, *, owner_id, agent_id=None,
        include_unowned_candidates=False,
        local_owner_id=None,
        local_owner_confirmation=False,
    ):
        if not self._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")
        if agent_id is not None and not self._valid_agent_id(agent_id):
            raise ValueError("Invalid agent_id.")
        if include_unowned_candidates:
            if (
                local_owner_confirmation is not True
                or not self._valid_owner_id(local_owner_id)
                or local_owner_id != owner_id
            ):
                raise PermissionError("Unowned legacy review requires explicit local-owner confirmation by the claiming owner.")
            if not callable(self.identity_verifier):
                raise PermissionError("Identity verification unavailable; unowned review denied.")
            try:
                verified = self.identity_verifier(local_owner_id, "legacy_owner_review")
            except Exception as exc:
                raise PermissionError("Identity verification failed; unowned review denied.") from exc
            if verified is not True:
                raise PermissionError("Identity verification failed; unowned review denied.")

        results = []
        for memory_type in MemoryManager.MEMORY_TYPES:
            for entry in self.memory.get(memory_type):
                metadata = entry.get("metadata", {})
                stored_owner = self._entry_owner_id(metadata)
                if stored_owner == owner_id:
                    if agent_id is not None and metadata.get("agent_id") != agent_id.strip():
                        continue
                    if metadata.get("domain_category") is None or metadata.get("classification_status") in {
                        "pending_owner_review", "unclassified"
                    }:
                        results.append({"memory_type": memory_type, "entry": entry})
                elif stored_owner is None and include_unowned_candidates:
                    results.append({"memory_type": memory_type, "entry": entry})
        return results

    def review_and_classify_entry(
        self, memory_type, memory_id, *, owner_id, domain_category,
        agent_id=None, family_group_id=None, expires_at=None,
        ttl_seconds=None, allowed_agents=None,
        allow_legacy_claim=False, claim_actor=None,
        claim_evidence=None, confirm_owner_claim=False,
    ):
        self._validate_cognitive_type(memory_type)
        self._validate_domain(domain_category)
        if not self._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")
        now = self._now()
        resolved_expiry = None
        if domain_category == "task":
            resolved_expiry = self._resolve_task_expiry(expires_at, ttl_seconds)
        elif expires_at is not None or ttl_seconds is not None:
            raise ValueError("Expiry is only valid for Task Memory.")

        current_entries = self.memory.get(memory_type)
        current = next((e for e in current_entries if e.get("id") == memory_id), None)
        if current is None:
            raise KeyError(f"Memory entry not found: {memory_type}/{memory_id}")
        current_meta = current.get("metadata")
        if not isinstance(current_meta, dict):
            raise ValueError("Memory entry metadata is invalid.")
        previous_owner = self._entry_owner_id(current_meta)

        if previous_owner is None:
            if not (
                allow_legacy_claim is True
                and confirm_owner_claim is True
                and claim_actor == owner_id
                and isinstance(claim_evidence, str)
                and claim_evidence.strip()
            ):
                raise PermissionError("Unowned legacy memory requires explicit owner claim confirmation.")
            if not callable(self.identity_verifier):
                raise PermissionError("Identity verification unavailable; legacy claim denied.")
            try:
                verified = self.identity_verifier(owner_id, "claim_legacy_memory")
            except Exception as exc:
                raise PermissionError("Identity verification failed; legacy claim denied.") from exc
            if verified is not True:
                raise PermissionError("Identity verification failed; legacy claim denied.")
        elif previous_owner != owner_id:
            raise PermissionError("Only the recorded owner may classify this memory.")

        stored_agent = current_meta.get("agent_id")
        if agent_id is not None:
            if not self._valid_agent_id(agent_id):
                raise ValueError("Invalid agent_id.")
            if previous_owner is not None and stored_agent != agent_id.strip():
                raise PermissionError("Memory agent scope does not match.")
            normalized_agent = agent_id.strip()
        else:
            normalized_agent = (
                stored_agent.strip()
                if isinstance(stored_agent, str) and stored_agent.strip()
                else "owner_review"
            )

        if domain_category == "family":
            if not isinstance(family_group_id, str) or not self.family_memberships.is_accepted_member(
                family_group_id, owner_id
            ):
                raise ValueError("Family classification requires accepted family membership.")
            visibility = "family"
        elif domain_category == "knowledge":
            if family_group_id is not None:
                raise ValueError("family_group_id is only valid for Family Memory.")
            visibility = "knowledge_shared"
        else:
            if family_group_id is not None:
                raise ValueError("family_group_id is only valid for Family Memory.")
            visibility = "private"

        normalized_agents = self._normalize_allowed_agents(normalized_agent, allowed_agents)
        updated_at = self._now_iso()
        previous_classification = current_meta.get("domain_category")
        if previous_owner is None:
            owner_meta = {"owner_id": owner_id, "owner_type": "user"}
        else:
            owner_meta = copy.deepcopy(current_meta.get("owner"))
        metadata = copy.deepcopy(current_meta)
        metadata.update({
            "schema_version": self.MEMORY_SCHEMA_VERSION,
            "domain_category": domain_category,
            "classification_status": "classified",
            "owner": owner_meta,
            "agent_id": normalized_agent,
            "timestamps": {
                **(metadata.get("timestamps") if isinstance(metadata.get("timestamps"), dict) else {}),
                "updated_at": updated_at,
            },
            "access": {
                "visibility": visibility,
                "family_group_id": family_group_id,
                "allowed_agents": normalized_agents,
            },
            "lifecycle": {
                "status": "active",
                "expires_at": resolved_expiry,
                "expired_at": None,
                "logical_deleted": False,
            },
        })
        permissions = metadata.get("permissions")
        if not isinstance(permissions, dict):
            permissions = {}
        permissions.setdefault("memory_storage", True)
        if "training_consent" not in permissions:
            permissions["model_training"] = False
            permissions["training_consent"] = {
                "status": "not_granted",
                "actor_owner_id": None,
                "updated_at": None,
                "history": [],
            }
        metadata["permissions"] = permissions
        metadata["review_audit"] = {
            "reviewed_by": owner_id,
            "reviewed_at": updated_at,
            "previous_classification": previous_classification,
            "claim_evidence": claim_evidence.strip() if previous_owner is None else None,
        }

        def updater(entry):
            entry["metadata"] = metadata
            entry["updated_at"] = updated_at
            return entry

        return self.memory.update_entry(memory_type, memory_id, updater)

    def _is_owned_entry(self, entry, owner_id, agent_id=None):
        metadata = entry.get("metadata", {})
        if self._entry_owner_id(metadata) != owner_id:
            return False
        if agent_id is not None and metadata.get("agent_id") != agent_id.strip():
            return False
        return True

    def mark_expired_tasks(self, *, owner_id, agent_id):
        self._require_identity(owner_id, agent_id)
        now = self._now()
        marked = []
        for memory_type in MemoryManager.MEMORY_TYPES:
            for entry in self.memory.get(memory_type):
                if not self._is_owned_entry(entry, owner_id, agent_id):
                    continue
                metadata = entry.get("metadata", {})
                if metadata.get("domain_category") != "task":
                    continue
                lifecycle = metadata.get("lifecycle")
                expiry = self._parse_datetime(lifecycle.get("expires_at")) if isinstance(lifecycle, dict) else None
                if expiry is None or now < expiry:
                    continue
                if lifecycle.get("status") == "expired":
                    continue
                memory_id = entry["id"]
                timestamp = now.isoformat()

                def updater(item, timestamp=timestamp):
                    meta = item["metadata"]
                    life = meta["lifecycle"]
                    life["status"] = "expired"
                    life["expired_at"] = timestamp
                    meta.setdefault("timestamps", {})["updated_at"] = timestamp
                    item["updated_at"] = timestamp
                    return item

                self.memory.update_entry(memory_type, memory_id, updater)
                marked.append(memory_id)
        return marked

    def purge_expired_tasks(
        self, *, owner_id, agent_id, dry_run=True, confirm=False
    ):
        self._require_identity(owner_id, agent_id)
        if not isinstance(dry_run, bool) or not isinstance(confirm, bool):
            raise ValueError("dry_run and confirm must be booleans.")
        if not dry_run and confirm is not True:
            raise PermissionError("Physical task-memory purge requires confirm=True.")
        now = self._now()

        def is_expired_owned(entry):
            metadata = entry.get("metadata", {})
            if self._entry_owner_id(metadata) != owner_id:
                return False
            if metadata.get("agent_id") != agent_id.strip():
                return False
            if metadata.get("domain_category") != "task":
                return False
            lifecycle = metadata.get("lifecycle")
            if not isinstance(lifecycle, dict) or lifecycle.get("logical_deleted") is True:
                return False
            expiry = self._parse_datetime(lifecycle.get("expires_at"))
            return expiry is not None and now >= expiry

        matched = []
        for memory_type in MemoryManager.MEMORY_TYPES:
            matched.extend(
                (memory_type, entry["id"])
                for entry in self.memory.get(memory_type)
                if is_expired_owned(entry)
            )
        purged = []
        if not dry_run:
            for memory_type in MemoryManager.MEMORY_TYPES:
                removed = self.memory.purge_entries(
                    memory_type, is_expired_owned
                )
                purged.extend(entry["id"] for entry in removed)
        return {
            "matched_ids": [item_id for _, item_id in matched],
            "purged_ids": purged,
            "dry_run": dry_run,
        }

    def set_training_consent(
        self, memory_type, memory_id, *, owner_id, grant, reason=""
    ):
        self._validate_cognitive_type(memory_type)
        if not self._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")
        if not isinstance(grant, bool):
            raise ValueError("grant must be a boolean.")
        if not isinstance(reason, str):
            raise ValueError("reason must be a string.")
        timestamp = self._now_iso()

        def updater(entry):
            metadata = entry.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError("Memory entry metadata is invalid.")
            if self._entry_owner_id(metadata) != owner_id:
                raise PermissionError("Only the entry owner may change training consent.")
            permissions = metadata.get("permissions")
            if not isinstance(permissions, dict):
                raise ValueError("Memory permissions are invalid.")
            if permissions.get("memory_storage") is not True:
                raise PermissionError("Memory storage permission is not enabled.")
            consent = permissions.get("training_consent")
            if not isinstance(consent, dict):
                consent = {
                    "status": "not_granted",
                    "actor_owner_id": None,
                    "updated_at": None,
                    "history": [],
                }
            history = consent.get("history")
            if not isinstance(history, list):
                raise ValueError("Training consent history is invalid.")
            action = "granted" if grant else "revoked"
            history = copy.deepcopy(history)
            history.append({
                "action": action,
                "actor_owner_id": owner_id,
                "timestamp": timestamp,
                "reason": reason.strip(),
            })
            permissions["model_training"] = grant
            permissions["training_consent"] = {
                "status": action,
                "actor_owner_id": owner_id,
                "updated_at": timestamp,
                "history": history,
            }
            metadata["permissions"] = permissions
            metadata.setdefault("timestamps", {})["updated_at"] = timestamp
            entry["updated_at"] = timestamp
            return entry

        return self.memory.update_entry(memory_type, memory_id, updater)

    def list_training_eligible_entries(self, *, owner_id, domain_category=None):
        if not self._valid_owner_id(owner_id):
            raise ValueError("A valid owner_id is required.")
        if domain_category is not None:
            self._validate_domain(domain_category)
        eligible = []
        now = self._now()
        for memory_type in MemoryManager.MEMORY_TYPES:
            for entry in self.memory.get(memory_type):
                metadata = entry.get("metadata", {})
                if self._entry_owner_id(metadata) != owner_id:
                    continue
                if domain_category is not None and (
                    metadata.get("domain_category") != domain_category
                    or metadata.get("classification_status") != "classified"
                ):
                    continue
                permissions = metadata.get("permissions")
                if not isinstance(permissions, dict):
                    continue
                if permissions.get("memory_storage") is not True or permissions.get("model_training") is not True:
                    continue
                consent = permissions.get("training_consent")
                if not isinstance(consent, dict) or consent.get("status") != "granted":
                    continue
                lifecycle = metadata.get("lifecycle")
                if isinstance(lifecycle, dict):
                    if lifecycle.get("status") == "expired" or lifecycle.get("logical_deleted") is True:
                        continue
                    if metadata.get("domain_category") == "task":
                        expiry = self._parse_datetime(lifecycle.get("expires_at"))
                        if expiry is None or now >= expiry:
                            continue
                elif metadata.get("domain_category") == "task":
                    continue
                eligible.append({"memory_type": memory_type, "entry": entry})
        return eligible
