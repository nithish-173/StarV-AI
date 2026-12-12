import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.memory_integration import MemoryIntegration
from memory.memory_manager import MemoryManager


class TestCognitiveCompatibility(unittest.TestCase):
    def test_five_cognitive_types_and_legacy_helpers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            owner_id, agent_id, task_id = 1001, "main_chat", "task_compatibility_1"

            memory.start_task("active task", owner_id, agent_id, task_id)
            memory.record_episode("past request", {"status": "ok"}, owner_id, agent_id, task_id)
            memory.store_fact("Python is a language", owner_id, agent_id, task_id)
            memory.record_procedure("test then verify", owner_id, agent_id, task_id)
            memory.store_preference("stepwise work", owner_id, agent_id, task_id)

            self.assertEqual(
                memory.summary(owner_id, agent_id),
                {
                    "working": 1,
                    "episodic": 1,
                    "semantic": 1,
                    "procedural": 1,
                    "preferences": 1,
                },
            )
            query_by_type = {
                "working": "active task",
                "episodic": "past request",
                "semantic": "Python",
                "procedural": "test then verify",
                "preferences": "stepwise work",
            }
            for cognitive_type in MemoryManager.MEMORY_TYPES:
                entries = memory.memory.get(cognitive_type)
                self.assertIsNone(entries[0]["metadata"]["domain_category"])
                self.assertEqual(entries[0]["metadata"]["classification_status"], "unclassified")
                self.assertEqual(
                    len(memory.recall(
                        cognitive_type, query_by_type[cognitive_type], owner_id, agent_id
                    )),
                    1,
                )

    def test_update_entry_and_purge_entries_are_atomic_helpers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = MemoryManager(memory_dir=Path(temp_dir))
            first = store.add("semantic", "first", {"source": "test"})
            second = store.add("semantic", "second", {"source": "test"})

            updated = store.update_entry(
                "semantic",
                first["id"],
                lambda entry: {**entry, "content": "first-updated"},
            )
            self.assertEqual(updated["content"], "first-updated")
            removed = store.purge_entries(
                "semantic",
                lambda entry: entry["id"] == second["id"],
            )
            self.assertEqual([item["id"] for item in removed], [second["id"]])
            self.assertEqual([item["content"] for item in store.get("semantic")], ["first-updated"])

    def test_concurrent_updates_are_serialized(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = MemoryManager(memory_dir=Path(temp_dir))
            entry = store.add("working", {"counter": 0}, {"source": "test"})

            def increment(_):
                def updater(item):
                    item["content"]["counter"] += 1
                    return item
                store.update_entry("working", entry["id"], updater)

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(increment, range(60)))

            final_entry = store.get("working")[0]
            self.assertEqual(final_entry["content"]["counter"], 60)


class TestDomainIndependence(unittest.TestCase):
    def test_same_cognitive_type_can_hold_distinct_domains(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            owner, agent = 1101, "main_chat"
            # Family membership uses a mandatory verifier; inject it before creating the group.
            memory = MemoryIntegration(
                memory_dir=Path(temp_dir),
                identity_verifier=lambda user_id, purpose: True,
            )
            group = memory.family_memberships.create_family_group(
                "Test Family", owner, family_group_id="family_domains"
            )
            memory.store_knowledge_memory(
                "shared fact", owner_id=owner, agent_id=agent,
                cognitive_type="semantic",
            )
            memory.store_family_memory(
                "family story", owner_id=owner, agent_id=agent,
                family_group_id=group["family_group_id"], cognitive_type="semantic",
            )
            memory.store_personal_memory(
                "private preference", owner_id=owner, agent_id=agent,
                cognitive_type="semantic",
            )
            memory.store_task_memory(
                "temporary task", owner_id=owner, agent_id=agent,
                cognitive_type="semantic", ttl_seconds=600,
            )
            # The same cognitive store now holds four independent domains.
            self.assertEqual(len(memory.memory.get("semantic")), 4)
            for domain in memory.DOMAIN_CATEGORIES:
                self.assertEqual(
                    len(memory.get_domain_memories(
                        domain, owner_id=owner, agent_id=agent,
                        cognitive_type="semantic",
                    )),
                    1,
                )
            # Personal and Task domains may also contain different cognitive types.
            memory.store_personal_memory(
                "another personal memory", owner_id=owner, agent_id=agent,
                cognitive_type="episodic",
            )
            memory.store_task_memory(
                "another task memory", owner_id=owner, agent_id=agent,
                cognitive_type="working", ttl_seconds=600,
            )
            self.assertEqual(memory.summary(owner, agent)["semantic"], 4)
            self.assertEqual(memory.summary(owner, agent)["episodic"], 1)
            self.assertEqual(memory.summary(owner, agent)["working"], 1)


class TestOwnerIsolation(unittest.TestCase):
    def test_personal_memory_is_owner_and_agent_private(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            memory.store_personal_memory(
                "private note", owner_id=1201, agent_id="main_chat",
                cognitive_type="semantic",
            )
            self.assertEqual(len(memory.recall("semantic", "private", 1201, "main_chat")), 1)
            self.assertEqual(memory.recall("semantic", "private", 1202, "main_chat"), [])
            self.assertEqual(memory.recall("semantic", "private", 1201, "other_agent"), [])
            self.assertEqual(memory.recall("semantic", "private", None, "main_chat"), [])


class TestDomainVisibilityBoundaries(unittest.TestCase):
    def test_family_membership_does_not_expose_personal_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(
                memory_dir=Path(temp_dir),
                identity_verifier=lambda user_id, purpose: True,
            )
            group = memory.family_memberships.create_family_group(
                "Family", 1251, family_group_id="family_private_boundary"
            )
            memory.family_memberships.invite_family_member(
                group["family_group_id"], 1251, 1252
            )
            memory.family_memberships.accept_family_invitation(
                group["family_group_id"], 1252
            )
            memory.store_personal_memory(
                "private owner detail", owner_id=1251, agent_id="main_chat",
                cognitive_type="semantic",
            )
            self.assertEqual(memory.get_domain_memories(
                "personal", owner_id=1252, agent_id="main_chat"
            ), [])

    def test_knowledge_shared_is_explicitly_cross_owner(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            memory.store_knowledge_memory(
                "public knowledge", owner_id=1261, agent_id="main_chat",
                visibility="knowledge_shared",
            )
            self.assertEqual(len(memory.get_domain_memories(
                "knowledge", owner_id=1262, agent_id="main_chat"
            )), 1)
            self.assertEqual(memory.get_domain_memories(
                "knowledge", owner_id=1262, agent_id="other_agent"
            ), [])


class TestFamilyInvitationAndAcceptance(unittest.TestCase):
    def test_invite_accept_reject_revoke_and_verification(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            verifier = lambda user_id, purpose: not (user_id == 1399 and purpose == "accept_family_invitation")
            memory = MemoryIntegration(memory_dir=Path(temp_dir), identity_verifier=verifier)
            group = memory.family_memberships.create_family_group(
                "Family", 1301, family_group_id="family_acl"
            )
            group_id = group["family_group_id"]
            memory.store_family_memory(
                "family event", owner_id=1301, agent_id="main_chat",
                family_group_id=group_id, allowed_agents=["main_chat", "family_agent"],
            )

            memory.family_memberships.invite_family_member(group_id, 1301, 1302)
            self.assertEqual(memory.get_domain_memories(
                "family", owner_id=1302, agent_id="main_chat"
            ), [])
            memory.family_memberships.accept_family_invitation(group_id, 1302)
            self.assertEqual(len(memory.get_domain_memories(
                "family", owner_id=1302, agent_id="main_chat"
            )), 1)
            self.assertEqual(memory.get_domain_memories(
                "family", owner_id=1302, agent_id="wrong_agent"
            ), [])

            memory.family_memberships.invite_family_member(group_id, 1301, 1303)
            memory.family_memberships.reject_family_invitation(group_id, 1303)
            self.assertEqual(memory.get_domain_memories(
                "family", owner_id=1303, agent_id="main_chat"
            ), [])

            memory.family_memberships.revoke_family_membership(group_id, 1301, 1302)
            self.assertEqual(memory.get_domain_memories(
                "family", owner_id=1302, agent_id="main_chat"
            ), [])

            memory.family_memberships.invite_family_member(group_id, 1301, 1399)
            with self.assertRaises(ValueError):
                memory.family_memberships.accept_family_invitation(group_id, 1399)

            with self.assertRaises(ValueError):
                memory.family_memberships.invite_family_member(group_id, 1302, 1304)


class TestAgentACLEnforcement(unittest.TestCase):
    def test_agent_scope_applies_to_all_domain_categories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(
                memory_dir=Path(temp_dir),
                identity_verifier=lambda user_id, purpose: True,
            )
            group = memory.family_memberships.create_family_group(
                "Family", 1401, family_group_id="family_agent_acl"
            )
            memory.store_knowledge_memory(
                "knowledge item", owner_id=1401, agent_id="main_chat",
                allowed_agents=["main_chat"],
            )
            memory.store_personal_memory(
                "personal item", owner_id=1401, agent_id="main_chat",
                cognitive_type="semantic",
            )
            memory.store_family_memory(
                "family item", owner_id=1401, agent_id="main_chat",
                family_group_id=group["family_group_id"],
            )
            memory.store_task_memory(
                "task item", owner_id=1401, agent_id="main_chat",
                ttl_seconds=600,
            )
            for domain in memory.DOMAIN_CATEGORIES:
                self.assertEqual(
                    memory.get_domain_memories(domain, owner_id=1401, agent_id="other_agent"),
                    [],
                )


class TestLegacyOwnerReview(unittest.TestCase):
    def test_owned_legacy_entry_requires_explicit_domain_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            legacy = memory.memory.add(
                "semantic",
                "legacy fact",
                {
                    "source": "legacy",
                    "owner": {"owner_id": 1501, "owner_type": "user"},
                    "agent_id": "main_chat",
                    "access": {
                        "visibility": "private",
                        "allowed_agents": ["main_chat"],
                    },
                    "permissions": {"memory_storage": True, "model_training": False},
                },
            )
            self.assertEqual(len(memory.recall("semantic", "legacy", 1501, "main_chat")), 1)
            self.assertEqual(memory.recall(
                "semantic", "legacy", 1501, "main_chat", domain_category="knowledge"
            ), [])
            pending = memory.list_pending_domain_reviews(owner_id=1501, agent_id="main_chat")
            self.assertEqual(len(pending), 1)
            with self.assertRaises(PermissionError):
                memory.review_and_classify_entry(
                    "semantic", legacy["id"], owner_id=1502,
                    domain_category="personal", agent_id="main_chat",
                )
            memory.review_and_classify_entry(
                "semantic", legacy["id"], owner_id=1501,
                domain_category="personal", agent_id="main_chat",
            )
            self.assertEqual(len(memory.recall(
                "semantic", "legacy", 1501, "main_chat", domain_category="personal"
            )), 1)

    def test_unowned_legacy_claim_requires_explicit_verified_owner_confirmation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(
                memory_dir=Path(temp_dir),
                identity_verifier=lambda user_id, purpose: True,
            )
            legacy = memory.memory.add("semantic", "unowned legacy", {"source": "legacy"})
            self.assertEqual(memory.list_pending_domain_reviews(owner_id=1503), [])
            with self.assertRaises(PermissionError):
                memory.review_and_classify_entry(
                    "semantic", legacy["id"], owner_id=1503,
                    domain_category="personal", agent_id="main_chat",
                )
            with self.assertRaises(PermissionError):
                memory.list_pending_domain_reviews(
                    owner_id=1503, include_unowned_candidates=True,
                    local_owner_id=9999, local_owner_confirmation=True,
                )
            candidates = memory.list_pending_domain_reviews(
                owner_id=1503, include_unowned_candidates=True,
                local_owner_id=1503, local_owner_confirmation=True,
            )
            self.assertEqual(len(candidates), 1)
            memory.review_and_classify_entry(
                "semantic", legacy["id"], owner_id=1503,
                domain_category="personal", agent_id="main_chat",
                allow_legacy_claim=True, claim_actor=1503,
                claim_evidence="Explicit owner claim in isolated test",
                confirm_owner_claim=True,
            )
            self.assertEqual(len(memory.get_domain_memories(
                "personal", owner_id=1503, agent_id="main_chat"
            )), 1)


class TestTaskMemoryExpiryAndPurge(unittest.TestCase):
    def test_expiry_blocks_recall_then_explicit_purge_removes_only_owned_expired(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clock = {"now": datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)}
            memory = MemoryIntegration(
                memory_dir=Path(temp_dir),
                now_provider=lambda: clock["now"],
            )
            with self.assertRaises(ValueError):
                memory.store_task_memory(
                    "missing expiry", owner_id=1601, agent_id="main_chat"
                )
            with self.assertRaises(ValueError):
                memory.store_task_memory(
                    "non-finite expiry", owner_id=1601, agent_id="main_chat",
                    ttl_seconds=float("inf"),
                )
            expired = memory.store_task_memory(
                "expire me", owner_id=1601, agent_id="main_chat", ttl_seconds=60
            )
            other_owner = memory.store_task_memory(
                "other owner", owner_id=1602, agent_id="main_chat", ttl_seconds=60
            )
            future = memory.store_task_memory(
                "future item", owner_id=1601, agent_id="main_chat", ttl_seconds=600
            )
            self.assertEqual(len(memory.recall(
                "working", "expire", 1601, "main_chat", domain_category="task"
            )), 1)

            clock["now"] += timedelta(seconds=60)
            self.assertEqual(memory.recall(
                "working", "expire", 1601, "main_chat", domain_category="task"
            ), [])
            self.assertEqual(memory.summary(
                1601, "main_chat", domain_category="task"
            )["working"], 1)
            dry = memory.purge_expired_tasks(
                owner_id=1601, agent_id="main_chat", dry_run=True
            )
            self.assertEqual(dry["matched_ids"], [expired["id"]])
            self.assertEqual(dry["purged_ids"], [])
            with self.assertRaises(PermissionError):
                memory.purge_expired_tasks(
                    owner_id=1601, agent_id="main_chat", dry_run=False
                )
            result = memory.purge_expired_tasks(
                owner_id=1601, agent_id="main_chat", dry_run=False, confirm=True
            )
            self.assertEqual(result["purged_ids"], [expired["id"]])
            remaining_ids = [e["id"] for e in memory.memory.get("working")]
            self.assertIn(other_owner["id"], remaining_ids)
            self.assertIn(future["id"], remaining_ids)


class TestTrainingConsentAndAudit(unittest.TestCase):
    def test_per_entry_consent_grant_revoke_and_owner_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            entry = memory.store_personal_memory(
                "training consent test", owner_id=1701, agent_id="main_chat",
                cognitive_type="semantic",
            )
            self.assertIs(
                memory.memory.get("semantic")[0]["metadata"]["permissions"]["model_training"],
                False,
            )
            with self.assertRaises(PermissionError):
                memory.set_training_consent(
                    "semantic", entry["id"], owner_id=1702, grant=True
                )
            granted = memory.set_training_consent(
                "semantic", entry["id"], owner_id=1701,
                grant=True, reason="Explicit test opt-in",
            )
            permissions = granted["metadata"]["permissions"]
            self.assertIs(permissions["model_training"], True)
            self.assertEqual(permissions["training_consent"]["status"], "granted")
            self.assertEqual(
                permissions["training_consent"]["history"][-1]["actor_owner_id"],
                1701,
            )
            self.assertTrue(permissions["training_consent"]["history"][-1]["timestamp"])
            self.assertEqual(len(memory.list_training_eligible_entries(owner_id=1701)), 1)

            self.assertEqual(len(memory.recall(
                "semantic", "training", 1701, "main_chat"
            )), 1)
            revoked = memory.set_training_consent(
                "semantic", entry["id"], owner_id=1701,
                grant=False, reason="Explicit revocation",
            )
            self.assertIs(revoked["metadata"]["permissions"]["model_training"], False)
            self.assertEqual(
                revoked["metadata"]["permissions"]["training_consent"]["history"][-1]["action"],
                "revoked",
            )
            self.assertEqual(memory.list_training_eligible_entries(owner_id=1701), [])
            self.assertEqual(len(memory.recall(
                "semantic", "training", 1701, "main_chat"
            )), 1)

    def test_recall_is_independent_of_training_consent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            entry = memory.store_knowledge_memory(
                "knowledge remains recallable", owner_id=1801, agent_id="main_chat"
            )
            self.assertEqual(len(memory.recall(
                "semantic", "recallable", 1801, "main_chat", domain_category="knowledge"
            )), 1)
            memory.set_training_consent(
                "semantic", entry["id"], owner_id=1801, grant=True
            )
            self.assertEqual(len(memory.recall(
                "semantic", "recallable", 1801, "main_chat", domain_category="knowledge"
            )), 1)
            self.assertEqual(len(memory.list_training_eligible_entries(
                owner_id=1801, domain_category="knowledge"
            )), 1)
            memory.set_training_consent(
                "semantic", entry["id"], owner_id=1801, grant=False
            )
            self.assertEqual(len(memory.recall(
                "semantic", "recallable", 1801, "main_chat", domain_category="knowledge"
            )), 1)
            self.assertEqual(memory.list_training_eligible_entries(
                owner_id=1801, domain_category="knowledge"
            ), [])


if __name__ == "__main__":
    unittest.main()
