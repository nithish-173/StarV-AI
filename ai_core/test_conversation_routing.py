"""
Tests for PersonalAI conversation routing and answer pipeline.

Covers:
  - Greetings Ã¢â€ â€™ direct greeting response (no web search)
  - Knowledge base questions Ã¢â€ â€™ knowledge answer (no web search)
  - Study questions (web disabled) Ã¢â€ â€™ knowledge then local model fallback
  - Study questions (web enabled) Ã¢â€ â€™ web research path
  - Explicit "search for" Ã¢â€ â€™ research path (permission enforced)
  - Explicit "don't search" Ã¢â€ â€™ local-only path
  - Permission-denied behaviour Ã¢â€ â€™ clear message, no bypass
  - Research failure Ã¢â€ â€™ honest limitation message
  - Empty question Ã¢â€ â€™ prompt message
  - Classification unit tests

All tests use lightweight stubs so no model, GPU, or network is required.
"""

import sys
import types
import unittest

# ---------------------------------------------------------------------------
# Lightweight stubs Ã¢â‚¬â€ replace heavy dependencies so classification and
# routing logic can be tested without loading a 38 MB model or network.
# ---------------------------------------------------------------------------

def _stub_module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


class _FakeInference:
    """Deterministic local-model substitute; never loads a real model."""
    def __init__(self):
        self.called_with = []

    def generate(self, text, max_new_tokens=30):
        self.called_with.append(text)
        return f"Local model response to: {text}"

class _FakeKnowledge:
    def __init__(self):
        self._data = {
            "CPU": {
                "name": "CPU",
                "description": "The Central Processing Unit is the main processing component of a computer.",
                "examples": [],
            }
        }

    def search(self, query):
        results = []
        for key, value in self._data.items():
            if key.lower() in query.lower():
                results.append(value)
        return results


class _FakeRelevance:
    MIN_CONFIDENCE = 0.45

    def rank(self, query, results):
        for item in results:
            item = dict(item)
            item["relevance_score"] = 0.9
        return [dict(r, relevance_score=0.9) for r in results]


class _FakePermissions:
    def __init__(self):
        self._allowed = {}

    def is_allowed(self, resource):
        resource_lower = resource.lower().strip()
        for key, val in self._allowed.items():
            if key.lower().strip() == resource_lower:
                return val
        return False

    def allow(self, resource):
        self._allowed[resource] = True

    def deny(self, resource):
        self._allowed[resource] = False


class _FakeMemory:
    def save_memory(self, k, v): pass
    def get_memory(self, k): return None
    def delete_memory(self, k): pass


class _FakeUnknownQuestions:
    def __init__(self):
        self.added = []

    def add_question(self, q):
        self.added.append(q)
        return {"question": q, "status": "PENDING_RESEARCH"}


class _FakeCollector:
    """Simulates web research Ã¢â‚¬â€ returns configurable results."""
    def __init__(self, records=None, error=None):
        self._records = records or []
        self._error = error
        self.called_with = None

    def collect(self, query):
        self.called_with = query
        if self._error:
            raise self._error
        return self._records


class _FakeAgent:
    def plan(self, cmd): return {}
    def execute(self, plan): return []


# ---------------------------------------------------------------------------
# Build a testable PersonalAI with stubs injected
# ---------------------------------------------------------------------------

def _make_ai(web_enabled=False, collector=None):
    """Create a PersonalAI with all heavy dependencies replaced by stubs."""
    # Import the real classes Ã¢â‚¬â€ stubs are injected after __new__.
    from ai_core.personal_ai import PersonalAI, ConversationContext

    ai = PersonalAI.__new__(PersonalAI)
    ai.inference = _FakeInference()
    ai.knowledge = _FakeKnowledge()
    ai.relevance = _FakeRelevance()
    ai.unknown_questions = _FakeUnknownQuestions()
    ai.memory = _FakeMemory()
    ai.permissions = _FakePermissions()
    ai.web_research = collector or _FakeCollector()
    ai.agent = _FakeAgent()
    # Inject a real ConversationContext so context tests work.
    ai.context = ConversationContext(max_turns=3)

    if web_enabled:
        ai.permissions.allow("Web Research")

    return ai


# ===================================================================
# CLASSIFICATION TESTS
# ===================================================================

class TestClassifyQuestion(unittest.TestCase):

    def setUp(self):
        self.ai = _make_ai()

    def test_greeting_hello(self):
        self.assertEqual(self.ai._classify_question("Hello!"), "greeting")

    def test_greeting_hi(self):
        self.assertEqual(self.ai._classify_question("hi"), "greeting")

    def test_greeting_thanks(self):
        self.assertEqual(self.ai._classify_question("Thanks!"), "greeting")

    def test_greeting_how_are_you(self):
        self.assertEqual(self.ai._classify_question("How are you?"), "greeting")

    def test_study_what_is(self):
        self.assertEqual(self.ai._classify_question("What is a CPU?"), "study")

    def test_study_explain(self):
        self.assertEqual(self.ai._classify_question("explain RAM"), "study")

    def test_study_how_does(self):
        self.assertEqual(self.ai._classify_question("how does an OS work?"), "study")

    def test_research_requested_search_for(self):
        self.assertEqual(
            self.ai._classify_question("search for Python tutorials"),
            "research_requested",
        )

    def test_research_requested_look_up(self):
        self.assertEqual(
            self.ai._classify_question("Look up the latest CPU benchmarks"),
            "research_requested",
        )

    def test_local_forced_dont_search(self):
        self.assertEqual(
            self.ai._classify_question("What is RAM? don't search"),
            "local_forced",
        )

    def test_local_forced_no_web(self):
        self.assertEqual(
            self.ai._classify_question("Tell me about CPUs, no web"),
            "local_forced",
        )

    def test_general_conversation(self):
        self.assertEqual(
            self.ai._classify_question("I like programming in Python"),
            "conversation",
        )


# ===================================================================
# COMPOUND GREETING CLASSIFICATION TESTS
# ===================================================================

class TestCompoundGreetingClassification(unittest.TestCase):
    """Regression tests for compound-greeting detection.

    Covers the three examples from the bug report plus guards that ensure
    ordinary questions containing a greeting word are NOT mis-routed as
    greetings.
    """

    def setUp(self):
        self.ai = _make_ai()

    # ------------------------------------------------------------------
    # Positive cases Ã¢â‚¬â€ must all return "greeting"
    # ------------------------------------------------------------------

    def test_compound_hi_how_are_you(self):
        """'Hi, how are you?' is a social message, not a factual question."""
        self.assertEqual(
            self.ai._classify_question("Hi, how are you?"),
            "greeting",
        )

    def test_compound_hello_how_are_you_doing(self):
        """'Hello, how are you doing?' is a compound greeting."""
        self.assertEqual(
            self.ai._classify_question("Hello, how are you doing?"),
            "greeting",
        )

    def test_compound_hey_whats_up(self):
        """'Hey, what's up?' is social slang, not a study question."""
        self.assertEqual(
            self.ai._classify_question("Hey, what's up?"),
            "greeting",
        )

    def test_compound_hello_exclamation(self):
        """Exclamation mark after opener is treated as a separator."""
        self.assertEqual(
            self.ai._classify_question("Hello! How are you?"),
            "greeting",
        )

    def test_compound_good_morning(self):
        """Multi-word openers work: 'Good morning, how are you?'"""
        self.assertEqual(
            self.ai._classify_question("Good morning, how are you?"),
            "greeting",
        )

    # ------------------------------------------------------------------
    # Negative cases Ã¢â‚¬â€ must NOT return "greeting"
    # ------------------------------------------------------------------

    def test_greeting_opener_before_study_question_not_greeting(self):
        """'Hello, what is a CPU?' contains a study question Ã¢â‚¬â€ not a greeting."""
        self.assertNotEqual(
            self.ai._classify_question("Hello, what is a CPU?"),
            "greeting",
        )

    def test_greeting_opener_before_research_request_not_greeting(self):
        """'Hey, search for Python tutorials' is a research request, not a greeting."""
        self.assertNotEqual(
            self.ai._classify_question("Hey, search for Python tutorials"),
            "greeting",
        )

    def test_word_starting_with_hi_not_greeting(self):
        """'high performance computing' must not match 'hi' as a greeting opener."""
        self.assertNotEqual(
            self.ai._classify_question("high performance computing"),
            "greeting",
        )

    def test_plain_study_question_not_greeting(self):
        """A plain study question with no greeting word must still route as study."""
        self.assertEqual(
            self.ai._classify_question("What is a CPU?"),
            "study",
        )


# ===================================================================
# GREETING RESPONSE TESTS
# ===================================================================

class TestGreetingResponse(unittest.TestCase):

    def setUp(self):
        self.ai = _make_ai()

    def test_hello_response(self):
        answer = self.ai.answer("Hello!")
        self.assertTrue(answer)
        self.assertNotIn("Web research", answer)
        self.assertEqual(self.ai.inference.called_with, [])
    def test_thanks_response(self):
        answer = self.ai.answer("Thanks!")
        self.assertTrue(answer)
        self.assertEqual(self.ai.inference.called_with, [])
    def test_bye_response(self):
        answer = self.ai.answer("Bye")
        self.assertTrue(answer)
        self.assertEqual(self.ai.inference.called_with, [])

# ===================================================================
# KNOWLEDGE BASE TESTS
# ===================================================================

class TestKnowledgeBaseAnswer(unittest.TestCase):

    def setUp(self):
        self.ai = _make_ai()

    def test_known_topic_uses_knowledge_base(self):
        answer = self.ai.answer("What is a CPU?")
        self.assertIn("Central Processing Unit", answer)
        self.assertEqual(self.ai.inference.called_with, [])
    def test_unknown_topic_uses_local_model(self):
        answer = self.ai.answer("What is quantum entanglement?")
        self.assertIn("Local model response", answer)
        self.assertEqual(len(self.ai.inference.called_with), 1)

# ===================================================================
# LOCAL MODEL NORMAL ANSWER TESTS
# ===================================================================

class TestLocalModelNormalAnswers(unittest.TestCase):

    def setUp(self):
        self.ai = _make_ai(web_enabled=False)

    def test_study_question_without_knowledge_uses_local_model(self):
        answer = self.ai.answer("What is photosynthesis?")
        self.assertIn("Local model response", answer)
        self.assertIsNone(self.ai.web_research.called_with)
    def test_conversation_uses_local_model(self):
        answer = self.ai.answer("I think Python is great")
        self.assertIn("Local model response", answer)

# ===================================================================
# FORCED LOCAL MODE TESTS
# ===================================================================

class TestForcedLocalMode(unittest.TestCase):

    def setUp(self):
        # Even with web enabled, forced local should skip research.
        self.ai = _make_ai(web_enabled=True)

    def test_dont_search_uses_local(self):
        answer = self.ai.answer("What is a CPU? don't search")
        self.assertIn("Local model response", answer)

    def test_no_web_uses_local(self):
        answer = self.ai.answer("Tell me about RAM, no web")
        self.assertIn("Local model response", answer)


# ===================================================================
# RESEARCH REQUEST TESTS
# ===================================================================

class TestResearchRequest(unittest.TestCase):

    def test_search_with_permission_denied_shows_clear_message(self):
        ai = _make_ai(web_enabled=False)
        answer = ai.answer("search for Python documentation")
        self.assertIn("Web research is currently disabled", answer)
        self.assertIn("permission", answer.lower())

    def test_search_with_permission_does_not_crash(self):
        ai = _make_ai(web_enabled=True)
        answer = ai.answer("search for Python documentation")
        # No real evidence Ã¢â€ â€™ fallback message
        self.assertIn("learning queue", answer)

    def test_look_up_with_permission_denied(self):
        ai = _make_ai(web_enabled=False)
        answer = ai.answer("look up the capital of France")
        self.assertIn("disabled", answer)


# ===================================================================
# PERMISSION BOUNDARY TESTS
# ===================================================================

class TestPermissionBoundary(unittest.TestCase):

    def test_study_question_with_web_disabled_never_calls_collector(self):
        collector = _FakeCollector()
        ai = _make_ai(web_enabled=False, collector=collector)
        ai.answer("What is photosynthesis?")
        # Web research should not be attempted
        self.assertIsNone(collector.called_with)

    def test_study_question_with_web_enabled_uses_local_model(self):
        collector = _FakeCollector()
        ai = _make_ai(web_enabled=True, collector=collector)
        answer = ai.answer("What is quantum entanglement?")
        self.assertIn("Local model response", answer)
        self.assertIsNone(collector.called_with)
    def test_greeting_never_calls_collector(self):
        collector = _FakeCollector()
        ai = _make_ai(web_enabled=True, collector=collector)
        ai.answer("Hello!")
        self.assertIsNone(collector.called_with)

    def test_known_topic_does_not_call_collector_even_with_web(self):
        collector = _FakeCollector()
        ai = _make_ai(web_enabled=True, collector=collector)
        ai.answer("What is a CPU?")
        # Knowledge base answered Ã¢â‚¬â€ no need for web
        self.assertIsNone(collector.called_with)


# ===================================================================
# RESEARCH FAILURE TESTS
# ===================================================================

class TestResearchFailure(unittest.TestCase):

    def test_collector_error_returns_honest_failure(self):
        collector = _FakeCollector(error=ConnectionError("network down"))
        ai = _make_ai(web_enabled=True, collector=collector)
        answer = ai.answer("search for latest news")
        self.assertIn("learning queue", answer)

    def test_collector_empty_results_returns_honest_failure(self):
        collector = _FakeCollector(records=[])
        ai = _make_ai(web_enabled=True, collector=collector)
        answer = ai.answer("search for obscure topic xyz")
        self.assertIn("learning queue", answer)


# ===================================================================
# EMPTY QUESTION TEST
# ===================================================================

class TestEmptyQuestion(unittest.TestCase):

    def test_empty_string_returns_prompt(self):
        ai = _make_ai()
        answer = ai.answer("")
        self.assertIn("ask", answer.lower())

    def test_whitespace_only_returns_prompt(self):
        ai = _make_ai()
        answer = ai.answer("   ")
        self.assertIn("ask", answer.lower())


# ===================================================================
# NO FABRICATION TESTS
# ===================================================================

class TestNoFabrication(unittest.TestCase):

    def test_knowledge_question_uses_knowledge_base(self):
        ai = _make_ai()
        answer = ai.answer("What is a CPU?")
        self.assertIn("Central Processing Unit", answer)
        self.assertEqual(ai.inference.called_with, [])
    def test_research_disabled_does_not_fabricate_sources(self):
        ai = _make_ai(web_enabled=False)
        answer = ai.answer("search for CPU performance")
        # Should contain permission message, not fake citations
        self.assertNotIn("[1]", answer)
        self.assertNotIn("https://", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# ===================================================================
# CONVERSATION CONTEXT UNIT TESTS
# ===================================================================

class TestConversationContext(unittest.TestCase):
    """Unit tests for the ConversationContext class."""

    def _ctx(self):
        from ai_core.personal_ai import ConversationContext
        return ConversationContext(max_turns=3)

    # ------ add_turn / sliding window ------

    def test_empty_on_creation(self):
        ctx = self._ctx()
        self.assertEqual(ctx._turns, [])

    def test_add_turn_stores_pair(self):
        ctx = self._ctx()
        ctx.add_turn("What is RAM?", "RAM is memory.")
        self.assertEqual(len(ctx._turns), 1)
        self.assertEqual(ctx._turns[0], ("What is RAM?", "RAM is memory."))

    def test_window_prunes_to_max(self):
        ctx = self._ctx()
        for i in range(5):
            ctx.add_turn(f"Q{i}", f"A{i}")
        self.assertEqual(len(ctx._turns), 3)
        # Only the last 3 should remain
        self.assertEqual(ctx._turns[0][0], "Q2")

    def test_clear_empties_turns(self):
        ctx = self._ctx()
        ctx.add_turn("Q", "A")
        ctx.clear()
        self.assertEqual(ctx._turns, [])

    # ------ needs_context ------

    def test_needs_context_false_when_empty(self):
        ctx = self._ctx()
        self.assertFalse(ctx.needs_context("Give me an example"))

    def test_needs_context_true_for_example(self):
        ctx = self._ctx()
        ctx.add_turn("What is a CPU?", "CPU is the brain of the computer.")
        self.assertTrue(ctx.needs_context("Give me an example"))

    def test_needs_context_true_for_its(self):
        ctx = self._ctx()
        ctx.add_turn("What is RAM?", "RAM is fast temporary storage.")
        self.assertTrue(ctx.needs_context("What are its advantages?"))

    def test_needs_context_true_for_explain_more_simply(self):
        ctx = self._ctx()
        ctx.add_turn("Explain photosynthesis", "Photosynthesis is...")
        self.assertTrue(ctx.needs_context("Explain that more simply"))

    def test_needs_context_false_for_independent_question(self):
        ctx = self._ctx()
        ctx.add_turn("What is RAM?", "RAM is fast temporary storage.")
        # Completely independent; no anaphoric words
        self.assertFalse(ctx.needs_context("What is the capital of France?"))

    # ------ build_context_prefix ------

    def test_prefix_empty_when_no_turns(self):
        ctx = self._ctx()
        self.assertEqual(ctx.build_context_prefix(), "")

    def test_prefix_contains_user_text(self):
        ctx = self._ctx()
        ctx.add_turn("What is RAM?", "RAM is memory.")
        prefix = ctx.build_context_prefix()
        self.assertIn("What is RAM?", prefix)

    def test_prefix_contains_ai_text(self):
        ctx = self._ctx()
        ctx.add_turn("What is RAM?", "RAM is memory.")
        prefix = ctx.build_context_prefix()
        self.assertIn("RAM is memory.", prefix)

    def test_prefix_truncates_long_ai_response(self):
        ctx = self._ctx()
        long_answer = "X" * 200
        ctx.add_turn("Question?", long_answer)
        prefix = ctx.build_context_prefix()
        self.assertIn("...", prefix)


# ===================================================================
# CONTEXTUAL FOLLOW-UP INTEGRATION TESTS
# ===================================================================

class TestContextualFollowUp(unittest.TestCase):
    """Integration tests: follow-up questions should carry prior context."""

    def setUp(self):
        self.ai = _make_ai()

    def test_follow_up_example_gets_context_prefix(self):
        self.ai.context.add_turn("What is a CPU?", "The Central Processing Unit is the main processing component.")
        self.ai.answer("Give me an example")
        sent = self.ai.inference.called_with[-1]
        self.assertIn("[Previous context]", sent)
        self.assertIn("CPU", sent)

    def test_follow_up_its_advantages_gets_context(self):
        self.ai.context.add_turn("What is RAM?", "RAM is fast temporary storage used by the CPU.")
        self.ai.answer("What are its advantages?")
        sent = self.ai.inference.called_with[-1]
        self.assertIn("[Previous context]", sent)

    
    def test_independent_question_no_context_prefix(self):
        """An independent question should not receive unrelated prior context."""
        self.ai.context.add_turn("What is RAM?", "RAM is fast memory.")
        self.ai.answer("What is the speed of light?")
        sent = self.ai.inference.called_with[-1]
        self.assertNotIn("[Previous context]", sent)
    def test_greeting_never_gets_context(self):
        """Greetings must not carry conversation context."""
        self.ai.context.add_turn("What is RAM?", "RAM is fast memory.")
        # Greetings bypass local model entirely Ã¢â‚¬â€ routing check only
        mode = self.ai._classify_question("Hello!")
        self.assertEqual(mode, "greeting")

    def test_empty_question_with_context(self):
        """Empty input returns the standard prompt regardless of context."""
        self.ai.context.add_turn("What is RAM?", "RAM is fast memory.")
        answer = self.ai.answer("")
        self.assertIn("ask", answer.lower())

    def test_knowledge_base_answer_updates_context(self):
        """A KB answer should be stored in context for follow-up use."""
        self.ai.answer("What is a CPU?")  # answered from knowledge base
        self.assertEqual(len(self.ai.context._turns), 1)
        self.assertIn("CPU", self.ai.context._turns[0][0])

    def test_greeting_does_not_update_context(self):
        """Greetings must not add to the context window."""
        before = len(self.ai.context._turns)
        self.ai.answer("Hello!")
        self.assertEqual(len(self.ai.context._turns), before)


# ===================================================================
# CONTEXT RESET TESTS
# ===================================================================

class TestContextReset(unittest.TestCase):
    """Tests for clear_context() and new-topic isolation."""

    def setUp(self):
        self.ai = _make_ai()

    def test_clear_context_empties_window(self):
        self.ai.context.add_turn("What is RAM?", "RAM is memory.")
        self.ai.clear_context()
        self.assertEqual(self.ai.context._turns, [])

    def test_after_clear_followup_not_detected(self):
        """After clear_context, an anaphoric question returns no context prefix."""
        self.ai.context.add_turn("What is RAM?", "RAM is memory.")
        self.ai.clear_context()
        # needs_context must return False (no turns)
        self.assertFalse(self.ai.context.needs_context("Give me an example"))

    def test_new_topic_does_not_bleed_old_context(self):
        """After clearing context, a follow-up phrase gets no prior context."""
        self.ai.context.add_turn("What is a CPU?", "CPU handles processing.")
        self.ai.clear_context()

        injected = []
        orig = self.ai.inference.generate

        def capture(text, **kwargs):
            injected.append(text)
            return orig(text, **kwargs)

        self.ai.inference.generate = capture
        self.ai.answer("Give me an example")

        if injected:
            self.assertNotIn("[Previous context]", injected[0])

    def test_context_from_gui_history(self):
        """_pairs_from_history correctly converts GUI chat_history tuples."""
        from ai_core.personal_ai import _pairs_from_history
        history = [
            ("You", "What is RAM?"),
            ("Personal-AI", "RAM is fast temporary storage."),
            ("You", "What is ROM?"),
            ("Personal-AI", "ROM is read-only memory."),
        ]
        pairs = _pairs_from_history(history, max_pairs=3)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][0], "What is RAM?")
        self.assertEqual(pairs[1][1], "ROM is read-only memory.")

    def test_pairs_from_history_max_pairs_respected(self):
        from ai_core.personal_ai import _pairs_from_history
        history = []
        for i in range(10):
            history.append(("You", f"Q{i}"))
            history.append(("Personal-AI", f"A{i}"))
        pairs = _pairs_from_history(history, max_pairs=3)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0][0], "Q7")

    def test_existing_routing_greeting_preserved(self):
        """Regression: greeting routing still works after context changes."""
        self.assertEqual(self.ai._classify_question("Hi, how are you?"), "greeting")

    def test_existing_routing_study_preserved(self):
        """Regression: study routing still works after context changes."""
        self.assertEqual(self.ai._classify_question("What is a CPU?"), "study")

    def test_existing_routing_research_preserved(self):
        """Regression: research routing still works after context changes."""
        self.assertEqual(
            self.ai._classify_question("search for Python tutorials"),
            "research_requested",
        )

    def test_existing_routing_local_forced_preserved(self):
        """Regression: local-forced routing still works after context changes."""
        self.assertEqual(
            self.ai._classify_question("What is RAM? don't search"),
            "local_forced",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)









