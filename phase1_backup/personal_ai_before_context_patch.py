import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from ai_core.inference import InferenceEngine
from knowledge.knowledge_retriever import KnowledgeRetriever
from knowledge.relevance_engine import RelevanceEngine
from learning.unknown_question_manager import UnknownQuestionManager
from memory.memory_store import MemoryStore
from agent.agent import PersonalAIAgent
from permissions.permission_manager import PermissionManager
from web_research.evidence import EvidenceCollector
from ai_core.gemini_client import GeminiAnswerClient


# =============================================
# CONVERSATION CONTEXT
# =============================================

class ConversationContext:
    """A bounded, sliding window of recent conversation turns.

    Stores at most *max_turns* (user, ai) pairs so that the AI can
    resolve follow-up questions like "Give me an example", "Explain
    that more simply", and "What are its advantages?".

    A turn is a pair of strings: (user_text, ai_text).
    """

    # Words and short phrases that strongly signal a follow-up
    # (anaphoric or elliptical) rather than an independent question.
    _FOLLOWUP_SIGNALS = (
        "it",
        "its",
        "that",
        "this",
        "them",
        "those",
        "these",
        "above",
        "previous",
        "example",
        "an example",
        "more",
        "more simply",
        "further",
        "simpler",
        "simply",
        "advantage",
        "advantages",
        "disadvantage",
        "disadvantages",
        "pros",
        "cons",
        "continue",
        "go on",
        "elaborate",
        "expand",
        "clarify",
        "difference",
        "compare",
    )

    def __init__(self, max_turns: int = 3):
        self._max_turns = max_turns          # keeps at most N (user, ai) pairs
        self._turns: list = []               # list of (user_text, ai_text)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_turn(self, user_text: str, ai_text: str) -> None:
        """Record a completed exchange and prune to the window size."""
        self._turns.append((str(user_text), str(ai_text)))
        if len(self._turns) > self._max_turns:
            self._turns = self._turns[-self._max_turns:]

    def clear(self) -> None:
        """Reset the context (called when the user starts a new chat)."""
        self._turns.clear()

    def needs_context(self, question: str) -> bool:
        """Return True if *question* looks like a follow-up.

        A question is treated as a follow-up when it is short (â‰¤ 8 words)
        and contains at least one anaphoric signal word/phrase, OR when it
        contains a signal phrase that explicitly refers back (e.g.
        "give me an example", "explain that").
        """
        if not self._turns:
            return False

        lower = question.lower().strip()
        words = lower.split()

        # Short questions with signal words are almost always follow-ups.
        for signal in self._FOLLOWUP_SIGNALS:
            if signal in lower:
                # Require the word to be surrounded by word-boundaries.
                # Simple check: split and look for exact token match, or
                # multi-word phrase contained in the sentence.
                if " " in signal:
                    if signal in lower:
                        return True
                else:
                    if signal in words:
                        return len(words) <= 12  # still short enough
        return False

    def build_context_prefix(self) -> str:
        """Return a compact, structured summary of recent turns.

        The prefix is prepended to the user question so the local model
        sees prior topic without receiving the full raw chat dump.
        Example output::

            [Previous context]
            User: What is a CPU?
            AI: CPU stands for ...
            [End context]
        """
        if not self._turns:
            return ""

        lines = ["[Previous context]"]
        for user_text, ai_text in self._turns:
            lines.append(f"User: {user_text}")
            # Truncate long AI answers to first 120 chars to stay concise.
            short_ai = ai_text[:120].rstrip()
            if len(ai_text) > 120:
                short_ai += "..."
            lines.append(f"AI: {short_ai}")
        lines.append("[End context]")
        return "\n".join(lines)


def _pairs_from_history(history: list, max_pairs: int = 3) -> list:
    """Convert GUI chat_history into (user_text, ai_text) turn pairs.

    ``history`` is a list of ``(sender, message)`` tuples where *sender*
    is either ``"You"`` or ``"Personal-AI"``.  Consecutive (You, AI)
    pairs are extracted in order from the *end* of the list.
    """
    pairs = []
    user_msg = None
    for sender, message in history:
        if sender == "You":
            user_msg = message
        elif sender == "Personal-AI" and user_msg is not None:
            pairs.append((user_msg, message))
            user_msg = None
    # Return only the most-recent max_pairs exchanges.
    return pairs[-max_pairs:]


class PersonalAI:

    def __init__(self):

        print("Initializing Personal AI...")

        self.inference = InferenceEngine()
        self.knowledge = KnowledgeRetriever()
        self.relevance = RelevanceEngine()
        self.unknown_questions = UnknownQuestionManager()
        self.memory = MemoryStore()
        self.permissions = PermissionManager()
        self.web_research = EvidenceCollector(max_pages=3)

        self.agent = PersonalAIAgent(
            self,
            self.permissions
        )

        # Bounded conversation-context window (max 3 exchanges = 6 turns).
        self.context = ConversationContext(max_turns=3)

        # Gemini client is initialized lazily when a normal answer is requested.
        self.gemini_client = None

        print("Personal AI ready.")

    # -----------------------------------------
    # MEMORY
    # -----------------------------------------

    def remember(self, key, value):
        self.memory.save_memory(key, value)

    def recall(self, key):
        return self.memory.get_memory(key)

    def forget(self, key):
        self.memory.delete_memory(key)

    # -----------------------------------------
    # CONTEXT
    # -----------------------------------------

    def clear_context(self) -> None:
        """Reset the conversation context (call on new chat)."""
        self.context.clear()

    # -----------------------------------------
    # QUESTION ROUTING
    # -----------------------------------------

    _RESEARCH_PREFIXES = (
        "search for ",
        "search ",
        "research ",
        "look up ",
        "lookup ",
        "find out ",
        "google ",
        "web search ",
    )

    _LOCAL_FORCE_PHRASES = (
        "don't search",
        "do not search",
        "without web",
        "without searching",
        "no web",
        "offline",
        "use local",
        "from memory",
    )

    _STUDY_SIGNALS = (
        "what is ", "what are ", "what was ", "what were ",
        "who is ", "who are ", "who was ",
        "where is ", "where are ",
        "when did ", "when was ", "when is ",
        "how does ", "how do ", "how is ", "how are ",
        "why does ", "why do ", "why is ", "why are ",
        "explain ", "define ", "describe ",
        "tell me about ", "teach me about ",
        "what does ", "what do ",
    )

    _GREETING_PATTERNS = (
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "good night", "how are you", "thanks",
        "thank you", "bye", "goodbye", "see you", "ok", "okay",
        "sure", "yes", "no", "yeah", "nah", "please", "sorry",
    )

    # Subset of greeting words that can open a compound social message such as
    # "Hi, how are you?" or "Hello! What's up?".  Closing words like "bye" and
    # "thanks" are intentionally absent â€” they don't open compound greetings.
    _GREETING_OPENERS = (
        "hello", "hi", "hey",
        "good morning", "good afternoon", "good evening", "good night",
    )

    # Social follow-up phrases that always make a compound opening a greeting,
    # even if they happen to start with a word that also appears in
    # _STUDY_SIGNALS (e.g. "how are" is both a study signal and social phrase).
    # These are matched against the rest of the message after the opener and
    # its punctuation separator have been stripped, before the study/research
    # check, so they take priority.
    _COMPOUND_SOCIAL_TAILS = (
        "how are you",
        "how are you doing",
        "how are you today",
        "how's it going",
        "how is it going",
        "how do you do",
        "what's up",
        "whats up",
        "what is up",
        "what's new",
        "whats new",
        "how have you been",
        "how've you been",
        "nice to meet you",
    )

    def _classify_question(self, question):
        """Decide whether a question should use local or research mode.

        Returns one of: 'local_forced', 'research_requested',
        'study', 'greeting', 'conversation'.
        """
        lower = question.lower().strip()

        # Explicit user overrides take priority.
        for phrase in self._LOCAL_FORCE_PHRASES:
            if phrase in lower:
                return "local_forced"

        for prefix in self._RESEARCH_PREFIXES:
            if lower.startswith(prefix):
                return "research_requested"

        # Short greetings and social messages â€” exact-match pass.
        stripped = lower.rstrip("!?., ")
        if stripped in self._GREETING_PATTERNS:
            return "greeting"

        # Compound greetings: "Hi, how are you?", "Hello! What's up?"
        # The opener must be immediately followed by a space, comma, or "!" so
        # that words like "high" or "history" are never confused with "hi".
        # If the remainder (after stripping trailing punctuation) matches a
        # known social tail the whole message is a greeting even when the tail
        # starts with a word that also appears in _STUDY_SIGNALS (e.g. "how
        # are").  Only if the tail is a substantive study/research request is
        # the opener ignored and the message routed normally.
        for opener in self._GREETING_OPENERS:
            if lower.startswith(opener):
                after = lower[len(opener):]
                if after and after[0] not in " ,!":
                    break  # e.g. "high", "history" â€” not a greeting opener
                rest = after.lstrip(" ,!")
                rest_bare = rest.rstrip("?!., ")
                # Social tails always win â€” check before study/research.
                is_social_tail = any(
                    rest_bare == tail or rest_bare.startswith(tail)
                    for tail in self._COMPOUND_SOCIAL_TAILS
                )
                if is_social_tail:
                    return "greeting"
                is_study = any(
                    rest.startswith(sig) for sig in self._STUDY_SIGNALS
                )
                is_research = any(
                    rest.startswith(pfx) for pfx in self._RESEARCH_PREFIXES
                )
                if not is_study and not is_research:
                    return "greeting"
                break  # opener matched but rest is substantive â€” route normally

        # Study-style factual questions.
        for signal in self._STUDY_SIGNALS:
            if lower.startswith(signal):
                return "study"

        return "conversation"

    def _answer_with_gemini(self, question, recent_history=None):
        """Generate a normal answer using Gemini with clearer API error messages."""
        contextual_question = self._with_context(question, recent_history)

        try:
            client = getattr(self, "gemini_client", None)
            if client is None:
                client = GeminiAnswerClient()
                self.gemini_client = client

            return client.generate_answer(contextual_question)

        except Exception as exc:
            error_text = str(exc)
            print(f"Gemini answer failed: {type(exc).__name__}: {error_text}")

            if (
                "RESOURCE_EXHAUSTED" in error_text
                or "quota exceeded" in error_text.lower()
                or "429" in error_text
            ):
                return (
                    "Gemini's API usage limit has been reached. "
                    "Please try again after the quota resets, or check your "
                    "usage and limits in Google AI Studio."
                )

            if "API_KEY_INVALID" in error_text or "API key not valid" in error_text:
                return (
                    "Gemini rejected the API key. Please check the "
                    "GEMINI_API_KEY setting in your local .env file."
                )

            return (
                "I couldn't get a response from Gemini right now. "
                "Please check the API connection and try again."
            )

    # -----------------------------------------
    # NORMAL ANSWER
    # -----------------------------------------

    def answer(self, question, recent_history=None):
        """Answer through Gemini by default, respecting explicit routing overrides."""
        question = str(question).strip()

        if not question:
            return "Please ask me something."

        mode = self._classify_question(question)

        # Explicit local override remains available.
        if mode == "local_forced":
            answer = self._answer_locally(
                self._with_context(question, recent_history)
            )
            self.context.add_turn(question, answer)
            return answer

        # Explicit research requests retain the existing permission checks.
        if mode == "research_requested":
            answer = self._answer_with_research(question)
            self.context.add_turn(question, answer)
            return answer

        # Greetings use Gemini but do not carry or update conversation context.
        if mode == "greeting":
            return self._answer_with_gemini(question)

        # All other normal chat and study questions use Gemini.
        answer = self._answer_with_gemini(question, recent_history)
        self.context.add_turn(question, answer)
        return answer
    # -----------------------------------------
    # CONTEXT HELPERS
    # -----------------------------------------

    def _with_context(self, question: str, recent_history=None) -> str:
        """Return *question* prefixed with recent context when appropriate.

        Context is injected only when:
        1. The question looks like a follow-up (anaphoric heuristic), AND
        2. There is at least one prior turn in the internal context window
           OR the caller supplied a non-empty recent_history.

        When both the internal window and the caller's history are
        available, the internal window (already summarised) takes
        priority to avoid sending duplicate content.
        """
        # Build context from caller-supplied history if the internal
        # window is still empty (e.g. first turn after reload).
        if not self.context._turns and recent_history:
            # Reconstruct the internal window from GUI history.
            pairs = _pairs_from_history(recent_history, self.context._max_turns)
            for u, a in pairs:
                self.context._turns.append((u, a))

        if not self.context.needs_context(question):
            return question

        prefix = self.context.build_context_prefix()
        if not prefix:
            return question

        return f"{prefix}\nUser question: {question}"

    # -----------------------------------------
    # ANSWER STRATEGIES
    # -----------------------------------------

    def _answer_greeting(self, question):
        """Respond naturally to greetings and social messages."""
        lower = question.lower().strip().rstrip("!?., ")

        greetings = {
            "hello": "Hello! How can I help you today?",
            "hi": "Hi there! What would you like to talk about?",
            "hey": "Hey! What's on your mind?",
            "good morning": "Good morning! How can I help you today?",
            "good afternoon": "Good afternoon! What can I do for you?",
            "good evening": "Good evening! How can I assist you?",
            "good night": "Good night! Let me know if you need anything before you go.",
            "how are you": "I'm doing well, thank you for asking! How can I help you?",
            "thanks": "You're welcome! Let me know if you need anything else.",
            "thank you": "You're welcome! Happy to help.",
            "bye": "Goodbye! Feel free to come back anytime.",
            "goodbye": "Goodbye! Have a great day.",
            "see you": "See you later! I'll be here whenever you need me.",
        }

        return greetings.get(lower, "I'm here to help! What would you like to know?")

    def _answer_from_knowledge(self, question):
        """Search the knowledge base and return a formatted answer if found."""
        results = self.knowledge.search(question)

        if not results:
            return None

        ranked = self.relevance.rank(question, results)

        best = ranked[0] if ranked else None

        if not best or best.get("relevance_score", 0) < self.relevance.MIN_CONFIDENCE:
            return None

        name = best.get("name", "")
        description = best.get("description", "")

        if not description:
            return None

        return f"{name}: {description}"

    def _answer_locally(self, question):
        """Generate a response using the local model."""
        try:
            generated = self.inference.generate(
                question,
                max_new_tokens=60
            )

            if generated and generated.strip():
                return generated.strip()

        except Exception as exc:
            print(f"Local inference failed: {type(exc).__name__}: {exc}")

        return (
            "I don't have enough information to answer that "
            "confidently right now. You could try asking a more "
            "specific question, or enable Web Research for me to "
            "search online sources."
        )

    def _answer_with_research(self, question):
        """Search the web for evidence and compose an answer."""
        if not self.permissions.is_allowed("Web Research"):
            return (
                "Web research is currently disabled. "
                "To search online sources, enable the "
                "Web Research permission in permissions settings."
            )

        try:
            evidence_records = self.web_research.collect(question)

            usable_records = [
                record for record in evidence_records
                if record.page_fetched
            ]

            if usable_records:
                from web_research.answer_composer import compose_answer

                formatted = compose_answer(question, usable_records)
                if formatted:
                    return formatted

        except Exception as exc:
            print(f"Web research failed: {type(exc).__name__}: {exc}")

        self.unknown_questions.add_question(question)

        return (
            "I couldn't collect enough usable web evidence to answer "
            "this question. I have added it to the learning queue. "
            "Check your connection or try again later."
        )

    # AGENT RESULT DISPLAY
    # -----------------------------------------

    def display_agent_results(self, results):

        for result in results:

            status = result.get("status")

            # BLOCKED
            if status == "blocked":

                print(
                    "Personal AI: "
                    f"{result.get('reason', 'Action blocked.')}"
                )

            # ERROR
            elif status == "error":

                print(
                    "Personal AI: "
                    f"{result.get('message', 'Action failed.')}"
                )

                output = result.get(
                    "output",
                    ""
                )

                if output:

                    print("\nProgram output:")
                    print(output)

            # SUCCESS
            elif status == "success":

                action = result.get("action")

                if action == "open_application":

                    print(
                        "Personal AI: "
                        f"Opened "
                        f"{result.get('application', 'application')}."
                    )

                elif action == "type_text":

                    print(
                        "Personal AI: "
                        "Text typed successfully."
                    )

                elif action == "press_key":

                    print(
                        "Personal AI: "
                        f"Pressed "
                        f"{result.get('key', 'key')}."
                    )

                # CREATE FOLDER
                elif action == "create_folder":

                    print(
                        "Personal AI: "
                        f"Folder created: "
                        f"{result.get('path', '')}"
                    )

                # CREATE FILE
                elif action == "create_file":

                    print(
                        "Personal AI: "
                        f"File created: "
                        f"{result.get('path', '')}"
                    )

                # WRITE FILE
                elif action == "write_file":

                    print(
                        "Personal AI: "
                        f"File written: "
                        f"{result.get('path', '')}"
                    )

                # READ FILE
                elif action == "read_file":

                    print(
                        "Personal AI:"
                    )

                    print(
                        result.get(
                            "content",
                            ""
                        )
                    )

                # RUN PYTHON
                elif action == "run_python":

                    print(
                        "Personal AI: "
                        "Python program executed successfully."
                    )

                    output = result.get(
                        "output",
                        ""
                    )

                    if output:

                        print("\nProgram output:")
                        print(output)

                    else:

                        print(
                            "Program produced no output."
                        )

                # WAIT
                elif action == "wait":

                    continue

            # UNKNOWN
            elif status == "unknown":

                print(
                    "Personal AI: "
                    f"{result.get('message', 'Unknown command.')}"
                )

    # -----------------------------------------
    # AGENT COMMAND DETECTION
    # -----------------------------------------

    def is_agent_command(self, question):

        command = question.lower().strip()

        prefixes = (
            "open ",
            "type ",
            "press ",
            "create project ",
            "create folder ",
            "create file ",
            "write file ",
            "read file ",
            "run python "
        )

        return command.startswith(prefixes)


# =============================================
# MAIN PROGRAM
# =============================================

if __name__ == "__main__":

    ai = PersonalAI()

    while True:

        question = input("\nYou: ").strip()

        # -----------------------------------------
        # EXIT
        # -----------------------------------------

        if question.lower() in {
            "exit",
            "quit"
        }:

            print(
                "Personal AI: Goodbye!"
            )

            break

        if not question:
            continue

        # -----------------------------------------
        # REMEMBER
        # -----------------------------------------

        if question.lower().startswith(
            "remember "
        ):

            content = question[9:].strip()

            if "=" in content:

                key, value = content.split(
                    "=",
                    1
                )

                ai.remember(
                    key.strip(),
                    value.strip()
                )

                print(
                    "Personal AI: "
                    "Memory saved."
                )

            else:

                print(
                    "Personal AI: "
                    "Use format: remember key=value"
                )

            continue

        # -----------------------------------------
        # FORGET
        # -----------------------------------------

        if question.lower().startswith(
            "forget "
        ):

            key = question[7:].strip()

            if key:

                ai.forget(key)

                print(
                    "Personal AI: "
                    f"Memory deleted: {key}"
                )

            continue

        # -----------------------------------------
        # RECALL
        # -----------------------------------------

        if question.lower().startswith(
            "recall "
        ):

            key = question[7:].strip()

            value = ai.recall(key)

            if value is not None:

                print(
                    f"Personal AI: "
                    f"{key}: {value}"
                )

            else:

                print(
                    "Personal AI: "
                    "I don't have that memory."
                )

            continue

        # -----------------------------------------
        # ALLOW
        # -----------------------------------------

        if question.lower().startswith(
            "allow "
        ):

            resource = question[6:].strip()

            if resource:

                ai.permissions.allow(
                    resource
                )

                print(
                    "Personal AI: "
                    f"Permission granted for {resource}"
                )

            continue

        # -----------------------------------------
        # DENY
        # -----------------------------------------

        if question.lower().startswith(
            "deny "
        ):

            resource = question[5:].strip()

            if resource:

                ai.permissions.deny(
                    resource
                )

                print(
                    "Personal AI: "
                    f"Permission denied for {resource}"
                )

            continue

        # -----------------------------------------
        # AGENT COMMAND
        # -----------------------------------------

        if ai.is_agent_command(question):

            plan = ai.agent.plan(
                question
            )

            results = ai.agent.execute(
                plan
            )

            ai.display_agent_results(
                results
            )

            continue

        # -----------------------------------------
        # NORMAL AI QUESTION
        # -----------------------------------------

        print(
            f"\nPersonal AI: "
            f"{ai.answer(question)}"
        )




