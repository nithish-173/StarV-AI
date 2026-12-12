import ast
import html
import operator
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from ai_core.inference import (
    InferenceEngine,
    SILVER_V4_1_MODEL_PATH,
    SILVER_V4_2_MODEL_PATH,
    STARV_BPE_V5_MODEL_PATH,
)
from knowledge.knowledge_retriever import KnowledgeRetriever
from knowledge.rag_graph_engine import RAGGraphEngine
from knowledge.relevance_engine import RelevanceEngine
from learning.unknown_question_manager import UnknownQuestionManager
from memory.memory_store import MemoryStore
from agent.agent import StarVAgent
from permissions.permission_manager import PermissionManager
from security.security_manager import SecurityManager
from web_research.evidence import EvidenceCollector
from web_research.unknown_thinking_pipeline import UnknownQuestionThinkingPipeline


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

        A question is treated as a follow-up when it is short (Ã¢â€°Â¤ 8 words)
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


class StarV:

    def __init__(self):

        print("Initializing StarV...")

        if STARV_BPE_V5_MODEL_PATH.is_file():
            self.inference = InferenceEngine(version="bpe-v5")
        elif SILVER_V4_2_MODEL_PATH.is_file():
            self.inference = InferenceEngine(version="silver-4")
        elif SILVER_V4_1_MODEL_PATH.is_file():
            self.inference = InferenceEngine(version="silver-3")
        else:
            self.inference = InferenceEngine()

        import os
        import sys
        from pathlib import Path
        from ai_core.ollama_client import OllamaClient

        in_pytest = "pytest" in sys.modules or bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if not in_pytest:
            try:
                from dotenv import load_dotenv

                load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
            except Exception:
                pass

        self.ollama = OllamaClient()
        raw_use_ollama = os.environ.get("STARV_USE_OLLAMA", "").strip().lower()
        if in_pytest:
            self.use_ollama = False
        elif raw_use_ollama in {"1", "true", "yes", "on"}:
            self.use_ollama = True
        elif raw_use_ollama in {"0", "false", "no", "off"}:
            self.use_ollama = False
        else:
            self.use_ollama = bool(
                self.ollama.is_available() and self.ollama.model
            )
        self.knowledge = KnowledgeRetriever()
        self.relevance = RelevanceEngine()
        self.rag_graph = RAGGraphEngine(knowledge=self.knowledge)
        self.unknown_questions = UnknownQuestionManager()
        self.memory = MemoryStore()
        self.permissions = PermissionManager()
        self.security_manager = SecurityManager()
        self.web_research = EvidenceCollector(max_pages=3)
        from web_research.realtime_data import RealTimeDataProvider
        from web_research.maps_and_tracking import GoogleMapsConnector, LiveDataTracker
        from integrations.supabase_langchain import SupabaseConnector
        from tools.vision_desktop_browser import BrowserController, DesktopController, ScreenObserver
        from ai_core.research_and_multimodal_agent import AstraMultimodalAgent, ClaudeStyleResearchAgent

        self.realtime_data = RealTimeDataProvider()
        self.maps = GoogleMapsConnector()
        self.supabase = SupabaseConnector()
        self.live_tracker = LiveDataTracker(
            realtime_provider=self.realtime_data,
            maps_connector=self.maps,
            supabase_connector=self.supabase,
        )
        self.screen_observer = ScreenObserver(permissions=self.permissions)
        self.desktop_controller = DesktopController(permissions=self.permissions)
        self.browser_controller = BrowserController(permissions=self.permissions)
        self.claude_research = ClaudeStyleResearchAgent(
            evidence_collector=self.web_research,
            realtime_provider=self.realtime_data,
            maps_connector=self.maps,
            ollama_client=self.ollama if getattr(self, "use_ollama", False) else None,
        )
        self.astra_agent = AstraMultimodalAgent(
            screen_observer=self.screen_observer,
            live_tracker=self.live_tracker,
            research_agent=self.claude_research,
            desktop_controller=self.desktop_controller,
            browser_controller=self.browser_controller,
        )
        self.unknown_thinking = UnknownQuestionThinkingPipeline(
            unknown_questions=self.unknown_questions,
            knowledge_retriever=self.knowledge,
            knowledge_graph=self.rag_graph.graph,
        )

        self.agent = StarVAgent(
            self,
            self.permissions,
            security_manager=self.security_manager
        )

        # Bounded conversation-context window (max 3 exchanges = 6 turns).
        self.context = ConversationContext(max_turns=3)

        print("StarV ready.")

    def reload_knowledge(self):
        """Reload curated/learned knowledge and connected KnowledgeGraph edges."""
        rag_graph = getattr(self, "rag_graph", None)
        if rag_graph is not None and hasattr(rag_graph, "reload"):
            rag_graph.reload()
        elif hasattr(self.knowledge, "reload"):
            self.knowledge.reload()
        thinking = getattr(self, "unknown_thinking", None)
        if thinking is not None:
            thinking.knowledge_retriever = self.knowledge
            if rag_graph is not None:
                thinking.knowledge_graph = rag_graph.graph

    # -----------------------------------------
    # OLLAMA LOCAL LLM INTEGRATION
    # -----------------------------------------

    def ollama_status(self, force_refresh: bool = False) -> dict:
        """Return live local Ollama daemon status and active StarV toggle state."""
        ollama_client = getattr(self, "ollama", None)
        if ollama_client is None:
            return {
                "enabled": False,
                "available": False,
                "host": "http://127.0.0.1:11434",
                "version": None,
                "selected_model": None,
                "models": [],
                "model_count": 0,
                "error": "Ollama client is not initialized.",
            }
        status = ollama_client.status(force_refresh=force_refresh)
        status["enabled"] = bool(getattr(self, "use_ollama", False))
        return status

    def configure_ollama(
        self,
        enabled: bool | None = None,
        model: str | None = None,
        host: str | None = None,
    ) -> dict:
        """Configure local Ollama usage, host, and preferred latest model."""
        if enabled is not None:
            self.use_ollama = bool(enabled)
        ollama_client = getattr(self, "ollama", None)
        if ollama_client is None:
            from ai_core.ollama_client import OllamaClient

            ollama_client = OllamaClient(host=host, model=model)
            self.ollama = ollama_client
        else:
            ollama_client.configure(host=host, model=model)
        return self.ollama_status(force_refresh=True)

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

    def clear_context(self, conversation_context=None) -> None:
        """Reset a specific conversation context or the default CLI context."""
        context = (
            conversation_context
            if conversation_context is not None
            else self.context
        )
        context.clear()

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
        "வணக்கம்", "நன்றி", "நலமா", "எப்படி இருக்கீங்க", "காலை வணக்கம்", "மாலை வணக்கம்",
        "vanakkam", "nandri", "nalama", "epdi irukinga", "eppadi irukkeenga", "epdi iruka",
    )

    # Subset of greeting words that can open a compound social message such as
    # "Hi, how are you?" or "Hello! What's up?".  Closing words like "bye" and
    # "thanks" are intentionally absent Ã¢â‚¬â€ they don't open compound greetings.
    _GREETING_OPENERS = (
        "hello", "hi", "hey", "வணக்கம்", "vanakkam",
        "good morning", "good afternoon", "good evening", "good night",
    )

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
        "epdi irukinga",
        "eppadi irukkeenga",
        "epdi iruka",
        "nalama",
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

        # Short greetings and social messages Ã¢â‚¬â€ exact-match pass.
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
                    break  # e.g. "high", "history" Ã¢â‚¬â€ not a greeting opener
                rest = after.lstrip(" ,!")
                rest_bare = rest.rstrip("?!., ")
                # Social tails always win Ã¢â‚¬â€ check before study/research.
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
                break  # opener matched but rest is substantive Ã¢â‚¬â€ route normally

        # Study-style factual questions.
        rt_provider = getattr(self, "realtime_data", None)
        if rt_provider is not None and rt_provider.classify_realtime_category(question) is not None:
            return "realtime_online"

        for signal in self._STUDY_SIGNALS:
            if lower.startswith(signal):
                return "study"

        return "conversation"

    # NORMAL ANSWER
    # -----------------------------------------

    _KB_GROUNDING_STOPWORDS = frozenset({
        "what", "who", "whom", "whose", "how", "why", "when", "where", "which",
        "explain", "define", "describe", "write", "make", "give", "show", "tell",
        "list", "please", "crisp", "short", "brief", "concise", "simple",
        "one", "two", "three", "four", "five", "sentence", "sentences", "line",
        "lines", "answer", "reply", "english", "tamil", "tanglish", "example",
        "code", "program", "function", "script", "implement", "for", "and",
        "the", "with", "that", "this", "from", "are", "was", "were", "can",
        "could", "would", "should", "about", "into", "your", "you", "does",
        "did", "mean", "meaning", "difference", "between",
    })

    @classmethod
    def _is_kb_reference_relevant(cls, question: str, kb_answer: str) -> bool:
        """Return True only when local KB text covers the question's core topic terms."""
        q_low = str(question or "").lower()
        if any(
            marker in q_low
            for marker in ("write a ", "write ", "implement ", "code for ", "program to ", "script to ")
        ):
            return False
        q_terms = [
            tok for tok in re.findall(r"[a-z0-9]+|[\u0b80-\u0bff]+", q_low)
            if len(tok) >= 3 and tok not in cls._KB_GROUNDING_STOPWORDS and not tok.isdigit()
        ]
        if not q_terms:
            return False
        kb_tokens = set(re.findall(r"[a-z0-9]+|[\u0b80-\u0bff]+", str(kb_answer or "").lower()))
        matched = sum(1 for tok in set(q_terms) if tok in kb_tokens)
        unique_count = len(set(q_terms))
        required = unique_count if unique_count <= 2 else max(2, (unique_count + 1) // 2)
        return matched >= required

    def answer(
        self,
        question,
        recent_history=None,
        conversation_context=None,
        memory_context=None
    ):
        """Answer using local knowledge, the local model, or permitted research."""
        question = str(question).strip()

        if not question:
            return "Please ask me something."

        context = (
            conversation_context
            if conversation_context is not None
            else self.context
        )

        mode = self._classify_question(question)

        if mode == "local_forced":
            contextual_question = self._with_context(
                question, recent_history, context
            )
            contextual_question = self._with_memory_context(
                contextual_question, memory_context
            )
            answer = self._answer_locally(contextual_question)
            answer = self._format_code_blocks(question, answer)
            context.add_turn(question, answer)
            return answer

        if mode == "research_requested":
            answer = self._answer_with_research(question)
            answer = self._format_code_blocks(question, answer)
            context.add_turn(question, answer)
            return answer

        if mode == "realtime_online":
            answer = self._answer_realtime(question)
            answer = self._format_code_blocks(question, answer)
            context.add_turn(question, answer)
            return answer

        if mode == "greeting":
            return self._answer_greeting(question)

        identity_reply = self._answer_personal_or_identity(
            question, memory_context=memory_context
        )
        if identity_reply is not None:
            context.add_turn(question, identity_reply)
            return identity_reply

        math_reply = self._answer_math(question)
        if math_reply is not None:
            context.add_turn(question, math_reply)
            return math_reply

        kb_answer = self._answer_from_knowledge(question)

        if (
            getattr(self, "use_ollama", False)
            and getattr(self, "ollama", None) is not None
        ):
            contextual_question = self._with_context(
                question, recent_history, context
            )
            contextual_question = self._with_memory_context(
                contextual_question, memory_context
            )
            if kb_answer and self._is_kb_reference_relevant(question, kb_answer):
                contextual_question = (
                    f"{contextual_question}\n\n"
                    f"[Optional Local Knowledge Note]\n{kb_answer}"
                )
            ollama_answer = self._answer_via_ollama(contextual_question)
            if ollama_answer:
                answer = self._format_code_blocks(question, ollama_answer)
                context.add_turn(question, answer)
                return answer

        answer = kb_answer

        if answer is None:
            contextual_question = self._with_context(
                question, recent_history, context
            )
            contextual_question = self._with_memory_context(
                contextual_question, memory_context
            )
            answer = self._answer_locally(
                contextual_question,
                skip_ollama=True,
            )

        answer = self._format_code_blocks(question, answer)
        context.add_turn(question, answer)
        return answer

    @staticmethod
    def _infer_code_language(code_text, question=""):
        """Infer markdown fence language label from code syntax and question hints."""
        text = str(code_text or "")
        q_low = str(question or "").lower()
        low = text.lower()
        if "public class " in text or "system.out." in low:
            return "java"
        if "#include" in low or "std::" in text:
            return "cpp"
        if re.search(r"^\s*(?:def |import |from .+ import |class \w+\(?)", text, re.MULTILINE) or (
            "def " in text and "return " in text
        ):
            return "python"
        if re.search(r"^\s*(?:SELECT|INSERT|UPDATE|DELETE|CREATE TABLE)\b", text, re.IGNORECASE | re.MULTILINE):
            return "sql"
        if "console.log(" in low or re.search(r"^\s*(?:function |const |let )", text, re.MULTILINE):
            return "javascript"
        if "<html" in low or "<!doctype" in low:
            return "html"
        if text.lstrip().startswith("#!/bin/") or "bash" in q_low:
            return "bash"
        for lang in ("python", "java", "cpp", "c++", "javascript", "sql", "html", "css", "bash"):
            if lang in q_low:
                return "cpp" if lang == "c++" else lang
        return "code"

    @staticmethod
    def _looks_like_actual_code(snippet):
        """Return True only when snippet text exhibits genuine source-code, query, config, or shell syntax."""
        body = str(snippet or "").strip()
        if not body:
            return False
        code_signals = (
            r"^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*:",
            r"^\s*class\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?\s*:",
            r"^\s*(?:import\s+[A-Za-z_][\w.]*|from\s+[A-Za-z_][\w.]*\s+import\s+)",
            r"^\s*return\s+[A-Za-z0-9_(\[{'\"-]",
            r"^\s*public\s+(?:static\s+)?(?:class|void|int|String)\s+[A-Za-z_]\w*",
            r"#include\s*<[^>]+>|std::[A-Za-z_]\w*|System\.out\.|console\.log\s*\(",
            r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+[A-Za-z_]\w*\s*\(",
            r"^\s*(?:const|let|var)\s+[A-Za-z_]\w*\s*=\s*",
            r"^\s*(?:SELECT\b.+\bFROM\b|INSERT\s+INTO\b|UPDATE\b.+\bSET\b|DELETE\s+FROM\b|CREATE\s+TABLE\b)",
            r"^\s*#!/bin/|^\s*(?:curl|grep|find|git|pip|npm|python|pytest|uvicorn|ollama)\s+[-\w./]+",
            r"^\s*<(?:html|!DOCTYPE|head|body|div|script|style|span|form|table)\b[^>]*>",
            r"^\s*\{\s*\"[^\"]+\"\s*:",
            r"^\s*[A-Za-z_]\w*\s*\([^()\n]*\)\s*[:{;=]\s*$",
            r"^\s*[A-Za-z_]\w*\s*=\s*[^=\n]+;\s*$",
        )
        return any(re.search(pat, body, re.IGNORECASE | re.MULTILINE) for pat in code_signals)

    @classmethod
    def _sanitize_existing_code_fences(cls, question, text):
        """Keep genuine code inside fenced blocks; unwrap plain prose fenced mistakenly."""
        fence_re = re.compile(r"```([a-zA-Z0-9+#_-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
        explicit_non_code = {"text", "txt", "plain", "plaintext", "markdown", "md", "output"}
        explicit_code_langs = {
            "python", "py", "java", "cpp", "c++", "c", "csharp", "cs",
            "javascript", "js", "typescript", "ts", "jsx", "tsx", "html", "css",
            "sql", "bash", "sh", "zsh", "powershell", "ps1", "json", "yaml",
            "yml", "xml", "toml", "ini", "go", "rust", "rs", "ruby", "php",
        }

        def _replace(match):
            raw_lang = match.group(1).strip()
            body = match.group(2).strip("\r\n")
            low_lang = raw_lang.lower()
            if not body.strip():
                return ""
            is_code = cls._looks_like_actual_code(body)
            if low_lang in explicit_non_code:
                # Never box plain prose tagged as markdown/text; only keep unambiguous pure code.
                if not is_code or not re.match(r"^\s*(?:def |class |import |from \S+ import |public class |#include |SELECT |CREATE TABLE |function |<!DOCTYPE|#!/bin/)", body, re.IGNORECASE):
                    return body.strip()
            if not low_lang and not is_code:
                return body.strip()
            if low_lang in explicit_code_langs:
                return f"```{raw_lang}\n{body}\n```"
            if is_code:
                lang = raw_lang or cls._infer_code_language(body, question)
                return f"```{lang}\n{body}\n```"
            return body.strip()

        updated = fence_re.sub(_replace, text)
        return re.sub(r"\n{3,}", "\n\n", updated).strip()

    @classmethod
    def _deindent_prose(cls, text):
        """Prevent accidental 4-space indented prose from rendering as Markdown code boxes."""
        parts = re.split(r"(```.*?```)", str(text or ""), flags=re.DOTALL)
        for idx in range(0, len(parts), 2):
            lines = parts[idx].splitlines()
            cleaned_lines = [
                re.sub(r"^[ \t]{4,}(?=[A-Za-z\u0B80-\u0BFF])", "", line)
                if not re.match(r"^\s*(?:def|class|import|from|return|public|const|let|var|for|while|if)\b.*[(:{;=]", line)
                else line
                for line in lines
            ]
            parts[idx] = "\n".join(cleaned_lines)
        return "".join(parts)

    @classmethod
    def _format_code_blocks(cls, question, answer):
        """Split code snippets out of prose into fenced Markdown code blocks for UI CodeBox rendering."""
        text = str(answer or "")
        if not text.strip():
            return text
        if "```" in text:
            return cls._deindent_prose(cls._sanitize_existing_code_fences(question, text))

        # 1. Pure code responses
        pure_code_re = re.compile(
            r"^\s*(?:"
            r"def\s+[A-Za-z_]\w*\s*\(|"
            r"class\s+[A-Za-z_]\w*[:(\s]|"
            r"public\s+class\s+\w+|"
            r"#include\s*<|"
            r"(?:SELECT|CREATE\s+TABLE|INSERT\s+INTO)\b|"
            r"(?:function\s+[A-Za-z_]\w*\s*\(|const\s+[A-Za-z_]\w*\s*=|let\s+[A-Za-z_]\w*\s*=|export\s+(?:default\s+)?function\b)|"
            r"<!DOCTYPE\s+html|"
            r"<html\b|"
            r"(?:#!/bin/|find\s+\S+\s+-|ls\s+-\w+|grep\s+-)"
            r")",
            re.IGNORECASE,
        )
        if pure_code_re.match(text):
            lang = cls._infer_code_language(text, question)
            return f"```{lang}\n{text.strip()}\n```"

        # 2. Inline code embedded inside explanatory prose (e.g. "A minimal Hello World program is: public class Main { ... }")
        inline_java = re.search(
            r"(.*?)(?:A minimal Hello World program is:\s*|Example:\s*)?(public\s+class\s+[A-Za-z_]\w*\s*\{.*\}\s*\})(.*)",
            text,
            re.DOTALL,
        )
        if inline_java:
            before = inline_java.group(1).strip()
            code = inline_java.group(2).strip()
            if "\n" not in code and "{" in code and "}" in code:
                code = re.sub(r"\s*\{\s*", " {\n    ", code)
                code = re.sub(r";\s*", ";\n        ", code)
                code = re.sub(r"\n\s+\}", "\n}", code)
                code = re.sub(r"\s*\}\s*\}\s*$", "\n    }\n}", code).strip()
                code = re.sub(r"\{\n    ([^\n]*?)\{\n    ", "{\n    \\1{\n        ", code)
            after = inline_java.group(3).strip()
            prose_parts = [p for p in (before, after) if p]
            prose = "\n\n".join(prose_parts).strip()
            lang = cls._infer_code_language(code, question)
            fenced = f"```{lang}\n{code}\n```"
            return f"{prose}\n\n{fenced}" if prose else fenced

        inline_py = re.search(
            r"(.*?)(?:\n+|:\s+)(def\s+[A-Za-z_]\w*\s*\([^\n]*\):(?:\s|\n)+return\s+[^\n]+)(.*)",
            text,
            re.DOTALL,
        )
        if inline_py:
            before = inline_py.group(1).strip()
            code = inline_py.group(2).strip()
            after = inline_py.group(3).strip()
            prose = " ".join(p for p in (before, after) if p).strip()
            fenced = f"```python\n{code}\n```"
            return f"{prose}\n\n{fenced}" if prose else fenced

        return text


    @staticmethod
    def _with_memory_context(question, memory_context=None):
        """Add bounded, access-controlled long-term memory to local prompts."""
        if not isinstance(memory_context, str) or not memory_context.strip():
            return question

        memory_context = memory_context.strip()[:4000]

        return (
            "[Relevant long-term memory]\n"
            f"{memory_context}\n"
            "[End long-term memory]\n\n"
            f"{question}"
        )

    def _with_context(
        self,
        question: str,
        recent_history=None,
        conversation_context=None
    ) -> str:
        """Build context using the selected conversation's isolated history."""
        context = (
            conversation_context
            if conversation_context is not None
            else self.context
        )

        if not context._turns and recent_history:
            pairs = []

            if isinstance(recent_history, list):
                if all(isinstance(item, dict) for item in recent_history):
                    pending_user = None

                    for item in recent_history:
                        role = item.get("role")
                        content = str(item.get("content", ""))

                        if role == "user":
                            pending_user = content
                        elif role == "assistant" and pending_user is not None:
                            pairs.append((pending_user, content))
                            pending_user = None
                else:
                    try:
                        pairs = _pairs_from_history(
                            recent_history,
                            context._max_turns
                        )
                    except (TypeError, ValueError):
                        pairs = []

            for user_text, ai_text in pairs[-context._max_turns:]:
                context.add_turn(user_text, ai_text)

        if not context.needs_context(question):
            return question

        prefix = context.build_context_prefix()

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
            "வணக்கம்": "வணக்கம்! நான் StarV. இன்று உங்களுக்கு எப்படி உதவலாம்?",
            "காலை வணக்கம்": "காலை வணக்கம்! இன்று உங்களுக்கு எப்படி உதவலாம்?",
            "மாலை வணக்கம்": "மாலை வணக்கம்! என்ன உதவி வேண்டும்?",
            "நன்றி": "மகிழ்ச்சி! வேறு ஏதேனும் உதவி வேண்டுமா?",
            "நலமா": "நான் நலமாக இருக்கிறேன், நன்றி! உங்களுக்கு என்ன உதவி வேண்டும்?",
            "எப்படி இருக்கீங்க": "நான் நன்றாக இருக்கிறேன், நன்றி! எப்படி உதவலாம்?",
            "vanakkam": "Vanakkam! Naan StarV. Ungalukku epdi help pannalam?",
            "nandri": "Nandri! Vera edhavadhu udhavi venuma?",
            "nalama": "Naan nallaa irukken! Ungalukku enna help venum?",
            "epdi irukinga": "Naan nallaa irukken, nandri! Ungalukku epdi help pannalam?",
            "eppadi irukkeenga": "Naan nallaa irukken, nandri! Ungalukku epdi help pannalam?",
            "epdi iruka": "Naan nallaa irukken! Enna ketka virumbureenga?",
        }

        if lower in greetings:
            return greetings[lower]
        if lower.startswith("வணக்கம்"):
            return "வணக்கம்! நான் StarV. இன்று உங்களுக்கு எப்படி உதவலாம்?"
        if lower.startswith("vanakkam"):
            return "Vanakkam! Naan StarV. Ungalukku epdi help pannalam?"
        return "I'm here to help! What would you like to know?"

    _NON_CONCEPT_TERMS = {
        "what", "is", "are", "the", "a", "an", "of", "to", "in",
        "on", "for", "how", "why", "does", "do", "can", "tell",
        "me", "about", "explain", "compare", "comparison",
        "difference", "differences", "between", "vs", "versus",
        "and", "or", "with", "both", "each", "give", "example",
        "create", "write", "build", "make", "code", "program",
        "hello", "world", "script",
        "used", "use", "uses", "using", "need", "needed",
        "work", "works", "working", "called", "mean", "means",
        "meaning", "show", "find", "list", "help",
    }

    def _answer_personal_or_identity(self, question, memory_context=None):
        """Answer assistant identity, personal-name, and status questions directly."""
        bare = re.sub(r"[?!.,\s]+$", "", str(question or "").strip().lower())
        bare = re.sub(r"\s+", " ", bare)
        if not bare:
            return None

        v_name = getattr(self.inference, "version_name", "StarV AI")
        ver_tag = str(getattr(self.inference, "version", "v4.2") or "v4.2")
        ver_label = ver_tag if ver_tag.startswith("v") else f"v{ver_tag}"
        ver_num = ver_tag.lstrip("v")
        tok_vocab = getattr(getattr(self.inference, "tokenizer", None), "vocab", None)
        vocab_unit = "BPE tokens" if "bpe" in str(v_name).lower() else "word-IDs"
        vocab_desc = f" with {len(tok_vocab):,} {vocab_unit}" if isinstance(tok_vocab, dict) and tok_vocab else ""

        if bare in {
            "what is your name",
            "whats your name",
            "what's your name",
            "who are you",
            "introduce yourself",
            "which model version are you",
            "what model version are you",
            "what model are you",
            "what version are you",
            "tell me about starv silver-4",
            "what is starv silver-4",
            "tell me about silver-4",
            "what is silver-4",
        }:
            return (
                f"My name is StarV AI, running locally on {v_name} "
                f"(version {ver_num}{vocab_desc}). I can help with English, "
                "Tamil reading/writing/speaking, Tanglish, programming, and "
                "internet research for unknown questions."
            )

        if bare in {"what is my name", "whats my name", "what's my name", "who am i"}:
            for source in (memory_context,):
                if isinstance(source, str) and source.strip():
                    match = re.search(
                        r"(?:user\s+name|my\s+name|name)\s*(?:is|:)\s*([^\n.;,]+)",
                        source,
                        flags=re.IGNORECASE,
                    )
                    if match:
                        return f"Your name in memory is {match.group(1).strip()}."
            memory_store = getattr(self, "memory", None)
            if memory_store is not None and hasattr(memory_store, "get_memory"):
                for key in ("user_name", "name", "username"):
                    val = memory_store.get_memory(key)
                    if isinstance(val, str) and val.strip():
                        return f"Your name in saved memory is {val.strip()}."
            return (
                "I don't have your name stored in memory yet. Share your name "
                "or save it to memory and I will remember it."
            )

        if bare in {"how is today", "how's today", "how is your day", "hows today"}:
            return (
                f"Today is going well—StarV AI is running on {v_name} ({ver_label}) "
                "and ready to help with questions, coding, Tamil literacy, or web research."
            )

        if bare in {
            "what is your problem",
            "whats your problem",
            "what's your problem",
            "are you okay",
            "are you working",
        }:
            return (
                f"Everything is operating normally on {v_name} ({ver_label}). "
                "Tell me what you'd like me to answer, debug, or look up."
            )

        return None

    @staticmethod
    def _answer_math(question):
        """Evaluate pure arithmetic expressions safely using restricted AST nodes."""
        raw = str(question or "").strip()
        if not raw or not re.search(r"[+\-*/%]|\*\*", raw):
            return None
        expr = re.sub(
            r"^(?:what\s+is|whats|what's|calculate|compute|evaluate|solve)\s+",
            "",
            raw,
            flags=re.IGNORECASE,
        ).strip(" ?=.")
        if not expr or not re.fullmatch(r"[0-9+\-*/%().\s]+", expr):
            return None
        if not re.search(r"\d", expr) or not re.search(r"[+\-*/%]", expr):
            return None
        if "**" in expr and any(len(n) > 4 for n in re.findall(r"\d+", expr)):
            return None

        bin_ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        un_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

        def _eval_node(node):
            if isinstance(node, ast.Expression):
                return _eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.UnaryOp) and type(node.op) in un_ops:
                return un_ops[type(node.op)](_eval_node(node.operand))
            if isinstance(node, ast.BinOp) and type(node.op) in bin_ops:
                right = _eval_node(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 32:
                    raise ValueError("Exponent too large")
                return bin_ops[type(node.op)](_eval_node(node.left), right)
            raise ValueError("Unsupported AST node")

        try:
            tree = ast.parse(expr, mode="eval")
            value = _eval_node(tree)
            if isinstance(value, float) and value.is_integer():
                formatted = str(int(value))
            elif isinstance(value, float):
                formatted = f"{value:.6g}"
            else:
                formatted = str(value)
            return f"{expr} = {formatted}"
        except Exception:
            return None

    def _extract_concept_terms(self, question):
        """Extract normalized candidate concept terms for fallback/comparison lookup."""
        if hasattr(self.relevance, "tokenize"):
            raw_tokens = self.relevance.tokenize(question)
        else:
            raw_tokens = re.findall(r"[a-z0-9\u0b80-\u0bff+#.]+", str(question or "").lower())
        terms = []
        seen = set()
        extra_filler = {"simply", "briefly", "clearly", "please", "shortly"}
        for token in raw_tokens:
            cleaned = str(token).strip().lower()
            if (
                not cleaned
                or cleaned.isdigit()
                or cleaned in self._NON_CONCEPT_TERMS
                or cleaned in extra_filler
                or cleaned in seen
            ):
                continue
            seen.add(cleaned)
            terms.append(cleaned)
        return terms

    def _format_graph_relationships(self, relationships):
        """Format knowledge graph triples as readable facts."""
        if not relationships:
            return None
        parts = []
        seen = set()
        for rel in relationships[:4]:
            src = str(rel.get("source", "")).strip()
            relation = str(rel.get("relation", "")).strip()
            tgt = str(rel.get("target", "")).strip()
            if not (src and relation and tgt):
                continue
            triple = f"{src} {relation.replace('_', ' ')} {tgt}"
            key = triple.lower()
            if key not in seen:
                seen.add(key)
                parts.append(triple)
        if not parts:
            return None
        subject = str(relationships[0].get("source", "")).strip()
        if subject:
            return f"{subject}: " + "; ".join(parts) + "."
        return "; ".join(parts) + "."

    def _record_unknown_question_safe(self, question):
        """Safely enqueue an unknown study question without failing the response."""
        manager = getattr(self, "unknown_questions", None)
        if manager is None or not hasattr(manager, "add_question"):
            return
        try:
            manager.add_question(question)
        except Exception:
            pass

    @staticmethod
    def _unwrap_contextual_question(question):
        """Recover the current user question from optional context prefixes."""
        text = str(question or "").strip()
        marker = "Current question:"
        if marker in text:
            return text.rsplit(marker, 1)[-1].strip()
        return text

    @staticmethod
    def _is_unreliable_local_generation(question, generated):
        """Detect corrupted tokens, off-topic greetings, or ungrounded local hallucinations."""
        text = str(generated or "").strip()
        if not text:
            return True

        # Reject mid-word closing-bracket corruption (e.g. 'InDM)DM)t') without blocking func(arg) syntax.
        if re.search(r"[A-Za-z][)\]}>][A-Za-z]", text):
            return True

        # Reject wrong-language or malformed code synthesis (e.g. Python def returned for JavaScript).
        lower_q_chk = str(question or "").lower()
        wants_non_py = any(
            kw in lower_q_chk for kw in ("javascript", "c++", "cpp", "sql query", "html", "bash", "shell script")
        )
        if wants_non_py and "python" not in lower_q_chk and re.search(r"^\s*def\s+\w+\(", text, re.MULTILINE):
            return True
        if re.search(r"\bdef\s+\w+\([^)]*\b(?:with|from|into)\b[^)]*\(", text):
            return True

        # Reject odd BPE mixed-case corruption where uppercase appears inside lowercase tokens
        # except common technical identifiers and valid PascalCase compound names.
        allowed_mixed = {
            "PersonalAI", "StarV", "Starv", "Silver", "JavaScript", "TypeScript", "PyTorch",
            "FastAPI", "SQLite", "macOS", "iOS", "GitHub", "YouTube", "DevTools",
            "BigQuery", "CloudRun", "PubSub", "VertexAI", "AlphaFold", "AlphaGenome",
            "WebGPU", "ViewModel", "TensorFlow", "OpenGL", "DeepMind",
        }
        for word in re.findall(r"[A-Za-z]{4,}", text):
            if word in allowed_mixed:
                continue
            if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+", word):
                continue
            if re.search(r"^[A-Z][a-z]+[A-Z]", word) or re.search(r"[A-Z]{2,}[a-z]+[A-Z]", word):
                return True

        lower_q = str(question or "").strip().lower()
        lower_t = text.lower()
        question_is_social = any(
            lower_q.startswith(g)
            for g in ("hi", "hello", "hey", "good morning", "good afternoon", "good evening", "vanakkam", "வணக்கம்")
        )
        if not question_is_social and lower_t.startswith(("good morning", "good afternoon", "good evening", "hello!", "hi!")):
            return True

        # Check lexical health & topical grounding for real neural model outputs.
        stopwords = {
            "what", "why", "how", "when", "where", "who", "which", "is", "are", "was", "were",
            "am", "be", "been", "being", "of", "in", "on", "at", "by", "to", "an", "as", "or",
            "if", "not", "no", "yes", "my", "your", "me", "you", "it", "its", "do", "does", "did",
            "can", "could", "would", "should", "will", "have", "has", "had", "the", "for", "and",
            "with", "explain", "compare", "tell", "about", "define", "describe", "between", "dont",
            "search", "web", "teach", "create", "write", "build", "make", "give", "program",
            "please", "from", "into", "that", "this",
        }
        q_terms = {
            tok for tok in re.findall(r"[a-z0-9\u0b80-\u0bff]{2,}", lower_q)
            if tok not in stopwords
        }
        latin_words = re.findall(r"[a-z]{3,}", lower_t)
        all_words = re.findall(r"[a-z0-9\u0b80-\u0bff]{2,}", lower_t)
        all_word_set = set(all_words)
        weird_clusters = sum(
            1 for w in latin_words
            if re.search(r"(?:[bcdfghjklmnpqrstvwxz]{6,}|^[a-z]{19,}$|iesion|sions$|ceance$|ittifies$)", w)
        )
        if weird_clusters >= 1:
            return True

        if not all_words:
            return True

        if q_terms:
            has_topic_overlap = any(
                (term in all_word_set) or (len(term) >= 4 and term in lower_t)
                for term in q_terms
            )
            wants_shell = any(w in lower_q for w in ("bash", "shell", "terminal command", "linux command"))
            if wants_shell and re.match(
                r"^(?:#!/bin/|(?:find|ls|grep|du|df|chmod|cat|tar|ps|awk|sed)\s+)",
                lower_t,
            ):
                has_topic_overlap = True
            q_has_tamil = bool(re.search(r"[\u0b80-\u0bff]", lower_q))
            t_has_tamil = bool(re.search(r"[\u0b80-\u0bff]", lower_t))
            if q_has_tamil and t_has_tamil and len(all_words) >= 3:
                has_topic_overlap = True
            if not has_topic_overlap:
                return True

        return False

    @staticmethod
    def _pick_best_knowledge_candidate(query, ranked, min_confidence):
        """Pick top ranked knowledge hit, preferring code-bearing hits for code-creation queries."""
        eligible = [r for r in (ranked or []) if r.get("relevance_score", 0) >= min_confidence]
        if not eligible:
            return None
        q_lower = str(query or "").lower()
        is_code_request = bool(
            re.search(
                r"\b(?:create|write|build|make|implement)\b.*\b(?:program|code|script|function|class)\b",
                q_lower,
            )
        )
        if not is_code_request:
            return eligible[0]

        q_words = set(re.findall(r"[a-z0-9+#.]+", q_lower))
        code_markers = (
            "public class ",
            "def ",
            "function ",
            "system.out.",
            "console.log(",
            "#include",
            "select ",
            "import ",
        )

        def _has_real_code(item):
            blob = " ".join(
                [str(item.get("description", ""))]
                + [str(e) for e in (item.get("examples") or [])]
            )
            low = blob.lower()
            return any(m in low for m in code_markers) or ("{" in blob and "}" in blob and ";" in blob)

        for item in eligible:
            name_lower = str(item.get("name", "")).strip().lower()
            if _has_real_code(item) and (name_lower in q_words or any(w in name_lower for w in q_words if len(w) >= 3)):
                return item
        for item in eligible:
            if _has_real_code(item):
                return item
        return eligible[0]

    def _answer_from_knowledge(self, question):
        """Search the knowledge base (and optional RAG graph) and format answer."""
        # Allow code-creation & multi-domain explanations synthesized by StarV BPE-V5 to pass through
        # instead of being intercepted by bare concept stubs unless an exact full-code snippet exists.
        if (
            getattr(getattr(self, "inference", None), "version", None) == "v5"
            and re.search(
                r"\b(?:create|write|build|make|implement|explain|define)\b.*\b(?:python|java|c\+\+|cpp|javascript|sql|html|css|bash|function|query|command|webpage|program|gravity|recursion|tls|https|cloud run|bigquery|gke)\b",
                str(question or "").lower(),
            )
            and "hello worldjava" not in str(question or "").lower()
            and "worldjava" not in str(question or "").lower()
        ):
            return None

        alt_queries = UnknownQuestionThinkingPipeline.think_queries(question)
        effective_question = next(
            (aq for aq in alt_queries if aq != question),
            question,
        )
        concept_terms = self._extract_concept_terms(effective_question)
        substantive_terms = [t for t in concept_terms if len(t) >= 3]

        def _filter_substantive(candidate):
            if candidate is None or not substantive_terms:
                return candidate
            blob = f"{candidate.get('name', '')} {candidate.get('description', '')}".lower()
            return candidate if any(t in blob for t in substantive_terms) else None

        results = self.knowledge.search(question)
        ranked = self.relevance.rank(question, results) if results else []
        best = _filter_substantive(
            self._pick_best_knowledge_candidate(question, ranked, self.relevance.MIN_CONFIDENCE)
        )

        if best is None:
            for alt_query in alt_queries:
                if alt_query == question:
                    continue
                alt_results = self.knowledge.search(alt_query)
                alt_ranked = self.relevance.rank(alt_query, alt_results) if alt_results else []
                alt_best = _filter_substantive(
                    self._pick_best_knowledge_candidate(
                        alt_query, alt_ranked, self.relevance.MIN_CONFIDENCE
                    )
                )
                if alt_best is not None:
                    best = alt_best
                    break

        if best is None and len(concept_terms) == 1:
            single_results = self.knowledge.search(concept_terms[0])
            single_ranked = self.relevance.rank(concept_terms[0], single_results) if single_results else []
            single_best = _filter_substantive(
                self._pick_best_knowledge_candidate(
                    concept_terms[0], single_ranked, self.relevance.MIN_CONFIDENCE
                )
            )
            if single_best is not None:
                best = single_best

        if best is not None and best.get("relevance_score", 0) >= self.relevance.MIN_CONFIDENCE:
            name = html.unescape(str(best.get("name", "")))
            description = html.unescape(str(best.get("description", "")))
            if description:
                answer = f"{name}: {description}"
                rag_graph = getattr(self, "rag_graph", None)
                if rag_graph is not None and name:
                    graph_hits = rag_graph.graph.search(name)
                    rels = graph_hits.get("relationships", [])[:2]
                    if rels:
                        readable_rels = [
                            f"{r['source']} {str(r['relation']).replace('_', ' ')} {r['target']}"
                            for r in rels
                        ]
                        answer = f"{answer} ({'; '.join(readable_rels)})"
                return answer

        # Concept-level & comparison fallback (e.g. "Compare CPU and GPU", "What is Python?").
        is_comparison = bool(
            re.search(r"\b(?:compare|comparison|difference|differences|versus|vs)\b", str(question or "").lower())
        )
        rag_graph = getattr(self, "rag_graph", None)

        if len(concept_terms) >= 2 and (is_comparison or len(concept_terms) <= 4):
            matched_sections = []
            seen_names = set()
            missing_terms = []

            for term in concept_terms:
                term_results = self.knowledge.search(term)
                term_ranked = self.relevance.rank(term, term_results) if term_results else []
                term_best = term_ranked[0] if term_ranked else None
                if (
                    term_best
                    and term_best.get("relevance_score", 0) >= self.relevance.MIN_CONFIDENCE
                    and term_best.get("description")
                ):
                    topic_name = term_best.get("name", term)
                    key = topic_name.lower()
                    if key not in seen_names:
                        seen_names.add(key)
                        matched_sections.append(f"{topic_name}: {term_best['description']}")
                    continue

                if rag_graph is not None:
                    term_graph = rag_graph.graph.search(term)
                    rels = term_graph.get("relationships", [])
                    if rels:
                        formatted = self._format_graph_relationships(rels)
                        if formatted and term not in seen_names:
                            seen_names.add(term)
                            matched_sections.append(formatted)
                            continue

                missing_terms.append(term.upper() if len(term) <= 4 else term)

            if matched_sections and (is_comparison or not missing_terms):
                if missing_terms:
                    self._record_unknown_question_safe(question)
                    matched_sections.append(
                        "Not yet in verified local knowledge: "
                        + ", ".join(missing_terms)
                        + " (added to the learning queue)."
                    )
                return " ".join(matched_sections)

        is_code_creation = bool(
            re.search(
                r"\b(?:create|write|build|make|implement)\b.*\b(?:program|code|script|function|class)\b",
                str(question or "").lower(),
            )
        )
        if rag_graph is not None and not is_code_creation:
            graph_query = " ".join(concept_terms) if concept_terms else question
            graph_hits = rag_graph.graph.search(graph_query)
            rels = graph_hits.get("relationships", [])[:3]
            if not rels and concept_terms:
                collected = []
                for term in concept_terms:
                    collected.extend(rag_graph.graph.search(term).get("relationships", []))
                rels = collected[:3]
            formatted = self._format_graph_relationships(rels)
            if formatted and (not substantive_terms or any(t in formatted.lower() for t in substantive_terms)):
                return formatted

        return None

    def _answer_via_ollama(self, prompt_text: str) -> str | None:
        """Query local Ollama LLM safely when enabled and reachable."""
        if (
            not getattr(self, "use_ollama", False)
            or getattr(self, "ollama", None) is None
        ):
            return None
        try:
            if not self.ollama.is_available():
                return None
            system_prompt = (
                "You are StarV. Reply concisely and accurately in the user's language "
                "(English, Tamil, or Tanglish). Put ONLY programming source code, SQL queries, "
                "or shell commands inside fenced markdown code blocks (```language ... ```). "
                "Provide ALL normal answers, explanations, definitions, lists, and examples "
                "as plain normal text without code boxes."
            )
            reply = self.ollama.chat(
                prompt_text,
                system=system_prompt,
                max_tokens=None,
                temperature=0.2,
            ).strip()
            return reply or None
        except Exception as ollama_exc:
            print(
                f"Ollama local inference fallback: "
                f"{type(ollama_exc).__name__}: {ollama_exc}"
            )
            return None

    def realtime_status(self, force_refresh: bool = False) -> dict:
        """Return live online real-time data connectivity and permission state."""
        allowed = bool(self.permissions.is_allowed("Web Research"))
        provider = getattr(self, "realtime_data", None)
        if provider is None:
            return {
                "web_research_enabled": allowed,
                "online_reachable": False,
                "checked_at": "",
                "providers": [],
                "error": "Real-time data provider is not initialized.",
            }
        return provider.connectivity_status(
            web_research_allowed=allowed,
            force_refresh=force_refresh,
        )

    def capabilities_suite_status(self) -> dict:
        """Return runtime status for Supabase/LangChain, Maps, Research, Vision/OCR, and Desktop/Browser."""
        supabase = getattr(self, "supabase", None)
        maps = getattr(self, "maps", None)
        observer = getattr(self, "screen_observer", None)
        return {
            "supabase_langchain": supabase.status() if supabase is not None else {},
            "google_maps": maps.status() if maps is not None else {},
            "realtime_online": self.realtime_status(force_refresh=False),
            "vision_desktop_browser": observer.capability_report() if observer is not None else {},
            "research_and_astra": {
                "hallucination_guard": True,
                "claude_style_research": getattr(self, "claude_research", None) is not None,
                "astra_multimodal_agent": getattr(self, "astra_agent", None) is not None,
            },
        }

    def _answer_locally(self, question, skip_ollama: bool = False):
        """Generate a response using optional local Ollama LLM or local StarV model."""
        clean_question = self._unwrap_contextual_question(question)
        mode = self._classify_question(clean_question)

        if not skip_ollama:
            ollama_reply = self._answer_via_ollama(question)
            if ollama_reply:
                return ollama_reply

        try:
            generated = self.inference.generate(
                question,
                max_new_tokens=60
            )

            cleaned = generated.strip() if isinstance(generated, str) else ""
            has_real_model = getattr(self.inference, "model", None) is not None
            if cleaned and (not has_real_model or not self._is_unreliable_local_generation(clean_question, cleaned)):
                return cleaned

            if has_real_model and question != clean_question:
                direct_gen = self.inference.generate(clean_question, max_new_tokens=80)
                direct_cleaned = direct_gen.strip() if isinstance(direct_gen, str) else ""
                if direct_cleaned and not self._is_unreliable_local_generation(clean_question, direct_cleaned):
                    return direct_cleaned
                cleaned = direct_cleaned or cleaned

            thinking = getattr(self, "unknown_thinking", None)
            if (
                mode != "local_forced"
                and thinking is not None
                and self.permissions.is_allowed("Web Research")
            ):
                try:
                    healthy_draft = (
                        cleaned
                        if cleaned and not re.search(r"[A-Za-z][)\]}>({\[][A-Za-z]", cleaned)
                        else None
                    )
                    resolved = thinking.resolve(
                        clean_question,
                        collector=self.web_research,
                        draft_hypothesis=healthy_draft,
                    )
                    if resolved:
                        return resolved
                except Exception as research_exc:
                    print(f"Unknown-question thinking research failed: {type(research_exc).__name__}: {research_exc}")

            if mode in {"study", "conversation"}:
                self._record_unknown_question_safe(clean_question)
                return (
                    "I don't have verified knowledge about that topic yet, so I cannot give a reliable answer. "
                    "I've added it to my learning queue for future research."
                )
            if mode == "local_forced":
                return (
                    "I don't have enough verified local knowledge to answer that reliably yet."
                )
            return "I don't have enough verified information to answer that accurately yet."

        except Exception as exc:
            print(f"Local inference failed: {type(exc).__name__}: {exc}")
            if mode in {"study", "conversation"}:
                self._record_unknown_question_safe(clean_question)

        return (
            "I don't have enough information to answer that "
            "confidently right now. You could try asking a more "
            "specific question, or enable Web Research for me to "
            "search online sources."
        )

    def _answer_realtime(self, question):
        """Fetch live online data (time/weather/currency/crypto/news) safely within permissions."""
        provider = getattr(self, "realtime_data", None)
        if provider is None:
            return self._answer_with_research(question)

        category = provider.classify_realtime_category(question)
        if category != "datetime" and not self.permissions.is_allowed("Web Research"):
            return (
                "Real-time online lookup is disabled. Enable the 'Web Research' "
                "permission in settings to fetch live internet data."
            )

        try:
            live = provider.fetch(question)
            if live is not None and live.summary:
                sources_text = ""
                if live.requires_network and live.sources:
                    sources_text = "\nSources: " + ", ".join(live.sources[:3])
                return f"{live.summary}{sources_text}".strip()
        except Exception as exc:
            print(f"Real-time online provider failed: {type(exc).__name__}: {exc}")

        if self.permissions.is_allowed("Web Research"):
            thinking = getattr(self, "unknown_thinking", None)
            if thinking is not None:
                try:
                    resolved = thinking.resolve(
                        question,
                        collector=self.web_research,
                        persist_knowledge=False,
                    )
                    if resolved:
                        return resolved
                except Exception as exc:
                    print(f"Real-time search fallback failed: {type(exc).__name__}: {exc}")

        return (
            "I could not reach live online data sources right now. "
            "Check your internet connection and try again."
        )

    def _answer_with_research(self, question):
        """Search the web for evidence and compose an answer."""
        if not self.permissions.is_allowed("Web Research"):
            return (
                "Web research is currently disabled. "
                "To search online sources, enable the "
                "Web Research permission in permissions settings."
            )

        clean_query = str(question or "").strip()
        lower_q = clean_query.lower()
        for prefix in self._RESEARCH_PREFIXES:
            if lower_q.startswith(prefix):
                stripped = clean_query[len(prefix):].strip()
                if stripped:
                    clean_query = stripped
                break

        try:
            thinking = getattr(self, "unknown_thinking", None)
            if thinking is not None:
                resolved = thinking.resolve(
                    clean_query,
                    collector=self.web_research,
                )
                if resolved:
                    return resolved

            evidence_records = self.web_research.collect(clean_query)

            usable_records = [
                record for record in evidence_records
                if record.page_fetched
            ]

            if usable_records:
                from web_research.answer_composer import compose_answer

                formatted = compose_answer(clean_query, usable_records)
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
                    "StarV: "
                    f"{result.get('reason', 'Action blocked.')}"
                )

            # ERROR
            elif status == "error":

                print(
                    "StarV: "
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
                        "StarV: "
                        f"Opened "
                        f"{result.get('application', 'application')}."
                    )

                elif action == "type_text":

                    print(
                        "StarV: "
                        "Text typed successfully."
                    )

                elif action == "press_key":

                    print(
                        "StarV: "
                        f"Pressed "
                        f"{result.get('key', 'key')}."
                    )

                # CREATE FOLDER
                elif action == "create_folder":

                    print(
                        "StarV: "
                        f"Folder created: "
                        f"{result.get('path', '')}"
                    )

                # CREATE FILE
                elif action == "create_file":

                    print(
                        "StarV: "
                        f"File created: "
                        f"{result.get('path', '')}"
                    )

                # WRITE FILE
                elif action == "write_file":

                    print(
                        "StarV: "
                        f"File written: "
                        f"{result.get('path', '')}"
                    )

                # READ FILE
                elif action == "read_file":

                    print(
                        "StarV:"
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
                        "StarV: "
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
                    "StarV: "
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


# Backward-compatible class alias
PersonalAI = StarV


# =============================================
# MAIN PROGRAM
# =============================================

if __name__ == "__main__":

    ai = StarV()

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
                "StarV: Goodbye!"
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
                    "StarV: "
                    "Memory saved."
                )

            else:

                print(
                    "StarV: "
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
                    "StarV: "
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
                    f"StarV: "
                    f"{key}: {value}"
                )

            else:

                print(
                    "StarV: "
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
                    "StarV: "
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
                    "StarV: "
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
            f"\nStarV: "
            f"{ai.answer(question)}"
        )




