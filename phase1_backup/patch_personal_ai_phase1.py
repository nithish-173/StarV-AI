from pathlib import Path
import re

path = Path("ai_core/personal_ai.py")
source = path.read_text(encoding="utf-8-sig")

replacements = [
(
    r"(?ms)^    def clear_context\(self\).*?(?=^    # -{5,}\n    # QUESTION ROUTING)",
    '''    def clear_context(self, conversation_context=None) -> None:
        """Reset a specific conversation context or the default CLI context."""
        context = (
            conversation_context
            if conversation_context is not None
            else self.context
        )
        context.clear()

'''
),
(
    r"(?ms)^    def _answer_with_gemini\(self,.*?(?=^    # -{5,}\n    # NORMAL ANSWER)",
    '''    def _answer_with_gemini(
        self,
        question,
        recent_history=None,
        conversation_context=None
    ):
        """Generate a Gemini answer using the selected conversation context."""
        contextual_question = self._with_context(
            question,
            recent_history,
            conversation_context
        )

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

'''
),
(
    r"(?ms)^    def answer\(self,.*?(?=^    # -{5,}\n    # CONTEXT HELPERS)",
    '''    def answer(
        self,
        question,
        recent_history=None,
        conversation_context=None
    ):
        """Answer using the supplied context or the default CLI context."""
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
            answer = self._answer_locally(
                self._with_context(
                    question,
                    recent_history,
                    context
                )
            )
            context.add_turn(question, answer)
            return answer

        if mode == "research_requested":
            answer = self._answer_with_research(question)
            context.add_turn(question, answer)
            return answer

        if mode == "greeting":
            return self._answer_with_gemini(question)

        answer = self._answer_with_gemini(
            question,
            recent_history,
            context
        )
        context.add_turn(question, answer)
        return answer

'''
),
(
    r"(?ms)^    def _with_context\(self,.*?(?=^    # -{5,}\n    # ANSWER STRATEGIES)",
    '''    def _with_context(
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

        return f"{prefix}\\nUser question: {question}"

'''
)
]

for pattern, replacement in replacements:
    source, count = re.subn(pattern, replacement, source, count=1)
    if count != 1:
        raise RuntimeError(
            f"Patch stopped safely: expected one match, found {count} "
            f"for pattern beginning {pattern[:55]!r}"
        )

path.write_text(source, encoding="utf-8")
print("SUCCESS: All four PersonalAI context methods updated.")
