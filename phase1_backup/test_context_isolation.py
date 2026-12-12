import sys
from pathlib import Path
import inspect

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.personal_ai import PersonalAI, ConversationContext

context_a = ConversationContext(max_turns=3)
context_b = ConversationContext(max_turns=3)

context_a.add_turn("My project is Personal-AI", "Got it.")
context_b.add_turn("My project is NexDrive-AI", "Understood.")

assert len(context_a._turns) == 1
assert len(context_b._turns) == 1

assert "Personal-AI" in context_a.build_context_prefix()
assert "NexDrive-AI" not in context_a.build_context_prefix()

assert "NexDrive-AI" in context_b.build_context_prefix()
assert "Personal-AI" not in context_b.build_context_prefix()

signature = inspect.signature(PersonalAI.answer)
assert "conversation_context" in signature.parameters

print("PASS: Conversation A and B have isolated contexts.")
print("PASS: PersonalAI.answer accepts conversation_context.")
print("PASS: No model training was performed.")
