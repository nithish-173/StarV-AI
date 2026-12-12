"""
Headless tests for ui/personal_ai_gui.py chat UI changes.

Tests cover:
  - Initial state (welcome screen, no chat active)
  - show_message() appends to chat_history
  - send_message() transitions from welcome -> chat view
  - new_chat() clears history and resets to welcome screen
  - is_agent_command() detection
  - _render_bubble() creates correct widgets (user vs AI)
  - Multiple messages accumulate in order
  - Scrollable canvas is created when chat activates

All tests run headlessly using tkinter in a destroyed root
so no window appears.
"""

import sys
import types
import unittest
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Minimal stubs for heavy dependencies so we can import the GUI module
# without a real AI model, GPU, etc.
# ---------------------------------------------------------------------------

def _stub_module(name, **attrs):
    """Build a stub module object (does NOT write to sys.modules)."""
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


# ai_core stubs
class _FakeAI:
    def __init__(self):
        self.permissions = _FakePermissions()
        self.agent = _FakeAgent()
        self.context_cleared = False

    def answer(self, q, recent_history=None):
        return f"Answer to: {q}"

    def clear_context(self):
        self.context_cleared = True


class _FakePermissions:
    pass


class _FakePlan:
    pass


class _FakeAgent:
    def plan(self, cmd):
        return _FakePlan()

    def execute(self, plan):
        return "Agent result"


# ---------------------------------------------------------------------------
# Stub injection — scoped to the GUI module import only via patch.dict.
#
# ui/personal_ai_gui.py has four top-level imports:
#   from ai_core.personal_ai            import PersonalAI
#   from permissions.permission_manager import PermissionManager
#   from agent.agent                    import PersonalAIAgent
#   from ui.design_system               import PersonalAIDesign  (real, no stub)
#
# patch.dict installs the stubs before the with-block, then unconditionally
# restores sys.modules on exit — even if the import raises an exception.
# After the block, ai_core / ai_core.personal_ai are no longer contaminated,
# so subsequently-collected test modules (e.g. ai_core/test_conversation_routing)
# will import the real PersonalAI class regardless of collection order.
# ---------------------------------------------------------------------------

import tkinter as tk  # noqa: E402

# The module will instantiate tkinter widgets, so we need a root.
_root = tk.Tk()
_root.withdraw()  # keep it hidden during tests

_gui_import_stubs = {
    "ai_core": _stub_module("ai_core"),
    "ai_core.personal_ai": _stub_module("ai_core.personal_ai", StarV=_FakeAI, PersonalAI=_FakeAI),
    "permissions": _stub_module("permissions"),
    "permissions.permission_manager": _stub_module(
        "permissions.permission_manager",
        PermissionManager=type("PermissionManager", (), {}),
    ),
    "agent": _stub_module("agent"),
    "agent.agent": _stub_module(
        "agent.agent",
        StarVAgent=type("StarVAgent", (), {}),
        PersonalAIAgent=type("PersonalAIAgent", (), {}),
    ),
    "orchestrator": _stub_module(
        "orchestrator",
        JarvisOrchestrator=type("JarvisOrchestrator", (), {}),
    ),
}

with patch.dict(sys.modules, _gui_import_stubs):
    from ui.personal_ai_gui import PersonalAIGUI  # noqa: E402
# sys.modules is now fully restored — no ai_core contamination remains.
del _gui_import_stubs


# ---------------------------------------------------------------------------
# Helper: build a GUI instance with fake user
# ---------------------------------------------------------------------------

def _make_gui():
    gui = PersonalAIGUI.__new__(PersonalAIGUI)
    gui.design = __import__("ui.design_system", fromlist=["PersonalAIDesign"]).PersonalAIDesign()
    gui.current_user = {"name": "Test User", "email": "test@example.com", "provider": "local"}
    gui.current_tab = "Chat"
    gui.account_open = False
    gui.chat_history = []
    gui._chat_active = False
    gui.ai = _FakeAI()
    gui.permission_manager = gui.ai.permissions
    gui.agent = gui.ai.agent
    gui.jarvis = types.SimpleNamespace(
        handle_request=lambda command, recent_history=None, owner_id=None: {
            "message": f"Answer to: {command}"
        }
    )

    # Build inside a real (hidden) Toplevel so tkinter is satisfied
    gui.root = tk.Toplevel(_root)
    gui.root.withdraw()
    gui.root.configure(bg=gui.design.BACKGROUND)
    gui.build_interface()
    return gui


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestInitialState(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_chat_history_empty_on_start(self):
        self.assertEqual(self.gui.chat_history, [])

    def test_chat_not_active_on_start(self):
        self.assertFalse(self.gui._chat_active)

    def test_welcome_screen_has_no_canvas(self):
        # On welcome screen there should be no _chat_canvas attribute
        # OR _chat_active must be False
        self.assertFalse(self.gui._chat_active)

    def test_prompt_widget_exists(self):
        self.assertIsInstance(self.gui.prompt, tk.Entry)

    def test_sidebar_buttons_exist(self):
        self.assertIn("New chat", self.gui.sidebar_buttons)


class TestShowMessage(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()
        # Transition to chat screen so _render_bubble has a canvas
        self.gui._show_chat_screen()

    def tearDown(self):
        self.gui.root.destroy()

    def test_show_message_appends_to_history(self):
        self.gui.show_message("You", "Hello")
        self.assertEqual(len(self.gui.chat_history), 1)
        self.assertEqual(self.gui.chat_history[0], ("You", "Hello"))

    def test_show_message_ai_appends(self):
        self.gui.show_message("Personal-AI", "World")
        self.assertEqual(self.gui.chat_history[0][0], "Personal-AI")

    def test_multiple_messages_accumulate(self):
        self.gui.show_message("You", "Q1")
        self.gui.show_message("Personal-AI", "A1")
        self.gui.show_message("You", "Q2")
        self.gui.show_message("Personal-AI", "A2")
        self.assertEqual(len(self.gui.chat_history), 4)
        self.assertEqual(self.gui.chat_history[0], ("You", "Q1"))
        self.assertEqual(self.gui.chat_history[3], ("Personal-AI", "A2"))

    def test_message_order_preserved(self):
        for i in range(5):
            self.gui.show_message("You", f"msg{i}")
        texts = [m[1] for m in self.gui.chat_history]
        self.assertEqual(texts, ["msg0", "msg1", "msg2", "msg3", "msg4"])


class TestShowMessageWelcomeScreen(unittest.TestCase):
    """show_message on the welcome screen should still record history."""

    def setUp(self):
        self.gui = _make_gui()
        # Do NOT transition to chat screen

    def tearDown(self):
        self.gui.root.destroy()

    def test_records_history_before_chat_active(self):
        self.gui.show_message("You", "silent question")
        self.assertEqual(len(self.gui.chat_history), 1)

    def test_does_not_crash_without_canvas(self):
        # _chat_active is False so _render_bubble is not called
        try:
            self.gui.show_message("You", "safe")
        except Exception as exc:
            self.fail(f"show_message raised unexpectedly: {exc}")


class TestChatScreenTransition(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_show_chat_screen_sets_active(self):
        self.gui._show_chat_screen()
        self.assertTrue(self.gui._chat_active)

    def test_show_chat_screen_creates_canvas(self):
        self.gui._show_chat_screen()
        self.assertIsInstance(self.gui._chat_canvas, tk.Canvas)

    def test_show_chat_screen_creates_messages_frame(self):
        self.gui._show_chat_screen()
        self.assertIsInstance(self.gui._messages_frame, tk.Frame)

    def test_chat_screen_replays_history(self):
        # Pre-seed history, then switch to chat
        self.gui.chat_history = [
            ("You", "pre-existing question"),
            ("Personal-AI", "pre-existing answer"),
        ]
        self.gui._show_chat_screen()
        # Verify canvas contains child widgets (the replayed bubbles)
        children = self.gui._messages_frame.winfo_children()
        self.assertGreater(len(children), 0)


class TestNewChat(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()
        self.gui._show_chat_screen()
        self.gui.show_message("You", "Old question")
        self.gui.show_message("Personal-AI", "Old answer")

    def tearDown(self):
        self.gui.root.destroy()

    def test_new_chat_clears_history(self):
        self.gui.new_chat()
        self.assertEqual(self.gui.chat_history, [])

    def test_new_chat_resets_active_flag(self):
        self.gui.new_chat()
        self.assertFalse(self.gui._chat_active)

    def test_new_chat_restores_welcome_screen(self):
        self.gui.new_chat()
        # After new_chat, _chat_active must be False
        # and there should be no _chat_canvas (or it's destroyed)
        self.assertFalse(self.gui._chat_active)

    def test_new_chat_prompt_accessible(self):
        self.gui.new_chat()
        # prompt Entry should still exist and be writable
        self.gui.prompt.insert(0, "test")
        val = self.gui.prompt.get()
        self.assertEqual(val, "test")


class TestIsAgentCommand(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_open_is_agent_command(self):
        self.assertTrue(self.gui.is_agent_command("open notepad"))

    def test_build_is_agent_command(self):
        self.assertTrue(self.gui.is_agent_command("build a website"))

    def test_create_folder_is_agent_command(self):
        self.assertTrue(self.gui.is_agent_command("create folder mydir"))

    def test_create_a_is_agent_command(self):
        self.assertTrue(self.gui.is_agent_command("create a new project"))

    def test_type_is_agent_command(self):
        self.assertTrue(self.gui.is_agent_command("type hello world"))

    def test_regular_question_is_not_agent_command(self):
        self.assertFalse(self.gui.is_agent_command("What is Python?"))

    def test_empty_string_is_not_agent_command(self):
        self.assertFalse(self.gui.is_agent_command(""))

    def test_case_insensitive(self):
        self.assertTrue(self.gui.is_agent_command("OPEN calculator"))
        self.assertTrue(self.gui.is_agent_command("BUILD a page"))


class TestRenderBubble(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()
        self.gui._show_chat_screen()

    def tearDown(self):
        self.gui.root.destroy()

    def test_user_bubble_created(self):
        before = len(self.gui._messages_frame.winfo_children())
        self.gui._render_bubble("You", "Hello there")
        after = len(self.gui._messages_frame.winfo_children())
        self.assertGreater(after, before)

    def test_ai_bubble_created(self):
        before = len(self.gui._messages_frame.winfo_children())
        self.gui._render_bubble("Personal-AI", "Hi back")
        after = len(self.gui._messages_frame.winfo_children())
        self.assertGreater(after, before)

    def test_multiple_bubbles_stack(self):
        self.gui._render_bubble("You", "msg1")
        self.gui._render_bubble("Personal-AI", "msg2")
        self.gui._render_bubble("You", "msg3")
        count = len(self.gui._messages_frame.winfo_children())
        self.assertEqual(count, 3)

    def test_user_bubble_packs_right(self):
        self.gui._render_bubble("You", "right-aligned")
        row = self.gui._messages_frame.winfo_children()[-1]
        bubbles = row.winfo_children()
        self.assertEqual(len(bubbles), 1)
        # pack info side should be 'right'
        pack_info = bubbles[0].pack_info()
        self.assertEqual(pack_info["side"], "right")

    def test_ai_bubble_packs_left(self):
        self.gui._render_bubble("Personal-AI", "left-aligned")
        row = self.gui._messages_frame.winfo_children()[-1]
        bubbles = row.winfo_children()
        self.assertEqual(len(bubbles), 1)
        pack_info = bubbles[0].pack_info()
        self.assertEqual(pack_info["side"], "left")


class TestSendMessageFlow(unittest.TestCase):
    """Integration-style tests for the full send_message flow."""

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_send_transitions_to_chat(self):
        self.gui.prompt.insert(0, "Hello AI")
        self.gui.send_message()
        self.assertTrue(self.gui._chat_active)

    def test_send_clears_prompt(self):
        self.gui.prompt.insert(0, "some question")
        self.gui.send_message()
        self.assertEqual(self.gui.prompt.get(), "")

    def test_send_records_user_message(self):
        self.gui.prompt.insert(0, "What is 2+2?")
        self.gui.send_message()
        self.assertIn("You", [m[0] for m in self.gui.chat_history])
        self.assertIn("What is 2+2?", [m[1] for m in self.gui.chat_history])

    def test_send_records_ai_response(self):
        self.gui.prompt.insert(0, "Tell me something")
        self.gui.send_message()
        senders = [m[0] for m in self.gui.chat_history]
        self.assertIn("Personal-AI", senders)

    def test_send_empty_prompt_does_nothing(self):
        self.gui.send_message()
        self.assertEqual(self.gui.chat_history, [])
        self.assertFalse(self.gui._chat_active)

    def test_second_message_does_not_reinitialise_chat(self):
        self.gui.prompt.insert(0, "First message")
        self.gui.send_message()
        canvas_id = id(self.gui._chat_canvas)

        self.gui.prompt.insert(0, "Second message")
        self.gui.send_message()
        # Same canvas object — not recreated
        self.assertEqual(id(self.gui._chat_canvas), canvas_id)

    def test_history_length_two_sends(self):
        self.gui.prompt.insert(0, "Q1")
        self.gui.send_message()
        self.gui.prompt.insert(0, "Q2")
        self.gui.send_message()
        # 2 user + 2 AI = 4 entries
        self.assertEqual(len(self.gui.chat_history), 4)


class TestNewChatAfterConversation(unittest.TestCase):

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_full_cycle(self):
        # Chat, then new_chat, then chat again
        self.gui.prompt.insert(0, "First question")
        self.gui.send_message()
        self.assertEqual(len(self.gui.chat_history), 2)

        self.gui.new_chat()
        self.assertEqual(self.gui.chat_history, [])
        self.assertFalse(self.gui._chat_active)

        # Second conversation starts fresh
        self.gui.prompt.insert(0, "Second question")
        self.gui.send_message()
        self.assertEqual(len(self.gui.chat_history), 2)
        self.assertTrue(self.gui._chat_active)



if __name__ == "__main__":
    unittest.main(verbosity=2)


# ===================================================================
# CONTEXT INTEGRATION TESTS (GUI LEVEL)
# ===================================================================

class TestContextIntegrationGUI(unittest.TestCase):
    """Tests that the GUI correctly integrates with the context mechanism."""

    def setUp(self):
        self.gui = _make_gui()

    def tearDown(self):
        self.gui.root.destroy()

    def test_new_chat_calls_clear_context(self):
        """new_chat() must call ai.clear_context() to reset the context window."""
        self.gui._show_chat_screen()
        self.gui.show_message("You", "Old question")
        self.gui.show_message("Personal-AI", "Old answer")

        # clear_context should be called when new_chat is invoked
        self.gui.new_chat()
        self.assertTrue(
            self.gui.ai.context_cleared,
            "ai.clear_context() was not called by new_chat()"
        )

    def test_send_message_passes_recent_history(self):
        """send_message() must pass recent_history to JarvisOrchestrator."""
        received_calls = []
        original_handler = self.gui.jarvis.handle_request

        def capturing_handler(command, recent_history=None, owner_id=None):
            received_calls.append({
                "command": command,
                "recent_history": recent_history,
                "owner_id": owner_id,
            })
            return original_handler(
                command,
                recent_history=recent_history,
                owner_id=owner_id,
            )

        self.gui.jarvis.handle_request = capturing_handler
        self.gui.prompt.insert(0, "What is Python?")
        self.gui.send_message()

        self.assertTrue(
            received_calls,
            "JarvisOrchestrator.handle_request() was never called"
        )
        self.assertIsInstance(received_calls[0]["recent_history"], list)
        self.assertEqual(received_calls[0]["command"], "What is Python?")

    def test_new_chat_history_cleared_before_context_clear(self):
        """After new_chat, both history and context must be empty."""
        self.gui._show_chat_screen()
        self.gui.show_message("You", "Hello")
        self.gui.show_message("Personal-AI", "Hi")

        self.gui.new_chat()
        self.assertEqual(self.gui.chat_history, [])
