from pathlib import Path

path = Path("web-ui/src/App.jsx")
source = path.read_text(encoding="utf-8-sig")

# 1. Add useEffect
old_import = "import { useState, useRef } from 'react'"
new_import = "import { useState, useRef, useEffect } from 'react'"

if source.count(old_import) != 1:
    raise SystemExit("STOP: React import did not match exactly.")

source = source.replace(old_import, new_import, 1)

# 2. Add safe conversation-state loader
anchor = "function App() {"

helper = '''const CONVERSATIONS_STORAGE_KEY = 'personal_ai_conversations_v1'
const ACTIVE_CONVERSATION_STORAGE_KEY = 'personal_ai_active_conversation_v1'

function loadConversationState() {
  try {
    const saved = localStorage.getItem(CONVERSATIONS_STORAGE_KEY)
    const parsed = saved ? JSON.parse(saved) : []

    const conversations = Array.isArray(parsed)
      ? parsed.filter(
          (item) =>
            item &&
            typeof item.id === 'string' &&
            Array.isArray(item.messages),
        )
      : []

    const savedActiveId = localStorage.getItem(
      ACTIVE_CONVERSATION_STORAGE_KEY,
    )

    const activeConversation =
      conversations.find((item) => item.id === savedActiveId) || null

    return {
      conversations,
      activeId: activeConversation?.id ?? null,
      messages: activeConversation?.messages ?? [],
    }
  } catch (error) {
    console.warn('Could not restore saved conversations:', error)

    return {
      conversations: [],
      activeId: null,
      messages: [],
    }
  }
}

'''

if source.count(anchor) != 1:
    raise SystemExit("STOP: App component declaration did not match exactly.")

source = source.replace(anchor, helper + anchor, 1)

# 3. Replace initial conversation state
old_state = '''  const [input, setInput] = useState('')
  const [messages, setMessages] = useState([])
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const activeIdRef = useRef(null)
'''

new_state = '''  const [input, setInput] = useState('')

  const [initialConversationState] = useState(loadConversationState)

  const [messages, setMessages] = useState(
    initialConversationState.messages,
  )
  const [conversations, setConversations] = useState(
    initialConversationState.conversations,
  )
  const [activeId, setActiveId] = useState(
    initialConversationState.activeId,
  )

  const activeIdRef = useRef(initialConversationState.activeId)

  // Persist conversations and the currently selected conversation.
  useEffect(() => {
    try {
      localStorage.setItem(
        CONVERSATIONS_STORAGE_KEY,
        JSON.stringify(conversations),
      )

      if (activeId) {
        localStorage.setItem(ACTIVE_CONVERSATION_STORAGE_KEY, activeId)
      } else {
        localStorage.removeItem(ACTIVE_CONVERSATION_STORAGE_KEY)
      }
    } catch (error) {
      console.error('Could not save conversations:', error)
    }
  }, [conversations, activeId])
'''

if source.count(old_state) != 1:
    raise SystemExit("STOP: Initial React state block did not match exactly.")

source = source.replace(old_state, new_state, 1)

path.write_text(source, encoding="utf-8")

print("SUCCESS: Persistent conversation storage implemented.")
