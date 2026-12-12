
import { useState, useRef } from 'react'
import './App.css'


function App() {
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState([])
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const activeIdRef = useRef(null)
  const [loading, setLoading] = useState(false)

  function saveCurrentConversation(nextMessages) {
    if (!nextMessages.length) return

    const id = activeIdRef.current ?? crypto.randomUUID()
    activeIdRef.current = id
    const title = nextMessages.find((m) => m.role === 'user')?.content
      ?.slice(0, 38) || 'New conversation'

    const updated = {
      id,
      title,
      messages: nextMessages,
      updatedAt: Date.now(),
    }

    setActiveId(id)
    setConversations((previous) => {
      const withoutCurrent = previous.filter(
        (conversation) => conversation.id !== id,
      )
      return [updated, ...withoutCurrent]
    })
  }

  function newConversation() {
    setMessages([])
    setActiveId(null)
    activeIdRef.current = null
    setInput('')
    setLoading(false)
  }

  function openConversation(conversation) {
    setActiveId(conversation.id)
    activeIdRef.current = conversation.id
    setMessages(conversation.messages)
    setInput('')
  }
  function deleteConversation(id) {
    const conversation = conversations.find((item) => item.id === id)
    if (!conversation) return

    if (!window.confirm(`Delete "${conversation.title}"?`)) return

    setConversations((previous) => previous.filter((item) => item.id !== id))

    if (activeId === id) {
      setMessages([])
      setActiveId(null)
      activeIdRef.current = null
      setInput('')
      setLoading(false)
    }
  }

  async function sendMessage(event) {
    event.preventDefault()
    const question = input.trim()
    if (!question || loading) return

    const nextMessages = [
      ...messages,
      { role: 'user', content: question },
    ]

    setMessages(nextMessages)
    saveCurrentConversation(nextMessages)
    setInput('')
    setLoading(true)

    try {
      // Backend API will be connected in a later step.
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: question }),
      })

      if (!response.ok) {
        throw new Error(`Server returned ${response.status}`)
      }

      const data = await response.json()
      const answer = data.answer ?? data.response ?? 'No answer returned.'
      const completedMessages = [
        ...nextMessages,
        { role: 'assistant', content: answer },
      ]

      setMessages(completedMessages)
      saveCurrentConversation(completedMessages)
    } catch {
      const failedMessages = [
        ...nextMessages,
        {
          role: 'assistant',
          content:
            'Backend connection is not configured yet. We will connect your existing Personal-AI Python backend next.',
          temporaryError: true,
        },
      ]

      setMessages(failedMessages)
      saveCurrentConversation(failedMessages)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={newConversation}>
          <img className="brand-mark" src="/personal-ai-mark.png" alt="Personal-AI" />
          <span>Personal-AI</span>
        </button>

        <button className="new-chat-button" onClick={newConversation}>
          <span>ï¼‹</span> New Conversation
        </button>

        <div className="history-heading">RECENT HISTORY</div>
        <div className="history-list">
          {conversations.length === 0 ? (
            <p className="empty-history">Your conversations will appear here.</p>
          ) : (
            conversations.map((conversation) => (
              <div
                className={`history-row ${activeId === conversation.id ? 'active' : ''}`}
                key={conversation.id}
              >
                <button
                  className="history-item"
                  onClick={() => openConversation(conversation)}
                  title={conversation.title}
                >
                  <span className="history-dot">•</span>
                  <span>{conversation.title}</span>
                </button>
                <button
                  className="history-delete"
                  onClick={() => deleteConversation(conversation.id)}
                  title={`Delete ${conversation.title}`}
                  aria-label={`Delete ${conversation.title}`}
                >
                  ×
                </button>
              </div>
            ))
          )}
        </div>
        <div className="sidebar-bottom">
          <div className="account-avatar">U</div>
          <div className="account-details">
            <strong>Your account</strong>
            <span>Local session</span>
          </div>
          <button
            className="account-menu"
            title="Account settings will be added with Google OAuth"
            onClick={() => alert('Google sign-in will be configured in a later step.')}
          >
            â‹¯
          </button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="mobile-brand"><img src="/personal-ai-mark.png" alt="" /><span>Personal-AI</span></div>
          <div className="status-label">
            <span className="status-dot" /> Personal assistant
          </div>
        </header>

        <section className={`chat-area ${messages.length ? 'has-messages' : ''}`}>
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">âœ³</div>
              <h1>What can I help you with?</h1>
              <p>Ask a question, explore an idea, or learn something new.</p>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <article className={`message ${message.role}`} key={`${index}-${message.role}`}>
                  <div className="message-avatar">
                    {message.role === 'user' ? 'Y' : 'P'}
                  </div>
                  <div className="message-content">
                    <div className="message-author">
                      {message.role === 'user' ? 'You' : 'Personal-AI'}
                    </div>
                    <div className="message-text">{message.content}</div>
                  </div>
                </article>
              ))}
              {loading && <div className="loading-text">Personal-AI is thinkingâ€¦</div>}
            </div>
          )}
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={sendMessage}>
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  event.currentTarget.form.requestSubmit()
                }
              }}
              placeholder="Message Personal-AIâ€¦"
              rows={2}
              aria-label="Message Personal-AI"
            />

            <div className="composer-toolbar">


              <button
                className="send-button"
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send message"
              >
                {loading ? 'â€¦' : 'â†‘'}
              </button>
            </div>
          </form>
          <p className="disclaimer">
            Personal-AI can make mistakes. Check important information.
          </p>
        </footer>
      </main>
    </div>
  )
}

export default App




