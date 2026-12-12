
import { useState, useRef } from 'react'
import './App.css'
import ProfileSettings from './ProfileSettings'



function NavIcon({ name }) {
  const common = {
    width: 23,
    height: 23,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
    focusable: false,
  }

  const paths = {
    plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
    menu: <><path d="M4 6h16" /><path d="M4 12h16" /><path d="M4 18h16" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    folder: <><path d="M3.5 7.5A2.5 2.5 0 0 1 6 5h4l2 2h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H6a2.5 2.5 0 0 1-2.5-2.5z" /><path d="M12 7v5h4" /></>,
    code: <><path d="m8 7-5 5 5 5" /><path d="m16 7 5 5-5 5" /><path d="m14 4-4 16" /></>,
    cube: <><path d="m12 3 8 4.5v9L12 21l-8-4.5v-9z" /><path d="m4 7.5 8 4.5 8-4.5" /><path d="M12 12v9" /></>,
    media: <><rect x="3.5" y="5" width="17" height="15" rx="2.5" /><path d="M3.5 9h17" /><path d="m8 3 2 2" /><path d="m15 3 2 2" /><path d="m9 13 2 2 4-4 3 4" /></>,
    devices: <><rect x="3" y="4" width="13" height="10" rx="1.5" /><path d="M7 18h5" /><path d="M9.5 14v4" /><rect x="17" y="11" width="4" height="9" rx="1" /></>,
    waveform: <><path d="M3 10v4" /><path d="M7 6v12" /><path d="M11 9v6" /><path d="M15 4v16" /><path d="M19 8v8" /><path d="M22 10v4" /></>,
    history: <><path d="M3 12a9 9 0 1 0 3-6.7L3 8" /><path d="M3 3v5h5" /><path d="M12 7v5l3 2" /></>,
    profile: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="9" r="3" /><path d="M6.5 19a6 6 0 0 1 11 0" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.2 1-1.5 2.6-1.5-.6a8 8 0 0 1-1.8 1l-.2 1.6h-3l-.2-1.6a8 8 0 0 1-1.8-1l-1.5.6-1.5-2.6 1.2-1a7 7 0 0 1 0-2l-1.2-1 1.5-2.6 1.5.6a8 8 0 0 1 1.8-1l.2-1.6h3l.2 1.6a8 8 0 0 1 1.8 1l1.5-.6 1.5 2.6-1.2 1a7 7 0 0 1 0 2Z" /></>,
  }

  return <svg {...common}>{paths[name] || paths.folder}</svg>
}

function App() {
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState([])
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const activeIdRef = useRef(null)
  const [loading, setLoading] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true)
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false)
  const [showHistory, setShowHistory] = useState(true)
  const [activeWorkspace, setActiveWorkspace] = useState('Chat')
  const [showProfileMenu, setShowProfileMenu] = useState(false)
  const [settingsPage, setSettingsPage] = useState('Profile')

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
      <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''} ${mobileSidebarOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-heading">
          <button className="brand" onClick={newConversation} title="Personal-AI home">
            <img className="brand-mark" src="/personal-ai-mark.png" alt="" />
            <span>Personal-AI</span>
          </button>
          <button
            className="sidebar-toggle desktop-toggle"
            onClick={() => setSidebarCollapsed((value) => !value)}
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {sidebarCollapsed ? <NavIcon name="menu" /> : <NavIcon name="chevron" />}
          </button>
        </div>

        <nav className="sidebar-navigation" aria-label="Main navigation">
          <button className="new-chat-button nav-button" onClick={() => {
            newConversation()
            setActiveWorkspace('Chat')
            setMobileSidebarOpen(false)
          }} title="New Conversation">
            <span className="nav-icon"><NavIcon name="plus" /></span>
            <span className="nav-label">New Conversation</span>
          </button>

          <div className="navigation-divider" />

          {[
            { name: 'Projects', icon: 'folder' },
            { name: 'App Developer', icon: 'code' },
            { name: '3D Visualize', icon: 'cube' },
            { name: 'Image & Video Generator', icon: 'media' },
            { name: 'Multi-device Controller', icon: 'devices' },
            { name: 'Voice AI', icon: 'waveform' },
          ].map((item) => (
            <button
              key={item.name}
              className={`navigation-item ${activeWorkspace === item.name ? 'active' : ''}`}
              onClick={() => {
                setActiveWorkspace(item.name)
                setMobileSidebarOpen(false)
              }}
              title={item.name}
            >
              <span className="nav-icon"><NavIcon name={item.icon} /></span>
              <span className="nav-label">{item.name}</span>
            </button>
          ))}

          <div className="navigation-divider" />

          <button
            className={`navigation-item ${showHistory ? 'active' : ''}`}
            onClick={() => setShowHistory((value) => !value)}
            title="History"
            aria-expanded={showHistory}
          >
            <span className="nav-icon"><NavIcon name="history" /></span>
            <span className="nav-label">History</span>
            <span className="history-chevron">{showHistory ? "⌄" : "›"}</span>
          </button>
        </nav>

        <div className={`history-section ${showHistory ? '' : 'history-hidden'}`}>
          <div className="history-heading">RECENT CHATS</div>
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
                  <span className="history-dot">â€¢</span>
                  <span>{conversation.title}</span>
                </button>
                <button
                  className="history-delete"
                  onClick={() => deleteConversation(conversation.id)}
                  title={`Delete ${conversation.title}`}
                  aria-label={`Delete ${conversation.title}`}
                >
                  Ã—
                </button>
              </div>
            ))
          )}
        </div>
        
        </div>
        <div className="sidebar-bottom bottom-shortcuts">
          <button
            className={`bottom-shortcut ${activeWorkspace === 'Profile' ? 'active' : ''}`}
            title="Profile"
            aria-label="Profile"
            onClick={() => {
              setSettingsPage('Profile')
              setActiveWorkspace('Profile')
              setMobileSidebarOpen(false)
            }}
          >
            <NavIcon name="profile" />
            <span className="bottom-shortcut-label">Profile</span>
          </button>

          <button
            className={`bottom-shortcut ${activeWorkspace === 'Settings' ? 'active' : ''}`}
            title="Settings"
            aria-label="Settings"
            onClick={() => {
              setSettingsPage('General')
              setActiveWorkspace('Settings')
              setMobileSidebarOpen(false)
            }}
          >
            <NavIcon name="settings" />
            <span className="bottom-shortcut-label">Settings</span>
          </button>
        </div>
      </aside>

      <button className={`sidebar-backdrop ${mobileSidebarOpen ? 'visible' : ''}`} onClick={() => setMobileSidebarOpen(false)} aria-label="Close navigation"></button>
      <main className="main-panel">
        {activeWorkspace === 'Profile' || activeWorkspace === 'Settings' ? (
          <ProfileSettings
            key={settingsPage}
            initialPage={settingsPage}
            onBack={() => setActiveWorkspace('Chat')}
          />
        ) : (
        <>
        <header className="topbar">
          <button className="sidebar-toggle mobile-toggle" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label={mobileSidebarOpen ? 'Close menu' : 'Open menu'}>â˜°</button>
          <div className="mobile-brand"><img src="/personal-ai-mark.png" alt="" /><span>Personal-AI</span></div>
          <div className="status-label">
            <span className="status-dot" /> {activeWorkspace === 'Chat' ? 'Personal assistant' : activeWorkspace}
          </div>
        </header>

        <section className={`chat-area ${messages.length ? 'has-messages' : ''}`}>
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">Ã¢Å“Â³</div>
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
              {loading && <div className="loading-text">Personal-AI is thinkingÃ¢â‚¬Â¦</div>}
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
              placeholder="Message Personal-AIÃ¢â‚¬Â¦"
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
                {loading ? 'Ã¢â‚¬Â¦' : 'Ã¢â€ â€˜'}
              </button>
            </div>
          </form>
          <p className="disclaimer">
            Personal-AI can make mistakes. Check important information.
          </p>
        </footer>
        </>
        )}
      </main>
    </div>
  )
}

export default App





