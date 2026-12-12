
import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeHighlight from 'rehype-highlight'
import 'highlight.js/styles/github-dark.css'
import './App.css'
import Profile from './Profile'
import Settings from './Settings'
import MultiDeviceController from './MultiDeviceController'




function CodeBlock({ children }) {
  const [copied, setCopied] = useState(false)
  const codeElement = children
  const className = codeElement?.props?.className || ''
  const language = className.match(/language-([a-zA-Z0-9+#-]+)/)?.[1] || 'code'
  const codeText = String(codeElement?.props?.children || '')

  async function copyCode() {
    try {
      await navigator.clipboard.writeText(codeText)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      setCopied(false)
    }
  }

  const languageNames = {
    cpp: 'C++',
    c: 'C',
    python: 'Python',
    py: 'Python',
    javascript: 'JavaScript',
    js: 'JavaScript',
    typescript: 'TypeScript',
    java: 'Java',
    csharp: 'C#',
    csharp: 'C#',
    html: 'HTML',
    css: 'CSS',
    sql: 'SQL',
    bash: 'Bash',
    powershell: 'PowerShell',
    json: 'JSON',
  }

  return (
    <div className="code-block-wrapper">
      <div className="code-block-header">
        <span>{languageNames[language.toLowerCase()] || language.toUpperCase()}</span>
        <button type="button" onClick={copyCode} className="copy-code-button">
          {copied ? 'Copied!' : 'Copy code'}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  )
}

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

const CONVERSATIONS_STORAGE_KEY = 'personal_ai_conversations_v1'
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

function App() {
  const [input, setInput] = useState('')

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
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [authReady, setAuthReady] = useState(false)

    // Guest conversations remain in localStorage only.
  useEffect(() => {
    if (isAuthenticated) return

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
      console.error('Could not save guest conversations:', error)
    }
  }, [conversations, activeId, isAuthenticated])

  // Check authentication and load the signed-in user's conversation list.
  useEffect(() => {
    let cancelled = false

    async function checkAuthentication() {
      try {
        const response = await fetch('/api/auth/me')

        if (!response.ok) {
          throw new Error('Authentication status check failed.')
        }

        const session = await response.json()

        if (cancelled) return

        if (session.authenticated) {
          const conversationsResponse = await fetch('/api/conversations')

          if (!conversationsResponse.ok) {
            throw new Error('Could not load account conversations.')
          }

          const data = await conversationsResponse.json()

          if (cancelled) return

          const accountConversations = (data.conversations || []).map(
            (item) => ({
              id: item.conversation_id,
              title: item.title,
              messages: [],
              updatedAt: item.updated_at,
            }),
          )

          setIsAuthenticated(true)
          setConversations(accountConversations)
          setMessages([])
          setActiveId(null)
          activeIdRef.current = null
        }
      } catch (error) {
        console.warn('Account conversation initialization:', error)
      } finally {
        if (!cancelled) setAuthReady(true)
      }
    }

    checkAuthentication()

    return () => {
      cancelled = true
    }
  }, [])

  // Restore guest conversations after a successful sign-out.
  useEffect(() => {
    function handleAuthenticationChange() {
      const guestState = loadConversationState()

      setIsAuthenticated(false)
      setConversations(guestState.conversations)
      setMessages(guestState.messages)
      setActiveId(guestState.activeId)
      activeIdRef.current = guestState.activeId
      setInput('')
      setLoading(false)
    }

    window.addEventListener(
      'personal-ai-auth-changed',
      handleAuthenticationChange,
    )

    return () => {
      window.removeEventListener(
        'personal-ai-auth-changed',
        handleAuthenticationChange,
      )
    }
  }, [])
  const [loading, setLoading] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true)
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false)
  const [showHistory, setShowHistory] = useState(true)
  const [activeWorkspace, setActiveWorkspace] = useState('Chat')
  const [showProfileMenu, setShowProfileMenu] = useState(false)
  const [settingsPage, setSettingsPage] = useState('Profile')
  const [showUploadMenu, setShowUploadMenu] = useState(false)
  const [attachments, setAttachments] = useState([])
  const imageInputRef = useRef(null)
  const videoInputRef = useRef(null)
  const documentInputRef = useRef(null)

  function addSelectedFiles(event) {
    const selected = Array.from(event.target.files || [])
    if (selected.length) {
      setAttachments((previous) => [
        ...previous,
        ...selected.map((file) => ({
          id: crypto.randomUUID(),
          file,
        })),
      ])
    }
    event.target.value = ''
  }

  function removeAttachment(id) {
    setAttachments((previous) => previous.filter((item) => item.id !== id))
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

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

  async function openConversation(conversation) {
    setInput('')

    if (!isAuthenticated) {
      setActiveId(conversation.id)
      activeIdRef.current = conversation.id
      setMessages(conversation.messages || [])
      return
    }

    const requestedId = conversation.id
    activeIdRef.current = requestedId
    setActiveId(requestedId)
    setMessages([])

    try {
      const response = await fetch(
        `/api/conversations/${encodeURIComponent(requestedId)}`,
      )

      if (!response.ok) {
        throw new Error(`Could not open conversation (${response.status}).`)
      }

      const data = await response.json()

      if (activeIdRef.current !== requestedId) return

      setMessages(data.messages || [])
    } catch (error) {
      console.error('Could not open account conversation:', error)
      window.alert(error.message || 'Could not open this conversation.')
    }
  }

  async function deleteConversation(id) {
    const conversation = conversations.find((item) => item.id === id)
    if (!conversation) return

    if (!window.confirm(`Delete "${conversation.title}"?`)) return

    if (isAuthenticated) {
      try {
        const response = await fetch(
          `/api/conversations/${encodeURIComponent(id)}`,
          { method: 'DELETE' },
        )

        if (!response.ok) {
          throw new Error(`Could not delete conversation (${response.status}).`)
        }
      } catch (error) {
        console.error('Could not delete account conversation:', error)
        window.alert(error.message || 'Could not delete this conversation.')
        return
      }
    }

    setConversations((previous) =>
      previous.filter((item) => item.id !== id),
    )

    if (activeIdRef.current === id) {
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

    const conversationId = activeIdRef.current
    setInput('')
    setLoading(true)

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: question,
          conversation_id: conversationId,
          history: nextMessages.slice(0, -1).slice(-30),
        }),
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

      if (activeIdRef.current === conversationId) {
        setMessages(completedMessages)
      }

      const title = nextMessages.find((message) => message.role === 'user')
        ?.content?.slice(0, 38) || 'New conversation'

      setConversations((previous) => {
        const updated = {
          id: conversationId,
          title,
          messages: completedMessages,
          updatedAt: Date.now(),
        }

        return [
          updated,
          ...previous.filter((item) => item.id !== conversationId),
        ]
      })

      if (isAuthenticated) {
        try {
          const saveResponse = await fetch('/api/conversations', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              conversation_id: conversationId,
              title,
              messages: completedMessages.slice(-500),
            }),
          })

          if (!saveResponse.ok) {
            throw new Error(`Conversation save failed (${saveResponse.status}).`)
          }
        } catch (saveError) {
          console.error('Could not save account conversation:', saveError)
          window.alert(
            'Your AI response was received, but this conversation could not be saved to your account.',
          )
        }
      }
    } catch (error) {
      console.error('Chat request failed:', error)

      const failedMessages = [
        ...nextMessages,
        {
          role: 'assistant',
          content:
            'Backend connection is not configured yet. We will connect your existing Personal-AI Python backend next.',
          temporaryError: true,
        },
      ]

      if (activeIdRef.current === conversationId) {
        setMessages(failedMessages)
      }

      setConversations((previous) => {
        const updated = {
          id: conversationId,
          title: nextMessages.find((message) => message.role === 'user')
            ?.content?.slice(0, 38) || 'New conversation',
          messages: failedMessages,
          updatedAt: Date.now(),
        }

        return [
          updated,
          ...previous.filter((item) => item.id !== conversationId),
        ]
      })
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
            <span className="history-chevron">{showHistory ? "âŒ„" : "â€º"}</span>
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
                  <span className="history-dot" aria-hidden="true" />
                  <span>{conversation.title}</span>
                </button>
                <button
                  className="history-delete"
                  onClick={() => deleteConversation(conversation.id)}
                  title={`Delete ${conversation.title}`}
                  aria-label={`Delete ${conversation.title}`}
                >
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" /></svg>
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
        {activeWorkspace === 'Profile' ? (
          <Profile />
        ) : activeWorkspace === 'Settings' ? (
          <Settings />
        ) : activeWorkspace === 'Multi-device Controller' ? (
          <MultiDeviceController />
        ) : (
        <>
        <header className="topbar">
          <button className="sidebar-toggle mobile-toggle" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label={mobileSidebarOpen ? 'Close menu' : 'Open menu'}><NavIcon name="menu" /></button>
          <div className="mobile-brand"><img src="/personal-ai-mark.png" alt="" /><span>Personal-AI</span></div>
          <div className="status-label">
            <span className="status-dot" /> {activeWorkspace === 'Chat' ? 'Personal assistant' : activeWorkspace}
          </div>
        </header>

        <section className={`chat-area ${messages.length ? 'has-messages' : ''}`}>
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon"><img src="/brain-icon.svg" alt="" aria-hidden="true" /></div>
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
                    <div className="message-text">
                      <ReactMarkdown
                        rehypePlugins={[rehypeHighlight]}
                        components={{ pre: CodeBlock }}
                      >
                        {message.content}
                      </ReactMarkdown>
                    </div>
                  </div>
                </article>
              ))}
              {loading && <div className="loading-text">Personal-AI is thinking...</div>}
            </div>
          )}
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={sendMessage}>
            {attachments.length > 0 && (
              <div className="attachment-list" aria-label="Selected attachments">
                {attachments.map(({ id, file }) => (
                  <div className="attachment-chip" key={id}>
                    <span className="attachment-file-icon" aria-hidden="true">
                      {file.type.startsWith('image/') ? 'IMG' : file.type.startsWith('video/') ? 'VID' : 'DOC'}
                    </span>
                    <span className="attachment-file-details">
                      <span className="attachment-file-name" title={file.name}>{file.name}</span>
                      <span className="attachment-file-size">{formatFileSize(file.size)}</span>
                    </span>
                    <button type="button" className="attachment-remove" onClick={() => removeAttachment(id)} aria-label={`Remove ${file.name}`}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" /></svg>
                    </button>
                  </div>
                ))}
                <p className="attachment-note">Files are attached for preview only; Personal-AI file processing is not connected yet.</p>
              </div>
            )}

            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  event.currentTarget.form.requestSubmit()
                }
              }}
              placeholder="Ask Personal-AI..."
              rows={2}
              aria-label="Message Personal-AI"
            />

            <input ref={imageInputRef} className="hidden-file-input" type="file" accept="image/*" multiple onChange={addSelectedFiles} />
            <input ref={videoInputRef} className="hidden-file-input" type="file" accept="video/*" multiple onChange={addSelectedFiles} />
            <input ref={documentInputRef} className="hidden-file-input" type="file" accept=".pdf,.doc,.docx,.txt,.md,.csv,.xls,.xlsx,.ppt,.pptx,.json" multiple onChange={addSelectedFiles} />

            <div className="composer-toolbar">
              <div className="upload-control">
                <button
                  className="upload-button"
                  type="button"
                  onClick={() => setShowUploadMenu((value) => !value)}
                  aria-expanded={showUploadMenu}
                  aria-haspopup="menu"
                >
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 16V4m-5 5 5-5 5 5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4" /></svg>
                  <span>Upload</span>
                </button>
                {showUploadMenu && (
                  <div className="upload-menu" role="menu" aria-label="Choose file type">
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); imageInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9" r="1.5" /><path d="m4 17 5-5 4 4 3-3 4 4" /></svg>
                      Image
                    </button>
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); videoInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="13" height="14" rx="2" /><path d="m16 10 5-3v10l-5-3z" /></svg>
                      Video
                    </button>
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); documentInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h8l4 4v14H6z" /><path d="M14 3v5h5M9 13h6M9 17h6" /></svg>
                      Documents
                    </button>
                    <p>Choose a file from your device storage. Cloud Drive connection can be added later.</p>
                  </div>
                )}
              </div>

              <button
                className="send-button"
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send message"
              >
                {loading ? (
                  <svg className="send-spinner" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8" /></svg>
                ) : (
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5m-6 6 6-6 6 6" /></svg>
                )}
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










