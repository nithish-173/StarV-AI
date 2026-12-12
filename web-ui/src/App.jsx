
import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeHighlight from 'rehype-highlight'
import 'highlight.js/styles/github-dark.css'
import './App.css'
import Profile from './Profile'
import Settings from './Settings'
import MultiDeviceController from './MultiDeviceController'
import VoiceAI from './VoiceAI'
import EcoAIDashboard from './EcoAIDashboard'
import { useVoice } from './useVoice'




function extractCodeText(node) {
  if (typeof node === 'string' || typeof node === 'number') {
    return String(node)
  }
  if (Array.isArray(node)) {
    return node.map(extractCodeText).join('')
  }
  if (node && typeof node === 'object' && node.props && node.props.children !== undefined) {
    return extractCodeText(node.props.children)
  }
  return ''
}

function isRenderableCodeBlock(language, codeText) {
  const lowLang = String(language || '').trim().toLowerCase()
  const nonCodeLangs = new Set(['markdown', 'md', 'text', 'txt', 'plain', 'plaintext', 'output'])
  const text = String(codeText || '').trim()
  if (!text) return false
  if (nonCodeLangs.has(lowLang)) {
    return /^(?:def\s+\w+\(|class\s+\w+|import\s+|from\s+\S+\s+import|public\s+class|#include\s*<|SELECT\s+|CREATE\s+TABLE|<!DOCTYPE|#!\/bin\/)/i.test(text)
  }
  if (lowLang && lowLang !== 'code') return true
  return /(?:^\s*(?:def|class|import|public\s+class|function|const|let|var|SELECT|CREATE\s+TABLE)\b|#include\s*<|std::|System\.out\.|console\.log\(|#!\/bin\/|;\s*$|[{}[\]]\s*$)/im.test(text)
}

function CodeBlock({ children }) {
  const [copied, setCopied] = useState(false)
  const codeElement = children
  const className = codeElement?.props?.className || ''
  const language = className.match(/language-([a-zA-Z0-9+#-]+)/)?.[1] || 'code'
  const codeText = extractCodeText(codeElement?.props?.children)

  if (!isRenderableCodeBlock(language, codeText)) {
    return <p style={{ whiteSpace: 'pre-wrap', margin: '0 0 12px' }}>{codeText}</p>
  }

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
    leaf: <><path d="M20 4c-8 0-14 4-14 11a5 5 0 0 0 5 5c7 0 11-6 9-16Z" /><path d="M4 21c3-5 7-8 13-11" /></>,
    shield: <><path d="M12 3 5 6v6c0 4.5 3 7.8 7 9 4-1.2 7-4.5 7-9V6z" /><path d="m9 12 2 2 4-4" /></>,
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

const MDC_CONVERSATIONS_STORAGE_KEY = 'personal_ai_mdc_conversations_v1'

const MDC_AGENT_IDS = new Set([
  'coding_agent',
  'research_agent',
  'memory_agent',
  'browser_agent',
  'task_agent',
  'system_agent',
])

function loadMdcConversationState() {
  try {
    const saved = localStorage.getItem(MDC_CONVERSATIONS_STORAGE_KEY)
    const parsed = saved ? JSON.parse(saved) : []

    if (!Array.isArray(parsed)) return []

    return parsed.filter(
      (item) =>
        item &&
        typeof item.id === 'string' &&
        MDC_AGENT_IDS.has(item.agent_id) &&
        typeof item.title === 'string' &&
        Array.isArray(item.messages),
    )
  } catch (error) {
    console.warn('Could not restore MDC conversations:', error)
    return []
  }
}
function App() {
  const [input, setInput] = useState('')
  const {
    voiceState,
    transcript,
    voiceError,
    isSupported,
    startListening,
    stopListening,
    clearTranscript,
  } = useVoice()

  useEffect(() => {
    const cleanTranscript = transcript.trim()
    if (!cleanTranscript) return undefined
    const timer = window.setTimeout(() => setInput(cleanTranscript), 0)
    return () => window.clearTimeout(timer)
  }, [transcript])

  const [initialConversationState] = useState(loadConversationState)

  const [messages, setMessages] = useState(
    initialConversationState.messages,
  )
  const [conversations, setConversations] = useState(
    initialConversationState.conversations,
  )
  const [mdcConversations, setMdcConversations] = useState(
    loadMdcConversationState,
  )
  const [activeId, setActiveId] = useState(
    initialConversationState.activeId,
  )

  const activeIdRef = useRef(initialConversationState.activeId)
  const messagesRef = useRef(initialConversationState.messages)

  useEffect(() => {
    messagesRef.current = messages
  }, [messages])
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [loading, setLoading] = useState(false)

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
  // Guest MDC conversations remain in their own localStorage collection.
  useEffect(() => {
    if (isAuthenticated) return

    try {
      localStorage.setItem(
        MDC_CONVERSATIONS_STORAGE_KEY,
        JSON.stringify(mdcConversations),
      )
    } catch (error) {
      console.error('Could not save guest MDC conversations:', error)
    }
  }, [mdcConversations, isAuthenticated])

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
          const mdcAgentIds = Array.from(MDC_AGENT_IDS)

          const conversationResponses = await Promise.all([
            fetch('/api/conversations', {
              credentials: 'same-origin',
            }),
            ...mdcAgentIds.map((agentId) =>
              fetch(
                `/api/conversations?agent_id=${encodeURIComponent(agentId)}`,
                { credentials: 'same-origin' },
              ),
            ),
          ])

          if (conversationResponses.some((item) => !item.ok)) {
            throw new Error('Could not load all account conversations.')
          }

          const conversationData = await Promise.all(
            conversationResponses.map((item) => item.json()),
          )

          if (cancelled) return

          const accountConversations = (
            conversationData[0].conversations || []
          ).map((item) => ({
            id: item.conversation_id,
            title: item.title,
            messages: [],
            updatedAt: item.updated_at,
          }))

          const accountMdcConversations = conversationData
            .slice(1)
            .flatMap((data, index) =>
              (data.conversations || []).map((item) => ({
                id: item.conversation_id,
                agent_id: mdcAgentIds[index],
                title: item.title,
                messages: [],
                updatedAt: item.updated_at,
              })),
            )

          setIsAuthenticated(true)
          setConversations(accountConversations)
          setMdcConversations(accountMdcConversations)
          setMessages([])
          setActiveId(null)
          activeIdRef.current = null
        }
      } catch (error) {
        console.warn('Account conversation initialization:', error)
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
      setMdcConversations(loadMdcConversationState())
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
  const [approvalProgress, setApprovalProgress] = useState({})
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true)
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false)
  const [showHistory, setShowHistory] = useState(true)
  const [activeWorkspace, setActiveWorkspace] = useState('Chat')
  const [mdcNavigationRequest, setMdcNavigationRequest] = useState(null)
  const [activeMdcConversationId, setActiveMdcConversationId] = useState(null)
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

  async function deleteMdcConversation(conversation) {
    if (!conversation?.id || !conversation?.agent_id) return

    if (!window.confirm(`Delete "${conversation.title}"?`)) return

    if (isAuthenticated) {
      try {
        const params = new URLSearchParams({
          agent_id: conversation.agent_id,
        })

        const response = await fetch(
          `/api/conversations/${encodeURIComponent(conversation.id)}?${params}`,
          {
            method: 'DELETE',
            credentials: 'same-origin',
          },
        )

        if (!response.ok) {
          throw new Error(`Could not delete agent conversation (${response.status}).`)
        }
      } catch (error) {
        console.error('Could not delete agent conversation:', error)
        window.alert(error.message || 'Could not delete this agent conversation.')
        return
      }
    }

    setMdcConversations((previous) =>
      previous.filter((item) => item.id !== conversation.id),
    )

    if (activeMdcConversationId === conversation.id) {
      setActiveMdcConversationId(null)
    }
  }

  async function persistConversationMessages(conversationId, updatedMessages) {
    const title = updatedMessages.find((message) => message.role === 'user')
      ?.content?.slice(0, 38) || 'New conversation'

    if (activeIdRef.current === conversationId) {
      messagesRef.current = updatedMessages
      setMessages(updatedMessages)
    }

    setConversations((previous) => {
      const updated = {
        id: conversationId,
        title,
        messages: updatedMessages,
        updatedAt: Date.now(),
      }

      return [
        updated,
        ...previous.filter((item) => item.id !== conversationId),
      ]
    })

    if (isAuthenticated) {
      const saveResponse = await fetch('/api/conversations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversation_id: conversationId,
          title,
          messages: updatedMessages.slice(-500),
        }),
      })

      if (!saveResponse.ok) {
        throw new Error(`Conversation save failed (${saveResponse.status}).`)
      }
    }
  }

  async function updateApprovalMessage(conversationId, approvalId, updates) {
    const conversation = conversations.find((item) => item.id === conversationId)
    const currentMessages =
      activeIdRef.current === conversationId
        ? messagesRef.current
        : conversation?.messages || []

    const updatedMessages = currentMessages.map((message) =>
      message.approval?.approval_id === approvalId
        ? {
            ...message,
            ...(updates.content !== undefined ? { content: updates.content } : {}),
            approval: { ...message.approval, ...updates.approval },
          }
        : message,
    )

    await persistConversationMessages(conversationId, updatedMessages)
  }

  async function approveAndExecuteChatAction(conversationId, approvalId) {
    const conversation = conversations.find((item) => item.id === conversationId)
    const sourceMessages =
      activeIdRef.current === conversationId
        ? messagesRef.current
        : conversation?.messages || []
    const targetMessage = sourceMessages.find(
      (message) => message.approval?.approval_id === approvalId,
    )

    if (!targetMessage || targetMessage.approval?.status !== 'pending') return

    let progressSource = null

    try {
      await updateApprovalMessage(conversationId, approvalId, {
        content: 'Approval received. Executing the approved action...',
        approval: { status: 'approving', busy: true },
      })

      const approveResponse = await fetch(`/api/approvals/${encodeURIComponent(approvalId)}/approve`, {
        method: 'POST',
      })
      const approveData = await approveResponse.json().catch(() => ({}))

      if (!approveResponse.ok || approveData.status !== 'approved') {
        throw new Error(approveData.detail || `Approval failed (${approveResponse.status}).`)
      }

      await updateApprovalMessage(conversationId, approvalId, {
        content: 'Approved. StarV is executing the saved action plan...',
        approval: { status: 'executing', busy: true },
      })

      let progressConnection = null

      if (typeof EventSource === 'function') {
        progressConnection = await new Promise((resolve) => {
          const source = new EventSource('/api/progress')
          let settled = false

          const settle = (value) => {
            if (settled) return
            settled = true
            window.clearTimeout(timeoutId)
            resolve(value)
          }

          const timeoutId = window.setTimeout(() => {
            source.close()
            settle(null)
          }, 2500)

          source.addEventListener('ready', (event) => {
            try {
              const data = JSON.parse(event.data)

              if (typeof data.request_id !== 'string' || !data.request_id) {
                source.close()
                settle(null)
                return
              }

              settle({ source, requestId: data.request_id })
            } catch {
              source.close()
              settle(null)
            }
          })

          source.addEventListener('progress', (event) => {
            try {
              const data = JSON.parse(event.data)

              setApprovalProgress((previous) => ({
                ...previous,
                [approvalId]: data,
              }))
            } catch (error) {
              console.warn('Could not read execution progress event:', error)
            }
          })

          source.addEventListener('finished', (event) => {
            try {
              const data = JSON.parse(event.data)

              setApprovalProgress((previous) => ({
                ...previous,
                [approvalId]: {
                  stage: 'finished',
                  message: data.message || 'Execution finished.',
                  details: data.details || {},
                },
              }))
            } catch (error) {
              console.warn('Could not read progress completion event:', error)
            } finally {
              source.close()
            }
          })

          source.onerror = () => {
            if (!settled) {
              source.close()
              settle(null)
            }
          }
        })
      }

      progressSource = progressConnection?.source || null

      const executeResponse = await fetch(`/api/approvals/${encodeURIComponent(approvalId)}/execute`, {
        method: 'POST',
        ...(progressConnection
          ? { headers: { 'X-Progress-Request-ID': progressConnection.requestId } }
          : {}),
      })
      const executeData = await executeResponse.json().catch(() => ({}))

      if (
        executeResponse.status === 409 &&
        executeData.result?.status === 'reconciliation_required'
      ) {
        const reconciliationMessage =
          executeData.result.message ||
          'Manual reconciliation is required. Automatic replay is prohibited.'

        await updateApprovalMessage(conversationId, approvalId, {
          content: reconciliationMessage,
          approval: {
            status: 'failed',
            busy: false,
            result: executeData.result,
            error: reconciliationMessage,
          },
        })
        return
      }

      if (!executeResponse.ok) {
        const detail = typeof executeData.detail === 'string'
          ? executeData.detail
          : executeData.detail?.message || `Execution failed (${executeResponse.status}).`
        throw new Error(detail)
      }

      const executionResults = executeData.result?.data

      const succeeded =
        executeData.status === 'completed' &&
        executeData.result?.status === 'success' &&
        Array.isArray(executionResults) &&
        executionResults.length > 0 &&
        executionResults.every(
          (item) =>
            item?.status === 'success' &&
            item?.verified === true
        )

      await updateApprovalMessage(conversationId, approvalId, {
        content: succeeded
          ? 'Action completed and verified successfully.'
          : executeData.result?.message || 'The action finished, but success could not be verified.',
        approval: {
          status: succeeded ? 'completed' : 'failed',
          busy: false,
          result: executeData.result || null,
        },
      })
    } catch (error) {
      console.error('Chat approval execution failed:', error)
      try {
        await updateApprovalMessage(conversationId, approvalId, {
          content: `Action could not be completed: ${error.message || 'Unknown error.'}`,
          approval: { status: 'failed', busy: false, error: error.message || 'Execution failed.' },
        })
      } catch (saveError) {
        console.error('Could not update chat approval status:', saveError)
      }
    } finally {
      if (progressSource) {
        progressSource.close()
      }

      setApprovalProgress((previous) => {
        const next = { ...previous }
        delete next[approvalId]
        return next
      })
    }
  }

  async function rejectChatAction(conversationId, approvalId) {
    const conversation = conversations.find((item) => item.id === conversationId)
    const sourceMessages =
      activeIdRef.current === conversationId
        ? messagesRef.current
        : conversation?.messages || []
    const targetMessage = sourceMessages.find(
      (message) => message.approval?.approval_id === approvalId,
    )

    if (!targetMessage || targetMessage.approval?.status !== 'pending') return

    try {
      const response = await fetch(`/api/approvals/${encodeURIComponent(approvalId)}/reject`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback: 'Rejected by user from chat.' }),
      })
      const data = await response.json().catch(() => ({}))

      if (!response.ok || data.status !== 'rejected') {
        throw new Error(data.detail || `Could not reject action (${response.status}).`)
      }

      await updateApprovalMessage(conversationId, approvalId, {
        content: 'Action rejected. Nothing was executed.',
        approval: { status: 'rejected', busy: false },
      })
    } catch (error) {
      console.error('Could not reject chat action:', error)
      window.alert(error.message || 'Could not reject this action.')
    }
  }

  async function sendMessage(eventOrText) {
    if (eventOrText && typeof eventOrText.preventDefault === 'function') {
      eventOrText.preventDefault()
    }
    const question = typeof eventOrText === 'string' ? eventOrText.trim() : input.trim()
    if (!question || loading) return

    const nextMessages = [
      ...messages,
      { role: 'user', content: question },
    ]

    setMessages(nextMessages)
    messagesRef.current = nextMessages
    saveCurrentConversation(nextMessages)

    const conversationId = activeIdRef.current
    setInput('')
    setLoading(true)

    try {
      const endpoint = isAuthenticated ? '/api/execute' : '/api/chat'
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: question,
          conversation_id: conversationId,
          history: nextMessages.slice(0, -1).slice(-30),
        }),
      })

      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        const detail = typeof data.detail === 'string'
          ? data.detail
          : data.detail?.message || `Server returned ${response.status}`
        throw new Error(detail)
      }

      const pendingApproval =
        isAuthenticated &&
        data.status === 'pending_approval' &&
        data.route === 'action' &&
        data.data?.approval_id

      const assistantMessage = pendingApproval
        ? {
            role: 'assistant',
            content: data.message || 'This action needs your approval before StarV can execute it.',
            approval: {
              approval_id: data.data.approval_id,
              task_description: data.data.task_description || question,
              plan: Array.isArray(data.data.plan) ? data.data.plan : [],
              status: 'pending',
              busy: false,
            },
          }
        : {
            role: 'assistant',
            content: data.answer ?? data.response ?? data.message ?? 'No answer returned.',
          }

      const completedMessages = [...nextMessages, assistantMessage]

      if (activeIdRef.current === conversationId) {
        setMessages(completedMessages)
        messagesRef.current = completedMessages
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
      return assistantMessage.content
    } catch (error) {
      console.error('Chat request failed:', error)

      const failedMessages = [
        ...nextMessages,
        {
          role: 'assistant',
          content: error.message || 'StarV could not process this message.',
          temporaryError: true,
        },
      ]

      if (activeIdRef.current === conversationId) {
        setMessages(failedMessages)
        messagesRef.current = failedMessages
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
      return null
    } finally {
      setLoading(false)
    }
  }
  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''} ${mobileSidebarOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-heading">
          <button className="brand" onClick={newConversation} title="StarV home">
            <img className="brand-mark" src="/personal-ai-mark.png" alt="" />
            <span>StarV</span>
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
            { name: 'Eco-AI', icon: 'leaf' },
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
          {conversations.length === 0 && mdcConversations.length === 0 ? (
            <p className="empty-history">Your conversations will appear here.</p>
          ) : (
            [
              ...conversations.map((conversation) => ({
                ...conversation,
                historyType: 'main',
              })),
              ...mdcConversations.map((conversation) => ({
                ...conversation,
                historyType: 'agent',
              })),
            ]
              .sort((a, b) => new Date(b.updatedAt || 0) - new Date(a.updatedAt || 0))
              .map((conversation) => (
                <div
                  className={`history-row ${
                    conversation.historyType === 'main'
                      ? activeId === conversation.id && activeWorkspace === 'Chat' ? 'active' : ''
                      : activeMdcConversationId === conversation.id ? 'active' : ''
                  }`}
                  key={`${conversation.historyType}-${conversation.id}`}
                >
                  <button
                    className="history-item"
                    onClick={() => {
                      if (conversation.historyType === 'main') {
                        setActiveWorkspace('Chat')
                        setMobileSidebarOpen(false)
                        openConversation(conversation)
                      } else {
                        setActiveMdcConversationId(conversation.id)
                        setActiveWorkspace('Multi-device Controller')
                        setMdcNavigationRequest({
                          agent_id: conversation.agent_id,
                          conversation_id: conversation.id,
                        })
                        setMobileSidebarOpen(false)
                      }
                    }}
                    title={conversation.title}
                  >
                    <span className="history-dot" aria-hidden="true" />
                    <span>{conversation.title}</span>
                  </button>
                  <button
                    className="history-delete"
                    onClick={() => (
                      conversation.historyType === 'main'
                        ? deleteConversation(conversation.id)
                        : deleteMdcConversation(conversation)
                    )}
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
          <MultiDeviceController
            conversations={mdcConversations}
            isAuthenticated={isAuthenticated}
            navigationRequest={mdcNavigationRequest}
            onNavigationHandled={() => setMdcNavigationRequest(null)}
            onConversationChange={async (updatedConversation) => {
              setMdcConversations((previous) => [
                updatedConversation,
                ...previous.filter(
                  (item) => item.id !== updatedConversation.id,
                ),
              ])
              setActiveMdcConversationId(updatedConversation.id)

              if (!isAuthenticated || !updatedConversation.agent_id) return

              const savedMessages = (updatedConversation.messages || [])
                .filter((message) =>
                  ['user', 'assistant'].includes(message.role),
                )
                .map((message) => ({
                  role: message.role,
                  content: String(message.content ?? ''),
                }))
                .filter((message) => message.content.trim().length > 0)
                .slice(-500)

              if (savedMessages.length === 0) return

              try {
                const response = await fetch('/api/conversations', {
                  method: 'POST',
                  credentials: 'same-origin',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({
                    conversation_id: updatedConversation.id,
                    title: updatedConversation.title || 'New conversation',
                    agent_id: updatedConversation.agent_id,
                    messages: savedMessages,
                  }),
                })

                if (!response.ok) {
                  throw new Error(`Agent conversation save failed (${response.status}).`)
                }
              } catch (error) {
                console.error('Could not save agent conversation:', error)
                window.alert(error.message || 'Could not save this agent conversation.')
              }
            }}
            onConversationDelete={(conversationId) => {
              setMdcConversations((previous) =>
                previous.filter((item) => item.id !== conversationId),
              )
            }}
          />
        ) : activeWorkspace === 'Voice AI' ? (
          <VoiceAI onSendMessage={sendMessage} loading={loading} />
        ) : activeWorkspace === 'Eco-AI' ? (
          <EcoAIDashboard isAuthenticated={isAuthenticated} />
        ) : (
        <>
        <header className="topbar">
          <button className="sidebar-toggle mobile-toggle" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label={mobileSidebarOpen ? 'Close menu' : 'Open menu'}><NavIcon name="menu" /></button>
          <div className="mobile-brand"><img src="/personal-ai-mark.png" alt="" /><span>StarV</span></div>
          <div className="status-label">
            <span className="status-dot" /> {activeWorkspace === 'Chat' ? 'StarV assistant' : activeWorkspace}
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
                    {message.role === 'user' ? 'Y' : 'S'}
                  </div>
                  <div className="message-content">
                    <div className="message-author">
                      {message.role === 'user' ? 'You' : 'StarV'}
                    </div>
                    <div className="message-text">
                      <ReactMarkdown
                        rehypePlugins={[rehypeHighlight]}
                        components={{ pre: CodeBlock }}
                      >
                        {message.content}
                      </ReactMarkdown>
                    </div>
                    {message.approval && (
                      <div className="chat-approval-card" style={{
                        marginTop: '14px',
                        padding: '16px',
                        border: '1px solid rgba(130, 150, 190, 0.28)',
                        borderRadius: '14px',
                        background: 'rgba(30, 40, 65, 0.28)',
                      }}>
                        <div style={{ fontWeight: 600, marginBottom: '8px' }}>
                          Action approval · {message.approval.status}
                        </div>
                        <div style={{ marginBottom: '10px' }}>
                          {message.approval.task_description}
                        </div>
                        {message.approval.result?.status === 'reconciliation_required' && (
                          <div
                            role="alert"
                            style={{
                              marginBottom: '12px',
                              padding: '12px',
                              border: '1px solid rgba(220, 160, 70, 0.55)',
                              borderRadius: '8px',
                            }}
                          >
                            <strong>Manual reconciliation required</strong>
                            <p>{message.approval.result.message}</p>
                            {message.approval.result.data?.manager_status && (
                              <div>
                                Manager status: <code>{message.approval.result.data.manager_status}</code>
                              </div>
                            )}
                            {message.approval.result.data?.checkpoint_status && (
                              <div>
                                Checkpoint status: <code>{message.approval.result.data.checkpoint_status}</code>
                              </div>
                            )}
                            {message.approval.result.data?.checkpoint_task_id && (
                              <div>
                                Checkpoint task ID: <code>{message.approval.result.data.checkpoint_task_id}</code>
                              </div>
                            )}
                            {message.approval.result.data?.manager_error && (
                              <div>Manager error: {message.approval.result.data.manager_error}</div>
                            )}
                            {message.approval.result.data?.checkpoint_error && (
                              <div>Checkpoint error: {message.approval.result.data.checkpoint_error}</div>
                            )}
                            <p>Do not retry or replay this action until it has been manually reconciled.</p>
                          </div>
                        )}
                        {message.approval.plan?.length > 0 && (
                          <ol style={{ margin: '0 0 14px 20px', padding: 0 }}>
                            {message.approval.plan.map((step, stepIndex) => (
                              <li key={`${message.approval.approval_id}-${stepIndex}`} style={{ marginBottom: '5px' }}>
                                <code>{step.action || 'Action'}</code>
                                {step.application ? ` · ${step.application}` : ''}
                                {step.device_slot ? ` · Device ${step.device_slot}` : ''}
                              </li>
                            ))}
                          </ol>
                        )}
                        {message.approval.status === 'pending' && (
                          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                            <button
                              type="button"
                              disabled={message.approval.busy}
                              onClick={() => approveAndExecuteChatAction(activeIdRef.current, message.approval.approval_id)}
                            >
                              Approve &amp; Execute
                            </button>
                            <button
                              type="button"
                              disabled={message.approval.busy}
                              onClick={() => rejectChatAction(activeIdRef.current, message.approval.approval_id)}
                            >
                              Reject
                            </button>
                          </div>
                        )}
                        {message.approval.busy && (
                          <div role="status" aria-live="polite">
                            <div>Processing approved action...</div>
                            {approvalProgress[message.approval.approval_id] && (
                              <div style={{
                                marginTop: '8px',
                                padding: '10px',
                                borderRadius: '8px',
                                background: 'rgba(127, 127, 127, 0.10)',
                              }}>
                                <div>
                                  {approvalProgress[message.approval.approval_id].message
                                    || 'Working...'}
                                </div>
                                {approvalProgress[message.approval.approval_id].details?.action && (
                                  <div style={{ marginTop: '5px' }}>
                                    Action: <code>
                                      {approvalProgress[message.approval.approval_id].details.action}
                                    </code>
                                  </div>
                                )}
                                {approvalProgress[message.approval.approval_id].details?.step != null
                                  && approvalProgress[message.approval.approval_id].details?.total_steps != null && (
                                  <div style={{ marginTop: '5px' }}>
                                    Step {approvalProgress[message.approval.approval_id].details.step}
                                    {' '}of{' '}
                                    {approvalProgress[message.approval.approval_id].details.total_steps}
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </article>
              ))}
              {loading && <div className="loading-text">StarV is thinking...</div>}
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
                <p className="attachment-note">Files are attached for preview only; StarV file processing is not connected yet.</p>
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
              placeholder="Ask StarV..."
              rows={2}
              aria-label="Message StarV"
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

                className={`voice-button ${voiceState === 'listening' ? 'is-listening' : ''}`}

                type="button"

                onClick={() => {

                  if (voiceState === 'listening') {

                    stopListening()

                  } else {

                    clearTranscript()

                    startListening()

                  }

                }}

                disabled={!isSupported || loading}

                title={voiceError || (isSupported ? 'Start voice input' : 'Speech recognition is not supported')}

                aria-label={voiceState === 'listening' ? 'Stop voice input' : 'Start voice input'}

                aria-pressed={voiceState === 'listening'}

              >

                <svg viewBox="0 0 24 24" aria-hidden="true">

                  <rect x="9" y="2" width="6" height="13" rx="3" />

                  <path d="M5 11a7 7 0 0 0 14 0M12 18v4m-4 0h8" />

                </svg>

              </button>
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
            StarV can make mistakes. Check important information.
          </p>
        </footer>
        </>
        )}
      </main>
    </div>
  )
}

export default App














