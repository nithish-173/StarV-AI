import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Search, Brain, Globe2, Settings,
  ArrowLeft, Bell, Grid3X3, Cpu, Database, Mic,
  Plus, ArrowRight, HardDrive,
  Activity, MessageSquareText, Smartphone, RefreshCw, Pencil
} from 'lucide-react'
import { useVoice } from './useVoice'
import VoiceOrb from './VoiceOrb'
import SelfDevelopmentPanel from './SelfDevelopmentPanel'
import './MultiDeviceController.css'

const STATUS_LABELS = {
  success: 'Completed',
  blocked: 'Blocked',
  waiting_for_approval: 'Approval required',
  error: 'Execution error',
  unauthenticated: 'Sign in required',
  pending_approval: 'Approval required',
  completed: 'Completed',
  failed: 'Execution failed',
  reconciliation_required: 'Reconciliation required',
}

const agents = [
  {
    icon: Cpu,
    name: 'StarV Unified Agent',
    detail: 'All-in-One: Android · Coding · Research · Memory · Browser · Task · System · Self-Dev · Workflows · Calendar · Sessions',
    status: 'ACTIVE',
  },
]

const AGENT_ID_BY_NAME = {
  'StarV Unified Agent': 'main_chat',
  'Coding Agent': 'main_chat',
  'Research Agent': 'main_chat',
  'Memory Agent': 'main_chat',
  'Browser Agent': 'main_chat',
  'Task Agent': 'main_chat',
  'System Agent': 'main_chat',
}


const timeline = [
  { time: '09:00', title: 'System initialized', detail: 'StarV core started', state: 'done' },
  { time: '09:15', title: 'Memory synchronized', detail: 'Local memory system', state: 'done' },
  { time: '10:30', title: 'Voice system ready', detail: 'Voice interface available', state: 'done' },
  { time: 'NOW', title: 'Awaiting command', detail: 'Ready for your next instruction', state: 'current' },
]

function ExecutionResult({ result, onApprove, onReject, approvalBusy }) {
  const approvalId = result.data?.approval_id
  const plan = result.data?.plan
  const isPending = result.status === 'pending_approval' && approvalId

  return (
    <section className={`mdc-result-panel status-${result.status}`} role="status" aria-live="polite">
      <div>
        <strong>{STATUS_LABELS[result.status] || 'StarV response'}</strong>
        <small>{result.route || 'SYSTEM RESPONSE'}</small>
      </div>
      <p>{result.message}</p>

      {result.status === 'reconciliation_required' && (
        <div className="mdc-approval-review" role="alert">
          <strong>Manual reconciliation required</strong>
          {result.data?.manager_status && (
            <p>Manager status: <code>{result.data.manager_status}</code></p>
          )}
          {result.data?.checkpoint_status && (
            <p>Checkpoint status: <code>{result.data.checkpoint_status}</code></p>
          )}
          {result.data?.checkpoint_task_id && (
            <p>Checkpoint task ID: <code>{result.data.checkpoint_task_id}</code></p>
          )}
          {result.data?.manager_error && (
            <p>Manager error: {result.data.manager_error}</p>
          )}
          {result.data?.checkpoint_error && (
            <p>Checkpoint error: {result.data.checkpoint_error}</p>
          )}
          <p>Do not retry or replay this action until it has been manually reconciled.</p>
        </div>
      )}

      {isPending && (
        <div className="mdc-approval-review">
          <strong>Review action plan</strong>
          {Array.isArray(plan) && plan.length > 0 ? (
            <ol className="mdc-approval-plan">
              {plan.map((step, index) => (
                <li key={index}>
                  {step.description || step.action || JSON.stringify(step)}
                </li>
              ))}
            </ol>
          ) : (
            <p>The server did not provide a readable plan preview.</p>
          )}
          <div className="mdc-approval-actions">
            <button type="button" disabled={approvalBusy}
              onClick={() => onApprove(approvalId)}>
              {approvalBusy ? 'PROCESSING...' : 'APPROVE & EXECUTE'}
            </button>
            <button type="button" disabled={approvalBusy}
              onClick={() => onReject(approvalId)}>
              REJECT
            </button>
          </div>
        </div>
      )}

      {result.status === 'waiting_for_approval' && (
        <small>Additional approval is required by the existing security workflow.</small>
      )}
    </section>
  )
}

function extractAgentCodeText(node) {
  if (typeof node === 'string' || typeof node === 'number') {
    return String(node)
  }
  if (Array.isArray(node)) {
    return node.map(extractAgentCodeText).join('')
  }
  if (node && typeof node === 'object' && node.props && node.props.children !== undefined) {
    return extractAgentCodeText(node.props.children)
  }
  return ''
}

function isRenderableAgentCode(language, codeText) {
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

function AgentCodeBlock({ children }) {
  const [copied, setCopied] = useState(false)
  const className = children?.props?.className || ''
  const language = className.match(/language-([a-zA-Z0-9+#-]+)/)?.[1] || 'code'
  const codeText = extractAgentCodeText(children?.props?.children)

  if (!isRenderableAgentCode(language, codeText)) {
    return <p style={{ whiteSpace: 'pre-wrap', margin: '0 0 10px' }}>{codeText}</p>
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(codeText)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className="mdc-code-block-wrapper">
      <div className="mdc-code-block-header">
        <span>{language.toUpperCase()}</span>
        <button type="button" onClick={handleCopy} className="mdc-copy-code-button">
          {copied ? 'COPIED' : 'COPY CODE'}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  )
}

function AgentWorkspace({
  agent, dashboardStatus, onBack, onRun, submitting, result,
  onApprove, onReject, approvalBusy, conversations = [],
  activeConversationId, messages = [], onNewChat, onOpenConversation, onEditMessage
}) {
  const [workspaceCommand, setWorkspaceCommand] = useState('')
  const [editingMessageIndex, setEditingMessageIndex] = useState(null)
  const [editingDraft, setEditingDraft] = useState('')

  const descriptions = {
    'StarV Unified Agent': 'Unified J.A.R.V.I.S. Master Agent — Android, Coding, Research, Memory, Browser, Tasks, System, Self-Dev, Workflows, Calendar, and Sessions in one assistant.',
  }

  const isBrowser = false

  const agentConversations = conversations
    .filter(item => item.agent_id === AGENT_ID_BY_NAME[agent.name])
    .sort((a, b) => new Date(b.updatedAt || 0) - new Date(a.updatedAt || 0))

  const activeConversation = agentConversations.find(
    item => item.id === activeConversationId
  )

  const handleStartEdit = (index) => {
    const message = messages[index]

    if (
      isBrowser ||
      submitting ||
      approvalBusy ||
      !message ||
      message.role !== 'user'
    ) return

    setEditingMessageIndex(index)
    setEditingDraft(String(message.content ?? ''))
  }

  const handleCancelEdit = () => {
    setEditingMessageIndex(null)
    setEditingDraft('')
  }

  const handleSaveEdit = () => {
    const editedText = editingDraft.trim()

    if (
      !editedText ||
      editingMessageIndex === null ||
      submitting ||
      approvalBusy ||
      typeof onEditMessage !== 'function'
    ) return

    onEditMessage(editingMessageIndex, editedText)
    handleCancelEdit()
  }
  const handleSubmit = event => {
    event.preventDefault()
    if (!workspaceCommand.trim() || submitting || isBrowser) return
    onRun(workspaceCommand.trim())
    setWorkspaceCommand('')
  }

  const handleKeyDown = event => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  return (
    <section className="mdc-workspace">
      <div className="mdc-workspace-heading">
        <button type="button" className="mdc-text-link" onClick={onBack}>
          <ArrowLeft size={15} /> BACK TO COMMAND CENTER
        </button>
        <span className="mdc-workspace-label">AGENT WORKSPACE</span>
      </div>

      <div className="mdc-agent-chat-layout">
        <aside className="mdc-agent-history">
          <div className="mdc-agent-history-heading">
            <div>
              <span>CONVERSATIONS</span>
              <small>{agentConversations.length} SAVED CHATS</small>
            </div>
            <button type="button" onClick={onNewChat} title="New conversation">
              <Plus size={17} />
            </button>
          </div>

          <button type="button" className="mdc-agent-new-chat" onClick={onNewChat}>
            <Plus size={15} /> NEW CHAT
          </button>

          <div className="mdc-agent-history-list">
            {agentConversations.map(conversation => (
              <button
                type="button"
                key={conversation.id}
                className={`mdc-agent-history-item ${
                  conversation.id === activeConversationId ? 'selected' : ''
                }`}
                onClick={() => onOpenConversation(
                  AGENT_ID_BY_NAME[agent.name], conversation.id
                )}
              >
                <MessageSquareText size={16} />
                <span>
                  <strong>{conversation.title || 'New conversation'}</strong>
                  <small>{conversation.messages?.length || 0} messages</small>
                </span>
              </button>
            ))}

            {agentConversations.length === 0 && (
              <p className="mdc-agent-history-empty">
                No conversations yet. Start a new chat.
              </p>
            )}
          </div>
        </aside>

        <article className="mdc-panel mdc-workspace-main mdc-agent-chat">
          <div className="mdc-agent-chat-topbar">
            <div className="mdc-workspace-title">
              <span className="mdc-agent-icon"><agent.icon size={20} /></span>
              <div>
                <h2>{agent.name}</h2>
                <p>{descriptions[agent.name]}</p>
              </div>
            </div>

            <div className="mdc-workspace-status">
              <span>BACKEND CONNECTION</span>
              <strong className={dashboardStatus ? 'online' : 'muted'}>
                {dashboardStatus ? 'CONNECTED' : 'WAITING'}
              </strong>
            </div>
          </div>

          <div className="mdc-agent-chat-title">
            <span>{activeConversation?.title || 'New conversation'}</span>
            <small>{activeConversationId ? 'CONVERSATION ACTIVE' : 'NO CONVERSATION'}</small>
          </div>

          <div className="mdc-agent-messages">
            {messages.length === 0 ? (
              <div className="mdc-agent-empty-chat">
                <span className="mdc-agent-empty-icon"><agent.icon size={28} /></span>
                <h3>StarV Unified Agent Ready</h3>
                <p>
                  All works operate inside this single agent: ask coding, research, memory, Android, workflow, calendar, or self-development commands directly.
                </p>
              </div>
            ) : (
              messages.map((message, index) => (
                <div
                  key={`${activeConversationId}-${index}`}
                  className={`mdc-agent-message ${
                    message.role === 'user' ? 'user' : 'assistant'
                  }`}
                >
                  <span className="mdc-agent-message-role">
                    {message.role === 'user' ? 'YOU' : agent.name.toUpperCase()}
                  </span>
                  {message.role === 'user' && editingMessageIndex === index ? (
                    <div className="mdc-agent-edit-container">
                      <textarea
                        className="mdc-agent-edit-textarea"
                        value={editingDraft}
                        onChange={event => setEditingDraft(event.target.value)}
                        rows={Math.min(8, Math.max(3, editingDraft.split('\n').length))}
                        autoFocus
                        disabled={submitting || approvalBusy}
                      />
                      <div className="mdc-agent-edit-actions">
                        <button
                          type="button"
                          onClick={handleSaveEdit}
                          disabled={
                            !editingDraft.trim() ||
                            submitting ||
                            approvalBusy ||
                            ['pending_approval', 'waiting_for_approval'].includes(result?.status)
                          }
                        >
                          SAVE &amp; RESEND
                        </button>
                        <button
                          type="button"
                          onClick={handleCancelEdit}
                          disabled={submitting}
                        >
                          CANCEL
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="mdc-agent-message-content">
                        {message.role === 'user' ? (
                          message.content
                        ) : (
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            components={{ pre: AgentCodeBlock }}
                          >
                            {String(message.content ?? '')}
                          </ReactMarkdown>
                        )}
                      </div>

                      {message.role === 'user' &&
                        !isBrowser &&
                        typeof onEditMessage === 'function' &&
                        !submitting &&
                        !approvalBusy &&
                        !['pending_approval', 'waiting_for_approval'].includes(result?.status) && (
                          <div className="mdc-agent-message-actions">
                            <button
                              type="button"
                              onClick={() => handleStartEdit(index)}
                              aria-label="Edit message"
                              title="Edit message"
                            >
                              <Pencil size={15} strokeWidth={1.8} />
                            </button>
                          </div>
                        )}
                    </>
                  )}
                </div>
              ))
            )}

            {submitting && (
              <div className="mdc-agent-typing">
                <span /><span /><span />
                <small>PROCESSING REQUEST</small>
              </div>
            )}
          </div>

          {isBrowser && (
            <div className="mdc-workspace-notice">
              Browser automation is not implemented or connected yet.
              No browser actions will be simulated.
            </div>
          )}

          {result && (
            <ExecutionResult
              result={result}
              onApprove={onApprove}
              onReject={onReject}
              approvalBusy={approvalBusy}
            />
          )}

          <form className="mdc-workspace-form mdc-agent-chat-form" onSubmit={handleSubmit}>
            <label htmlFor="agent-workspace-command">
              MESSAGE {agent.name.toUpperCase()}
            </label>
            <textarea
              id="agent-workspace-command"
              value={workspaceCommand}
              onChange={event => setWorkspaceCommand(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={isBrowser
                ? 'Browser integration is not available yet.'
                : `Message ${agent.name}...`}
              rows={3}
              disabled={isBrowser || submitting || !activeConversationId}
            />
            <div className="mdc-agent-composer-footer">
              <small>ENTER TO SEND · SHIFT + ENTER FOR NEW LINE</small>
              <button
                type="submit"
                disabled={isBrowser || submitting || !activeConversationId || !workspaceCommand.trim()}
              >
                {submitting ? 'PROCESSING...' : 'SEND MESSAGE'}
              </button>
            </div>
          </form>

          <p className="mdc-workspace-note">
            Existing authentication, permissions, orchestrator and approval workflow remain enabled.
          </p>
        </article>
      </div>
    </section>
  )
}
function JarvisArcReactor({ powerPct = 100 }) {
  return (
    <div className="mdc-reactor-stage" aria-label="StarV J.A.R.V.I.S. arc reactor core">
      <svg className="mdc-reactor-svg" viewBox="0 0 460 460" role="img">
        <defs>
          <radialGradient id="jarvisReactorCore" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="1" />
            <stop offset="18%" stopColor="#aef8ff" stopOpacity=".95" />
            <stop offset="44%" stopColor="#2ad2ff" stopOpacity=".58" />
            <stop offset="78%" stopColor="#096794" stopOpacity=".18" />
            <stop offset="100%" stopColor="#020b16" stopOpacity="0" />
          </radialGradient>
          <filter id="jarvisGlow">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <circle cx="230" cy="230" r="210" fill="url(#jarvisReactorCore)" />
        <circle cx="230" cy="230" r="206" fill="none" stroke="#1e94c8" strokeWidth="1" strokeOpacity=".45" />
        <g className="mdc-jarvis-ring-cw" style={{ transformOrigin: '230px 230px' }}>
          <circle cx="230" cy="230" r="196" fill="none" stroke="#38d9f3" strokeWidth="1.5" strokeOpacity=".6" strokeDasharray="8 6 2 6" />
          <circle cx="230" cy="230" r="184" fill="none" stroke="#68ebff" strokeWidth="3" strokeOpacity=".7" strokeDasharray="44 16 14 20" />
        </g>
        <g className="mdc-jarvis-ring-ccw" style={{ transformOrigin: '230px 230px' }}>
          <circle cx="230" cy="230" r="164" fill="none" stroke="#2cbfe8" strokeWidth="2.2" strokeOpacity=".72" strokeDasharray="24 10 8 10" />
          <circle cx="230" cy="230" r="144" fill="none" stroke="#38d9f3" strokeWidth="1.4" strokeOpacity=".5" strokeDasharray="14 14" />
        </g>
        <g className="mdc-jarvis-ring-cw" style={{ transformOrigin: '230px 230px', animationDuration: '32s' }}>
          {Array.from({ length: 10 }, (_, idx) => (
            <rect
              key={idx}
              x="219"
              y="108"
              width="22"
              height="30"
              rx="3"
              fill="#6beeff"
              fillOpacity={powerPct >= 80 ? '.82' : '.42'}
              stroke="#aef9ff"
              strokeWidth="1"
              transform={`rotate(${idx * 36} 230 230)`}
              filter="url(#jarvisGlow)"
            />
          ))}
        </g>
        <g className="mdc-jarvis-sweep" style={{ transformOrigin: '230px 230px' }}>
          <path d="M230 230 L230 34 A196 196 0 0 1 399 132 Z" fill="#38d9f3" fillOpacity=".07" />
          <line x1="230" y1="230" x2="399" y2="132" stroke="#7cf5ff" strokeWidth="1.4" strokeOpacity=".65" />
        </g>
        <circle cx="230" cy="230" r="88" fill="none" stroke="#45dcfa" strokeWidth="2" strokeOpacity=".75" />
        <circle cx="230" cy="230" r="72" fill="#04182b" fillOpacity=".78" stroke="#75f4ff" strokeWidth="1.6" />
        <circle cx="230" cy="230" r="48" fill="url(#jarvisReactorCore)" filter="url(#jarvisGlow)" />
        <circle cx="230" cy="230" r="24" fill="#e9feff" filter="url(#jarvisGlow)" />
        <path d="M12 230 H52 M408 230 H448 M230 12 V52 M230 408 V448" stroke="#6ceeff" strokeWidth="1.6" strokeOpacity=".72" />
        <circle cx="230" cy="24" r="9" fill="#031120" stroke="#70f4ff" strokeWidth="2" filter="url(#jarvisGlow)" />
        <circle cx="230" cy="24" r="3" fill="#ffffff" />
      </svg>
    </div>
  )
}

function NetworkSparkline({ points = [] }) {
  const safe = Array.isArray(points) && points.length >= 2 ? points : [24, 38, 30, 48, 56, 42, 60, 52, 64, 58]
  const w = 240
  const h = 58
  const stepX = w / Math.max(1, safe.length - 1)
  const coords = safe.map((v, i) => {
    const x = Math.round(i * stepX * 10) / 10
    const clamped = Math.max(4, Math.min(96, Number(v) || 20))
    const y = Math.round((h - (clamped / 100) * (h - 8) - 4) * 10) / 10
    return `${x},${y}`
  })
  const linePath = `M ${coords.join(' L ')}`
  const areaPath = `${linePath} L ${w},${h} L 0,${h} Z`
  return (
    <svg className="mdc-wave-svg" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <linearGradient id="mdcWaveFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#38d9f3" stopOpacity=".45" />
          <stop offset="100%" stopColor="#093852" stopOpacity=".02" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill="url(#mdcWaveFill)" />
      <path d={linePath} fill="none" stroke="#6cf2ff" strokeWidth="1.8" />
    </svg>
  )
}

function TargetingRadar({ locked = true }) {
  return (
    <svg className="mdc-radar-svg" viewBox="0 0 120 120" aria-hidden="true">
      <circle cx="60" cy="60" r="52" fill="none" stroke="#249fc7" strokeOpacity=".45" />
      <circle cx="60" cy="60" r="36" fill="none" stroke="#2cc5ea" strokeOpacity=".5" strokeDasharray="6 4" />
      <circle cx="60" cy="60" r="18" fill="none" stroke="#4fe3ff" strokeOpacity=".75" />
      <line x1="6" y1="60" x2="114" y2="60" stroke="#2cc5ea" strokeOpacity=".35" />
      <line x1="60" y1="6" x2="60" y2="114" stroke="#2cc5ea" strokeOpacity=".35" />
      <g className="mdc-jarvis-sweep" style={{ transformOrigin: '60px 60px' }}>
        <path d="M60 60 L60 8 A52 52 0 0 1 105 34 Z" fill="#38d9f3" fillOpacity=".2" />
        <line x1="60" y1="60" x2="105" y2="34" stroke="#8ff6ff" strokeWidth="1.5" />
      </g>
      <circle cx="60" cy="60" r="3.5" fill={locked ? '#6af2c0' : '#f5bf4f'} />
    </svg>
  )
}

function Meter({ label, value, detail }) {
  return (
    <div className="mdc-meter">
      <div className="mdc-meter-ring" style={{ '--meter-value': `${value}%` }}>
        <div className="mdc-meter-center">
          <strong>{value}%</strong>
          <small>{label}</small>
        </div>
      </div>
      <span className="mdc-meter-detail">{detail}</span>
    </div>
  )
}

function AndroidDevicesWorkspace({ onBack }) {
  const [devices, setDevices] = useState([])
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')

  const [label, setLabel] = useState('')
  const [host, setHost] = useState('')
  const [pairingPort, setPairingPort] = useState('')
  const [connectPort, setConnectPort] = useState('')
  const [pairingCode, setPairingCode] = useState('')
  const [pairingBusy, setPairingBusy] = useState(false)
  const [pairingError, setPairingError] = useState('')
  const [pairingNotice, setPairingNotice] = useState('')
  const [showPairForm, setShowPairForm] = useState(false)
  const [availableDevices, setAvailableDevices] = useState([])
  const [detectingDevices, setDetectingDevices] = useState(false)
  const [detectionError, setDetectionError] = useState('')
  const [registrationBusy, setRegistrationBusy] = useState(false)
  const [registrationNotice, setRegistrationNotice] = useState('')
  const [deviceActionBusy, setDeviceActionBusy] = useState('')

  const loadDevices = useCallback(async (manual = false) => {
    if (manual) setRefreshing(true)

    try {
      const response = await fetch('/api/android/devices', {
        method: 'GET',
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error('Sign in is required to view Android devices.')
        }
        throw new Error(data.detail || 'Could not load Android devices.')
      }

      const loadedDevices = Array.isArray(data.devices) ? data.devices : []
      setDevices(loadedDevices)
      setError('')
      return loadedDevices
    } catch (err) {
      setError(err.message || 'Android device service is unavailable.')
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    const initialTimer = window.setTimeout(() => loadDevices(), 0)
    const timer = window.setInterval(() => loadDevices(), 5000)
    return () => {
      window.clearTimeout(initialTimer)
      window.clearInterval(timer)
    }
  }, [loadDevices])

  const handlePair = async (event) => {
    event.preventDefault()

    if (pairingBusy) return

    if (devices.length >= 5) {
      setPairingError('All five device slots are occupied.')
      return
    }

    const code = pairingCode

    if (!code || !/^\d{4,12}$/.test(code)) {
      setPairingError('Enter a valid 4–12 digit pairing code.')
      return
    }

    const payload = {
      label: label.trim(),
      host: host.trim(),
      pairing_port: Number(pairingPort),
      connect_port: Number(connectPort),
      pairing_code: code,
    }

    if (
      !payload.label ||
      !payload.host ||
      !Number.isInteger(payload.pairing_port) ||
      !Number.isInteger(payload.connect_port) ||
      payload.pairing_port < 1 ||
      payload.pairing_port > 65535 ||
      payload.connect_port < 1 ||
      payload.connect_port > 65535
    ) {
      setPairingError('Check the device name, IP address and port numbers.')
      return
    }

    setPairingCode('')
    setPairingError('')
    setPairingNotice('')
    setPairingBusy(true)

    try {
      const response = await fetch('/api/android/pair', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error('Sign in is required before pairing a device.')
        }
        throw new Error(data.detail || 'Android pairing failed.')
      }

      setPairingNotice(
        data.message || `Pairing request completed for ${data.label}.`
      )

      setLabel('')
      setHost('')
      setPairingPort('')
      setConnectPort('')
      setShowPairForm(false)

      await loadDevices(true)
    } catch (err) {
      setPairingError(err.message || 'Could not pair Android device.')
    } finally {
      setPairingCode('')
      setPairingBusy(false)
    }
  }

  const handleDetectDevices = async (registeredDevices) => {
    if (detectingDevices || registrationBusy) return

    const sourceDevices = Array.isArray(registeredDevices)
      ? registeredDevices
      : devices

    setDetectingDevices(true)
    setDetectionError('')
    setRegistrationNotice('')
    setAvailableDevices([])

    try {
      const response = await fetch('/api/android/available', {
        method: 'GET',
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error('Sign in is required to detect Android devices.')
        }
        throw new Error(data.detail || 'Could not detect Android devices.')
      }

      const registeredSerials = new Set(sourceDevices.map(device => device.serial))
      const detected = Array.isArray(data.devices) ? data.devices : []

      setAvailableDevices(
        detected.filter(device => !registeredSerials.has(device.serial))
      )
    } catch (err) {
      setDetectionError(err.message || 'Android device detection failed.')
    } finally {
      setDetectingDevices(false)
    }
  }

  const handleRegisterExisting = async (device) => {
    if (registrationBusy) return

    const isApprovedVivoTarget =
      device.model === 'V2544' &&
      device.product === 'V2545Li' &&
      device.device === 'V2545L'

    if (!isApprovedVivoTarget) {
      setDetectionError('This is not the previously approved Vivo V2544 device.')
      return
    }

    if (devices.some(item => item.slot === 1)) {
      setDetectionError('Slot 1 is already occupied. No device was registered.')
      return
    }

    if (devices.length >= 5) {
      setDetectionError('All five device slots are occupied.')
      return
    }

    const confirmed = window.confirm(
      'Register the detected Vivo V2544 as StarV Device Slot 1?'
    )

    if (!confirmed) return

    setRegistrationBusy(true)
    setDetectionError('')
    setRegistrationNotice('')

    try {
      const response = await fetch('/api/android/register-existing', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          serial: device.serial,
          slot: 1,
          label: 'Vivo Phone',
        }),
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error('Sign in is required to register this device.')
        }
        throw new Error(data.detail || 'Device registration failed.')
      }

      setRegistrationNotice(
        data.message || 'Vivo phone registered successfully in Slot 1.'
      )
      setAvailableDevices(current =>
        current.filter(item => item.serial !== device.serial)
      )

      await loadDevices(true)
    } catch (err) {
      setDetectionError(err.message || 'Could not register the Android device.')
    } finally {
      setRegistrationBusy(false)
    }
  }
  const handleDeviceAction = async (device, action) => {
    if (deviceActionBusy) return

    if (
      action === 'connect' &&
      (device.manual_disconnect || !device.approved)
    ) {
      setPairingError('')
      setPairingNotice(
        'Fresh Android pairing approval is required. Please pair this device again.'
      )
      setShowPairForm(true)
      return
    }

    if (
      action === 'disconnect' &&
      !window.confirm(
        `Disconnect ${device.label || device.device_id}? Its registration will remain, but fresh pairing approval will be required before reconnecting.`
      )
    ) {
      return
    }

    if (
      action === 'remove' &&
      !window.confirm(
        `Permanently remove ${device.label || device.device_id} from this StarV slot? Its registration will be deleted.`
      )
    ) {
      return
    }

    setDeviceActionBusy(device.device_id)
    setError('')

    try {
      const deviceBase = `/api/android/devices/${encodeURIComponent(device.device_id)}`
      const endpoint =
        action === 'connect'
          ? `${deviceBase}/reconnect`
          : action === 'disconnect'
            ? `${deviceBase}/disconnect`
            : `${deviceBase}/remove`

      const response = await fetch(endpoint, {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
        },
      })

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(
          data.detail || data.message || `Device ${action} failed.`
        )
      }

      const refreshedDevices = await loadDevices(true)

      if (action === 'remove') {
        await handleDetectDevices(refreshedDevices || [])
      }
    } catch (err) {
      setError(err.message || `Could not ${action} device.`)
    } finally {
      setDeviceActionBusy('')
    }
  }
  const slots = Array.from({ length: 5 }, (_, index) => {
    return devices.find(device => device.slot === index + 1) || null
  })

  const connectedCount = devices.filter(
    device => device.status === 'connected'
  ).length

  const statusLabel = status => ({
    connected: 'CONNECTED',
    disconnected: 'DISCONNECTED',
    disconnected_by_user: 'DISCONNECTED BY USER',
    authorization_required: 'AUTHORIZATION REQUIRED',
    unauthorized: 'UNAUTHORIZED',
    offline: 'OFFLINE',
  }[status] || String(status || 'UNKNOWN').toUpperCase())

  return (
    <section className="mdc-workspace mdc-android-workspace">
      <div className="mdc-workspace-heading">
        <button type="button" className="mdc-android-back" onClick={onBack}>
          <ArrowLeft size={16} /> BACK TO COMMAND CENTER
        </button>
        <span className="mdc-workspace-label">MULTI-DEVICE CONTROLLER</span>
      </div>

      <div className="mdc-workspace-main">
        <div className="mdc-android-heading-row">
          <div className="mdc-workspace-title">
            <span className="mdc-agent-icon"><Smartphone size={22} /></span>
            <div>
              <h2>Android Devices</h2>
              <p>Manage your approved Android connections</p>
            </div>
          </div>

          <div className="mdc-android-header-actions">
            <button
              type="button"
              className="mdc-android-detect"
              onClick={handleDetectDevices}
              disabled={detectingDevices || registrationBusy || pairingBusy}
            >
              <Smartphone size={15} />
              {detectingDevices ? 'DETECTING...' : 'DETECT EXISTING DEVICE'}
            </button>

            <button
              type="button"
              className="mdc-android-refresh"
              onClick={() => loadDevices(true)}
              disabled={refreshing || pairingBusy || registrationBusy}
            >
              <RefreshCw size={15} />
              {refreshing ? 'REFRESHING' : 'REFRESH'}
            </button>
          </div>
        </div>

        <div className="mdc-android-summary">
          <div><span>REGISTERED DEVICES</span><strong>{devices.length} / 5</strong></div>
          <div><span>CONNECTED NOW</span><strong>{connectedCount}</strong></div>
          <div><span>AVAILABLE SLOTS</span><strong>{Math.max(0, 5 - devices.length)}</strong></div>
        </div>

        {error && <div className="mdc-android-error" role="alert">{error}</div>}

        {detectionError && (
          <div className="mdc-android-error" role="alert">
            {detectionError}
          </div>
        )}

        {registrationNotice && (
          <div className="mdc-android-registration-notice" role="status">
            {registrationNotice}
          </div>
        )}

        {pairingNotice && (
          <div className="mdc-android-registration-notice" role="status">
            {pairingNotice}
          </div>
        )}

        {availableDevices.length > 0 && (
          <section className="mdc-android-detected-panel" aria-label="Detected Android devices">
            <div className="mdc-android-detected-heading">
              <div>
                <h3>DETECTED DEVICES</h3>
                <p>ADB devices available for explicit registration</p>
              </div>
              <span>{availableDevices.length} FOUND</span>
            </div>

            <div className="mdc-android-detected-list">
              {availableDevices.map(device => {
                const isVivoTarget =
                  device.model === 'V2544' &&
                  device.product === 'V2545Li' &&
                  device.device === 'V2545L'

                return (
                  <article
                    className="mdc-android-detected-device"
                    key={device.serial}
                  >
                    <div className="mdc-android-detected-info">
                      <Smartphone size={21} />
                      <div>
                        <strong>{device.model || 'Android device'}</strong>
                        <small>{device.product || device.device || 'ADB device'}</small>
                        <small>{device.serial}</small>
                      </div>
                    </div>

                    <div className="mdc-android-detected-actions">
                      <span className="mdc-android-detected-status">
                        {device.status === 'device' ? 'ADB READY' : device.status}
                      </span>

                      {isVivoTarget && (
                        <button
                          type="button"
                          className="mdc-android-register"
                          onClick={() => handleRegisterExisting(device)}
                          disabled={
                            registrationBusy ||
                            devices.some(item => item.slot === 1) ||
                            devices.length >= 5
                          }
                        >
                          {registrationBusy ? 'REGISTERING...' : 'REGISTER TO SLOT 1'}
                        </button>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          </section>
        )}

        {showPairForm && (
          <div
            className="mdc-android-modal-backdrop"
            onMouseDown={event => {
              if (event.target === event.currentTarget && !pairingBusy) {
                setShowPairForm(false)
                setPairingError('')
              }
            }}
          >
            <section
              className="mdc-android-pair-panel"
              role="dialog"
              aria-modal="true"
              aria-labelledby="android-pair-title"
            >
              <div className="mdc-android-pair-heading">
                <div>
                  <h3 id="android-pair-title">ADD ANDROID DEVICE</h3>
                  <p>Pair using Android Wireless Debugging.</p>
                </div>
                <button
                  type="button"
                  className="mdc-android-modal-close"
                  onClick={() => {
                    setShowPairForm(false)
                    setPairingError('')
                    setPairingCode('')
                  }}
                  disabled={pairingBusy}
                  aria-label="Close pairing form"
                >
                  ×
                </button>
              </div>

              <form className="mdc-android-pair-form" onSubmit={handlePair}>
                <label>
                  DEVICE NAME
                  <input
                    type="text"
                    value={label}
                    onChange={event => setLabel(event.target.value)}
                    placeholder="Example: My Android Phone"
                    maxLength={60}
                    required
                    disabled={pairingBusy}
                  />
                </label>

                <label>
                  PHONE IP ADDRESS
                  <input
                    type="text"
                    value={host}
                    onChange={event => setHost(event.target.value)}
                    placeholder="Example: 192.168.1.100"
                    maxLength={45}
                    autoComplete="off"
                    required
                    disabled={pairingBusy}
                  />
                </label>

                <div className="mdc-android-pair-fields">
                  <label>
                    PAIRING PORT
                    <input
                      type="number"
                      value={pairingPort}
                      onChange={event => setPairingPort(event.target.value)}
                      placeholder="Pairing port"
                      min="1"
                      max="65535"
                      required
                      disabled={pairingBusy}
                    />
                  </label>

                  <label>
                    CONNECTION PORT
                    <input
                      type="number"
                      value={connectPort}
                      onChange={event => setConnectPort(event.target.value)}
                      placeholder="Connection port"
                      min="1"
                      max="65535"
                      required
                      disabled={pairingBusy}
                    />
                  </label>
                </div>

                <label>
                  ONE-TIME PAIRING CODE
                  <input
                    type="password"
                    value={pairingCode}
                    onChange={event => setPairingCode(event.target.value)}
                    placeholder="Enter code displayed on your phone"
                    inputMode="numeric"
                    autoComplete="off"
                    maxLength={12}
                    pattern="[0-9]{4,12}"
                    required
                    disabled={pairingBusy}
                  />
                </label>

                {pairingError && (
                  <div className="mdc-android-error" role="alert">
                    {pairingError}
                  </div>
                )}

                <p className="mdc-android-pair-warning">
                  Confirm pairing on your phone when Android requests approval.
                  The pairing code is temporary and will not be saved.
                </p>

                <button
                  type="submit"
                  className="mdc-android-pair-submit"
                  disabled={pairingBusy || loading || devices.length >= 5}
                >
                  <Smartphone size={16} />
                  {pairingBusy ? 'PAIRING DEVICE...' : 'PAIR & CONNECT'}
                </button>
              </form>
            </section>
          </div>
        )}

        {loading ? (
          <div className="mdc-android-empty-state">
            Checking registered Android devices...
          </div>
        ) : (
          <div className="mdc-android-slots">
            {slots.map((device, index) => (
              <article
                className={`mdc-android-device ${device ? 'registered' : 'empty'}`}
                key={index + 1}
              >
                <div className="mdc-android-device-top">
                  <span className="mdc-android-slot">DEVICE SLOT {index + 1}</span>
                  <span className={`mdc-android-status ${device?.status || 'empty'}`}>
                    <i />
                    {device ? statusLabel(device.status) : 'EMPTY'}
                  </span>
                </div>

                {device ? (
                  <>
                    <div className="mdc-android-device-info">
                      <span className="mdc-android-device-icon">
                        <Smartphone size={23} />
                      </span>
                      <div>
                        <strong>{device.label || `Android ${index + 1}`}</strong>
                        <small>{device.model || 'Android device'}</small>
                      </div>
                    </div>
                    <div className="mdc-android-device-meta">
                      <span>DEVICE ID</span>
                      <code>{device.device_id}</code>
                    </div>
                    <div className="mdc-android-device-meta">
                      <span>AUTHORIZATION</span>
                      <strong>
                        {device.approved && !device.manual_disconnect
                          ? 'Approved'
                          : 'Fresh approval required'}
                      </strong>
                    </div>

                    <div className="mdc-android-device-actions">
                      {device.approved && !device.manual_disconnect ? (
                        <>
                          {device.status !== 'connected' && (
                            <button
                              type="button"
                              className="mdc-android-slot-add"
                              onClick={() => handleDeviceAction(device, 'connect')}
                              disabled={!!deviceActionBusy || pairingBusy}
                            >
                              {deviceActionBusy === device.device_id
                                ? 'CONNECTING...'
                                : 'CONNECT'}
                            </button>
                          )}
                          <button
                            type="button"
                            className="mdc-android-slot-add"
                            onClick={() => handleDeviceAction(device, 'disconnect')}
                            disabled={!!deviceActionBusy || pairingBusy}
                          >
                            {deviceActionBusy === device.device_id
                              ? 'DISCONNECTING...'
                              : 'DISCONNECT'}
                          </button>
                          <button
                            type="button"
                            className="mdc-android-slot-add"
                            onClick={() => handleDeviceAction(device, 'remove')}
                            disabled={!!deviceActionBusy || pairingBusy}
                          >
                            {deviceActionBusy === device.device_id
                              ? 'REMOVING...'
                              : 'REMOVE'}
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            className="mdc-android-slot-add"
                            onClick={() => handleDeviceAction(device, 'connect')}
                            disabled={!!deviceActionBusy || pairingBusy}
                          >
                            PAIR AGAIN
                          </button>
                          <button
                            type="button"
                            className="mdc-android-slot-add"
                            onClick={() => handleDeviceAction(device, 'remove')}
                            disabled={!!deviceActionBusy || pairingBusy}
                          >
                            {deviceActionBusy === device.device_id
                              ? 'REMOVING...'
                              : 'REMOVE'}
                          </button>
                        </>
                      )}
                    </div>
                  </>
                ) : (
                  <div className="mdc-android-empty-slot">
                    <Smartphone size={25} />
                    <strong>Available slot</strong>
                    <small>No device registered</small>
                    <button
                      type="button"
                      className="mdc-android-slot-add"
                      onClick={() => {
                        setPairingError('')
                        setPairingNotice('')
                        setShowPairForm(true)
                      }}
                      disabled={pairingBusy || devices.length >= 5}
                    >
                      <span>+</span> ADD DEVICE
                    </button>
                  </div>
                )}
              </article>
            ))}
          </div>
        )}

        <p className="mdc-workspace-note">
          Device status refreshes automatically every five seconds. Pairing
          starts only after you submit the form. No automatic pairing or
          reconnection is performed.
        </p>
      </div>
    </section>
  )
}
export default function MultiDeviceController({ conversations = [], isAuthenticated = false, navigationRequest = null, onNavigationHandled, onConversationChange }) {
  const [speaking, setSpeaking] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [approvalBusy, setApprovalBusy] = useState(false)
  const [messages, setMessages] = useState([])
  const [result, setResult] = useState(null)
  const [command, setCommand] = useState('')
  const [clock, setClock] = useState(() => new Date())
  const [activeSection, setActiveSection] = useState('Command Center')
  const [jarvisSelfDevEvent, setJarvisSelfDevEvent] = useState(null)
  const [dashboardStatus, setDashboardStatus] = useState(null)
  const selfDevSectionRef = useRef(null)
  const [dashboardError, setDashboardError] = useState('')
  const [ollamaStatus, setOllamaStatus] = useState(null)
  const [ollamaBusy, setOllamaBusy] = useState(false)
  const [ollamaError, setOllamaError] = useState('')
  const [realtimeStatus, setRealtimeStatus] = useState(null)
  const [realtimeBusy, setRealtimeBusy] = useState(false)
  const [suiteStatus, setSuiteStatus] = useState(null)
  const [bgStatus, setBgStatus] = useState(null)
  const [bgBusy, setBgBusy] = useState(false)
  const [sbEmail, setSbEmail] = useState('')
  const [sbPassword, setSbPassword] = useState('')
  const [sbAuthBusy, setSbAuthBusy] = useState(false)
  const [sbAuthNotice, setSbAuthNotice] = useState('')

  // Independent conversation state for MDC agents.
  const [activeAgentConversationId, setActiveAgentConversationId] = useState(null)
  const [agentMessages, setAgentMessages] = useState([])
  const [agentResult, setAgentResult] = useState(null)
  const [agentSubmitting, setAgentSubmitting] = useState(false)
  const [agentApprovalBusy, setAgentApprovalBusy] = useState(false)

  const activeAgentContextRef = useRef(null)
  const agentSubmittingRef = useRef(false)
  const agentApprovalBusyRef = useRef(false)
  const agentApprovalContextsRef = useRef(new Map())


  const submittingRef = useRef(false)
  const activeRef = useRef(false)
  const armedRef = useRef(false)
  const restartTimerRef = useRef(null)

  const {
    voiceState,
    transcript,
    interimTranscript,
    voiceError,
    isSupported,
    startListening,
    stopListening,
    speak,
    setThinking,
  } = useVoice()

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    let active = true

    const loadDashboardStatus = async () => {
      try {
        const response = await fetch('/api/dashboard/status', {
          method: 'GET',
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        })

        if (response.status === 401) {
          throw new Error('Sign in to view live system status.')
        }

        if (!response.ok) {
          throw new Error(`Dashboard status unavailable (${response.status}).`)
        }

        const payload = await response.json()

        if (active) {
          setDashboardStatus(payload)
          setDashboardError('')
        }
      } catch (error) {
        if (active) {
          setDashboardError(error.message || 'Unable to connect to backend.')
        }
      }
    }

    loadDashboardStatus()
    const timer = window.setInterval(loadDashboardStatus, 5000)

    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const loadOllamaStatus = useCallback(async (refresh = false) => {
    try {
      const response = await fetch(
        refresh ? '/api/llm/ollama/status?refresh=true' : '/api/llm/ollama/status',
        {
          method: 'GET',
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        },
      )
      if (!response.ok) return
      const payload = await response.json()
      setOllamaStatus(payload)
      setOllamaError('')
    } catch {
      // Leave current local model indicator visible when backend is unreachable.
    }
  }, [])

  useEffect(() => {
    const initialTimer = window.setTimeout(() => loadOllamaStatus(false), 0)
    const timer = window.setInterval(() => loadOllamaStatus(false), 15000)
    return () => {
      window.clearTimeout(initialTimer)
      window.clearInterval(timer)
    }
  }, [loadOllamaStatus])

  const loadRealtimeStatus = useCallback(async (refresh = false) => {
    try {
      const response = await fetch(
        refresh ? '/api/realtime/status?refresh=true' : '/api/realtime/status',
        {
          method: 'GET',
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        },
      )
      if (!response.ok) return
      const payload = await response.json()
      setRealtimeStatus(payload)
    } catch {
      // Ignore transient offline UI probe errors.
    }
  }, [])

  useEffect(() => {
    const initialTimer = window.setTimeout(() => loadRealtimeStatus(false), 0)
    const timer = window.setInterval(() => loadRealtimeStatus(false), 20000)
    return () => {
      window.clearTimeout(initialTimer)
      window.clearInterval(timer)
    }
  }, [loadRealtimeStatus])

  const handleRealtimeToggle = async () => {
    if (realtimeBusy) return
    setRealtimeBusy(true)
    try {
      const response = await fetch('/api/realtime/permission', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ enabled: !realtimeStatus?.web_research_enabled }),
      })
      if (response.ok) {
        const payload = await response.json()
        setRealtimeStatus(payload)
      }
    } finally {
      setRealtimeBusy(false)
    }
  }

  const loadSuiteStatus = useCallback(async () => {
    try {
      const response = await fetch('/api/capabilities/suite', {
        method: 'GET',
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      })
      if (!response.ok) return
      const payload = await response.json()
      setSuiteStatus(payload)
    } catch {
      // Non-blocking status check.
    }
  }, [])

  useEffect(() => {
    const initialTimer = window.setTimeout(() => loadSuiteStatus(), 0)
    return () => window.clearTimeout(initialTimer)
  }, [loadSuiteStatus])

  const loadBackgroundStatus = useCallback(async () => {
    try {
      const response = await fetch('/api/background/status', {
        method: 'GET',
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      })
      if (!response.ok) return
      const payload = await response.json()
      setBgStatus(payload)
    } catch {
      // Ignore transient HUD telemetry poll errors.
    }
  }, [])

  useEffect(() => {
    const initialTimer = window.setTimeout(() => loadBackgroundStatus(), 0)
    const timer = window.setInterval(() => loadBackgroundStatus(), 5000)
    return () => {
      window.clearTimeout(initialTimer)
      window.clearInterval(timer)
    }
  }, [loadBackgroundStatus])

  const handleRunBackgroundCycle = async () => {
    if (bgBusy) return
    setBgBusy(true)
    try {
      let response = await fetch('/api/background/run-now', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      })
      if (response.status === 401) {
        response = await fetch('/api/background/status', {
          method: 'GET',
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        })
      }
      if (response.ok) {
        const payload = await response.json()
        setBgStatus(payload)
      }
    } finally {
      setBgBusy(false)
    }
  }

  const handleSupabaseAuth = async (mode) => {
    if (sbAuthBusy) return
    if (mode !== 'signout' && (!sbEmail.trim() || sbPassword.length < 6)) {
      setSbAuthNotice('Enter Supabase email and a password of at least 6 characters.')
      return
    }
    setSbAuthBusy(true)
    setSbAuthNotice('')
    try {
      const endpoint =
        mode === 'signup'
          ? '/api/supabase/signup'
          : mode === 'signout'
            ? '/api/supabase/signout'
            : '/api/supabase/auth'
      const body = mode === 'signout' ? undefined : JSON.stringify({ email: sbEmail.trim(), password: sbPassword })
      const response = await fetch(endpoint, {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
          ...(body ? { 'Content-Type': 'application/json' } : {}),
        },
        body,
      })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(payload.detail || `Supabase ${mode} failed.`)
      }
      if (mode === 'signout') {
        setSbAuthNotice('Signed out of Supabase session (read-only mode).')
      } else if (payload.email_confirmation_required) {
        setSbAuthNotice('Account registered. Check your email confirmation link, then sign in.')
      } else {
        setSbPassword('')
        setSbAuthNotice('Supabase authenticated: read/write cloud sync enabled.')
      }
      loadSuiteStatus()
    } catch (err) {
      setSbAuthNotice(err.message || 'Supabase auth request failed.')
    } finally {
      setSbAuthBusy(false)
    }
  }

  const handleOllamaUpdate = async (patch) => {
    if (ollamaBusy) return
    setOllamaBusy(true)
    setOllamaError('')
    try {
      const response = await fetch('/api/llm/ollama/config', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(patch),
      })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) {
        if (response.status === 401) {
          throw new Error('Sign in to change Ollama LLM settings.')
        }
        throw new Error(payload.detail || 'Could not update Ollama configuration.')
      }
      setOllamaStatus(payload)
    } catch (err) {
      setOllamaError(err.message || 'Could not update Ollama settings.')
    } finally {
      setOllamaBusy(false)
    }
  }


  const restartListening = useCallback((delay = 900) => {
    window.clearTimeout(restartTimerRef.current)
    restartTimerRef.current = window.setTimeout(() => {
      if (!activeRef.current || submittingRef.current || window.speechSynthesis?.speaking || !isSupported) return
      armedRef.current = true
      if (!startListening()) armedRef.current = false
    }, delay)
  }, [isSupported, startListening])

  useEffect(() => {
    activeRef.current = true
    const startTimer = window.setTimeout(() => {
      if (!activeRef.current || !isSupported) return
      armedRef.current = true
      if (!startListening()) armedRef.current = false
    }, 600)

    const onVoiceStart = () => {
      setSpeaking(true)
      window.clearTimeout(restartTimerRef.current)
    }
    const onVoiceEnd = () => {
      setSpeaking(false)
      if (activeRef.current && !submittingRef.current) restartListening(900)
    }

    window.addEventListener('personal-ai:voice-start', onVoiceStart)
    window.addEventListener('personal-ai:voice-end', onVoiceEnd)

    return () => {
      activeRef.current = false
      armedRef.current = false
      window.clearTimeout(startTimer)
      window.clearTimeout(restartTimerRef.current)
      window.removeEventListener('personal-ai:voice-start', onVoiceStart)
      window.removeEventListener('personal-ai:voice-end', onVoiceEnd)
      stopListening()
    }
  }, [isSupported, startListening, stopListening, restartListening])

  const createAgentConversation = useCallback((agentName = 'StarV Unified Agent') => {
    const resolvedName = AGENT_ID_BY_NAME[agentName] ? 'StarV Unified Agent' : 'StarV Unified Agent'
    const agentId = AGENT_ID_BY_NAME[resolvedName]

    const conversation = {
      id: crypto.randomUUID(),
      agent_id: agentId,
      title: 'New conversation',
      messages: [],
      updatedAt: new Date().toISOString(),
    }

    activeAgentContextRef.current = {
      agentId,
      conversationId: conversation.id,
    }

    setActiveAgentConversationId(conversation.id)
    setAgentMessages([])
    setAgentResult(null)
    setActiveSection(resolvedName)

    onConversationChange?.(conversation)
  }, [onConversationChange])

  const openAgentConversation = useCallback(async (agentId, conversationId) => {
    const agent = agents[0]
    const resolvedAgentId = agentId || AGENT_ID_BY_NAME[agent.name]

    if (!agent || !conversationId) return

    activeAgentContextRef.current = { agentId: resolvedAgentId, conversationId }

    setActiveSection(agent.name)
    setActiveAgentConversationId(conversationId)
    setAgentMessages([])
    setAgentResult(null)

    try {
      let loadedMessages = []

      if (isAuthenticated) {
        const response = await fetch(
          `/api/conversations/${encodeURIComponent(conversationId)}?agent_id=${encodeURIComponent(resolvedAgentId)}`,
          {
            method: 'GET',
            credentials: 'same-origin',
            headers: { Accept: 'application/json' },
          }
        )

        const payload = await response.json().catch(() => ({}))

        if (!response.ok) {
          throw new Error(
            payload.detail || `Could not load conversation (${response.status}).`
          )
        }

        loadedMessages = Array.isArray(payload.messages)
          ? payload.messages
          : []
      } else {
        const conversation = conversations.find(
          (item) => item.id === conversationId && item.agent_id === resolvedAgentId
        )

        loadedMessages = Array.isArray(conversation?.messages)
          ? conversation.messages
          : []
      }

      const currentContext = activeAgentContextRef.current

      if (
        currentContext?.agentId !== resolvedAgentId ||
        currentContext?.conversationId !== conversationId
      ) return

      setAgentMessages(loadedMessages)
    } catch (error) {
      const currentContext = activeAgentContextRef.current

      if (
        currentContext?.agentId === resolvedAgentId &&
        currentContext?.conversationId === conversationId
      ) {
        setAgentResult({
          status: 'error',
          route: 'conversation',
          message: error.message || 'Could not open this conversation.',
        })
      }
    }
  }, [conversations, isAuthenticated])

  useEffect(() => {
    if (!navigationRequest) return

    const { agent_id: agentId, conversation_id: conversationId } =
      navigationRequest

    const timer = window.setTimeout(() => {
      if (agentId && conversationId) {
        openAgentConversation(agentId, conversationId)
      }
      onNavigationHandled?.()
    }, 0)

    return () => window.clearTimeout(timer)
  }, [navigationRequest, openAgentConversation, onNavigationHandled])
  const executeTask = useCallback(async (rawMessage) => {
    const message = rawMessage.trim()
    if (!message || submittingRef.current) return

    submittingRef.current = true
    setSubmitting(true)
    setResult(null)
    setThinking(true)
    let responseToSpeak = ''

    try {
      const response = await fetch('/api/execute', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, history: messages.slice(-20) }),
      })
      const payload = await response.json().catch(() => ({}))

      if (response.status === 401) {
        const authResult = {
          status: 'unauthenticated',
          route: 'auth',
          message: 'Please sign in to use task execution.',
        }
        setResult(authResult)
        responseToSpeak = authResult.message
      } else {
        if (!response.ok) throw new Error(payload.detail || `The server returned ${response.status}.`)
        if (!payload || !['success', 'blocked', 'waiting_for_approval', 'pending_approval', 'error'].includes(payload.status) || typeof payload.message !== 'string') {
          throw new Error('The server returned an invalid execution response.')
        }
        setResult(payload)
        if (payload.route === 'self_development') {
          setJarvisSelfDevEvent({
            id: Date.now(),
            status: payload.status,
            message: payload.message,
            data: payload.data || {},
          })
          selfDevSectionRef.current?.scrollIntoView({
            behavior: 'smooth',
            block: 'nearest',
          })
        }
        setMessages(previous => [
          ...previous,
          { role: 'user', content: message },
          { role: 'assistant', content: payload.message },
        ].slice(-20))
        responseToSpeak = payload.message
      }
    } catch (error) {
      const errorResult = {
        status: 'error',
        route: 'connection',
        message: error.message || 'Could not connect to StarV.',
      }
      setResult(errorResult)
      responseToSpeak = errorResult.message
    } finally {
      setSubmitting(false)
      submittingRef.current = false
      setThinking(false)
    }

    if (responseToSpeak) {
      if (!speak(responseToSpeak)) restartListening(900)
    } else {
      restartListening(900)
    }
  }, [messages, setThinking, speak, restartListening])

  const executeAgentTask = useCallback(async (rawMessage, historyOverride = null) => {
    const message = rawMessage.trim()

    if (!message || agentSubmittingRef.current) return

    // Capture immutable request ownership before any asynchronous work.
    const context = activeAgentContextRef.current

    if (!context?.agentId || !context?.conversationId) {
      setAgentResult({
        status: 'error',
        route: 'conversation',
        message: 'Create or open an agent conversation before sending a request.',
      })
      return
    }

    const capturedContext = Object.freeze({
      agentId: context.agentId,
      conversationId: context.conversationId,
    })

    if (capturedContext.agentId === 'browser_agent') {
      setAgentResult({
        status: 'blocked',
        route: 'agent',
        message: 'Browser Agent is unavailable until real browser integration is implemented.',
      })
      return
    }

    const requestHistory = Array.isArray(historyOverride)
      ? historyOverride.slice(-20)
      : agentMessages.slice(-20)
    const existingConversation = conversations.find(
      (item) =>
        item.id === capturedContext.conversationId &&
        item.agent_id === capturedContext.agentId
    )

    const isCurrentConversation = () => {
      const current = activeAgentContextRef.current

      return (
        current?.agentId === capturedContext.agentId &&
        current?.conversationId === capturedContext.conversationId
      )
    }

    const persistConversationMessages = (updatedMessages) => {
      onConversationChange?.({
        id: capturedContext.conversationId,
        agent_id: capturedContext.agentId,
        title:
          existingConversation?.title &&
          existingConversation.title !== 'New conversation'
            ? existingConversation.title
            : message.slice(0, 60),
        messages: updatedMessages,
        updatedAt: new Date().toISOString(),
      })
    }

    agentSubmittingRef.current = true
    setAgentSubmitting(true)

    if (isCurrentConversation()) {
      setAgentResult(null)
    }

    try {
      const response = await fetch('/api/execute', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          history: requestHistory,
          agent_id: capturedContext.agentId,
          conversation_id: capturedContext.conversationId,
        }),
      })

      const payload = await response.json().catch(() => ({}))

      let nextResult

      if (response.status === 401) {
        nextResult = {
          status: 'unauthenticated',
          route: 'auth',
          message: 'Please sign in to use agent execution.',
        }
      } else {
        if (!response.ok) {
          throw new Error(
            payload.detail || `The server returned ${response.status}.`
          )
        }

        if (
          !payload ||
          ![
            'success',
            'blocked',
            'waiting_for_approval',
            'pending_approval',
            'error',
          ].includes(payload.status) ||
          typeof payload.message !== 'string'
        ) {
          throw new Error('The server returned an invalid agent execution response.')
        }

        nextResult = payload
      }

      const updatedMessages = [
        ...requestHistory,
        { role: 'user', content: message },
        { role: 'assistant', content: nextResult.message },
      ].slice(-20)

      persistConversationMessages(updatedMessages)

      // Store approval ownership before exposing the approval UI.
      const approvalId = nextResult.data?.approval_id

      if (
        nextResult.status === 'pending_approval' &&
        approvalId
      ) {
        agentApprovalContextsRef.current.set(
          approvalId,
          Object.freeze({
            agentId: capturedContext.agentId,
            conversationId: capturedContext.conversationId,
            messages: updatedMessages,
          })
        )
      }

      // An old response must never overwrite the newly selected workspace.
      if (isCurrentConversation()) {
        setAgentMessages(updatedMessages)
        setAgentResult(nextResult)
      }
    } catch (error) {
      const errorResult = {
        status: 'error',
        route: 'connection',
        message: error.message || 'Could not connect to StarV.',
      }

      const updatedMessages = [
        ...requestHistory,
        { role: 'user', content: message },
        { role: 'assistant', content: errorResult.message },
      ].slice(-20)

      persistConversationMessages(updatedMessages)

      if (isCurrentConversation()) {
        setAgentMessages(updatedMessages)
        setAgentResult(errorResult)
      }
    } finally {
      agentSubmittingRef.current = false
      setAgentSubmitting(false)
    }
  }, [agentMessages, conversations, onConversationChange])
  const handleEditAgentMessage = useCallback((messageIndex, editedText) => {
    const message = String(editedText ?? '').trim()

    if (
      !message ||
      !Number.isInteger(messageIndex) ||
      agentSubmittingRef.current ||
      agentApprovalBusyRef.current
    ) return

    const context = activeAgentContextRef.current

    if (!context?.agentId || !context?.conversationId) return
    if (context.agentId === 'browser_agent') return
    if (agentMessages[messageIndex]?.role !== 'user') return

    const hasActiveApproval = Array.from(
      agentApprovalContextsRef.current.values()
    ).some((approvalContext) =>
      approvalContext.agentId === context.agentId &&
      approvalContext.conversationId === context.conversationId
    )

    if (
      hasActiveApproval ||
      ['pending_approval', 'waiting_for_approval'].includes(agentResult?.status)
    ) return

    const historyPrefix = agentMessages.slice(0, messageIndex)

    executeAgentTask(message, historyPrefix)
  }, [agentMessages, agentResult, executeAgentTask])

  const approveAgentTask = useCallback(async (approvalId) => {
    if (!approvalId || agentApprovalBusyRef.current) return

    const capturedContext = agentApprovalContextsRef.current.get(approvalId)

    if (
      !capturedContext?.agentId ||
      !capturedContext?.conversationId ||
      !Array.isArray(capturedContext.messages)
    ) {
      setAgentResult({
        status: 'error',
        route: 'approval',
        message: 'The original agent conversation context is unavailable. The approval was not executed.',
      })
      return
    }

    const isOriginalConversationActive = () => {
      const current = activeAgentContextRef.current

      return (
        current?.agentId === capturedContext.agentId &&
        current?.conversationId === capturedContext.conversationId
      )
    }

    const persistApprovalMessages = (updatedMessages) => {
      const existingConversation = conversations.find(
        (item) =>
          item.id === capturedContext.conversationId &&
          item.agent_id === capturedContext.agentId
      )

      const firstUserMessage = updatedMessages.find(
        (item) => item.role === 'user'
      )?.content

      onConversationChange?.({
        id: capturedContext.conversationId,
        agent_id: capturedContext.agentId,
        title:
          existingConversation?.title &&
          existingConversation.title !== 'New conversation'
            ? existingConversation.title
            : (firstUserMessage || 'Agent conversation').slice(0, 60),
        messages: updatedMessages,
        updatedAt: new Date().toISOString(),
      })
    }

    agentApprovalBusyRef.current = true
    setAgentApprovalBusy(true)

    try {
      const approveResponse = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/approve`,
        {
          method: 'POST',
          credentials: 'same-origin',
        }
      )

      const approvePayload = await approveResponse.json().catch(() => ({}))

      if (!approveResponse.ok || approvePayload.status !== 'approved') {
        throw new Error(
          typeof approvePayload.detail === 'string'
            ? approvePayload.detail
            : 'The agent task could not be approved.'
        )
      }

      const executeResponse = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/execute`,
        {
          method: 'POST',
          credentials: 'same-origin',
        }
      )

      const executePayload = await executeResponse.json().catch(() => ({}))
      const normalized = executePayload.result || {}
      const isReconciliation =
        executeResponse.status === 409 &&
        normalized.status === 'reconciliation_required'

      if (!executeResponse.ok && !isReconciliation) {
        throw new Error(
          typeof executePayload.detail === 'string'
            ? executePayload.detail
            : 'The approved agent task could not be executed.'
        )
      }

      const verifiedSuccess =
        executePayload.status === 'completed' &&
        normalized.status === 'success' &&
        normalized.verified === true

      const nextResult = {
        status: isReconciliation
          ? 'reconciliation_required'
          : verifiedSuccess ? 'success' : 'error',
        route: 'approval',
        message: normalized.message || (
          verifiedSuccess
            ? 'The approved agent task completed successfully.'
            : 'The approved agent task did not complete with verified success.'
        ),
        data: isReconciliation
          ? {
              ...(normalized.data || {}),
              execution: executePayload.execution,
            }
          : executePayload,
      }

      const updatedMessages = [
        ...capturedContext.messages,
        { role: 'assistant', content: nextResult.message },
      ].slice(-20)

      persistApprovalMessages(updatedMessages)

      if (isOriginalConversationActive()) {
        setAgentMessages(updatedMessages)
        setAgentResult(nextResult)
      }

      if (!isReconciliation) {
        agentApprovalContextsRef.current.delete(approvalId)
      }
    } catch (error) {
      const errorResult = {
        status: 'error',
        route: 'approval',
        message: error.message || 'Agent approval or execution failed.',
      }

      const updatedMessages = [
        ...capturedContext.messages,
        { role: 'assistant', content: errorResult.message },
      ].slice(-20)

      persistApprovalMessages(updatedMessages)

      // Preserve the original context for diagnosis or a later recovery.
      agentApprovalContextsRef.current.set(
        approvalId,
        Object.freeze({
          ...capturedContext,
          messages: updatedMessages,
        })
      )

      if (isOriginalConversationActive()) {
        setAgentMessages(updatedMessages)
        setAgentResult(errorResult)
      }
    } finally {
      agentApprovalBusyRef.current = false
      setAgentApprovalBusy(false)
    }
  }, [conversations, onConversationChange])

  const rejectAgentTask = useCallback(async (approvalId) => {
    if (!approvalId || agentApprovalBusyRef.current) return

    const capturedContext = agentApprovalContextsRef.current.get(approvalId)

    if (
      !capturedContext?.agentId ||
      !capturedContext?.conversationId ||
      !Array.isArray(capturedContext.messages)
    ) {
      setAgentResult({
        status: 'error',
        route: 'approval',
        message: 'The original agent conversation context is unavailable. The rejection was not submitted.',
      })
      return
    }

    const isOriginalConversationActive = () => {
      const current = activeAgentContextRef.current

      return (
        current?.agentId === capturedContext.agentId &&
        current?.conversationId === capturedContext.conversationId
      )
    }

    agentApprovalBusyRef.current = true
    setAgentApprovalBusy(true)

    try {
      const response = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/reject`,
        {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
        }
      )

      const payload = await response.json().catch(() => ({}))

      if (!response.ok || payload.status !== 'rejected') {
        throw new Error(
          typeof payload.detail === 'string'
            ? payload.detail
            : 'The agent task could not be rejected.'
        )
      }

      const nextResult = {
        status: 'blocked',
        route: 'approval',
        message: 'The agent task was rejected. No execution was requested.',
      }

      const updatedMessages = [
        ...capturedContext.messages,
        { role: 'assistant', content: nextResult.message },
      ].slice(-20)

      const existingConversation = conversations.find(
        (item) =>
          item.id === capturedContext.conversationId &&
          item.agent_id === capturedContext.agentId
      )

      const firstUserMessage = updatedMessages.find(
        (item) => item.role === 'user'
      )?.content

      onConversationChange?.({
        id: capturedContext.conversationId,
        agent_id: capturedContext.agentId,
        title:
          existingConversation?.title &&
          existingConversation.title !== 'New conversation'
            ? existingConversation.title
            : (firstUserMessage || 'Agent conversation').slice(0, 60),
        messages: updatedMessages,
        updatedAt: new Date().toISOString(),
      })

      if (isOriginalConversationActive()) {
        setAgentMessages(updatedMessages)
        setAgentResult(nextResult)
      }

      agentApprovalContextsRef.current.delete(approvalId)
    } catch (error) {
      const errorResult = {
        status: 'error',
        route: 'approval',
        message: error.message || 'Could not reject the agent task.',
      }

      if (isOriginalConversationActive()) {
        setAgentResult(errorResult)
      }
    } finally {
      agentApprovalBusyRef.current = false
      setAgentApprovalBusy(false)
    }
  }, [conversations, onConversationChange])
  const approveAndExecute = useCallback(async (approvalId) => {
    if (!approvalId || approvalBusy) return

    setApprovalBusy(true)
    setThinking(true)

    try {
      const approveResponse = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/approve`,
        { method: 'POST', credentials: 'same-origin' }
      )
      const approvePayload = await approveResponse.json().catch(() => ({}))

      if (!approveResponse.ok || approvePayload.status !== 'approved') {
        throw new Error(
          typeof approvePayload.detail === 'string'
            ? approvePayload.detail
            : 'The task could not be approved.'
        )
      }

      const executeResponse = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/execute`,
        { method: 'POST', credentials: 'same-origin' }
      )
      const executePayload = await executeResponse.json().catch(() => ({}))
      const normalized = executePayload.result || {}
      const isReconciliation =
        executeResponse.status === 409 &&
        normalized.status === 'reconciliation_required'

      if (!executeResponse.ok && !isReconciliation) {
        throw new Error(
          typeof executePayload.detail === 'string'
            ? executePayload.detail
            : 'The approved task could not be executed.'
        )
      }
      const verifiedSuccess =
        executePayload.status === 'completed' &&
        normalized.status === 'success' &&
        normalized.verified === true

      const nextResult = {
        status: isReconciliation
          ? 'reconciliation_required'
          : verifiedSuccess ? 'success' : 'error',
        route: 'action',
        message: normalized.message || (
          verifiedSuccess
            ? 'The approved task completed successfully.'
            : 'The approved task did not complete with verified success.'
        ),
        data: isReconciliation
          ? {
              ...(normalized.data || {}),
              execution: executePayload.execution,
            }
          : executePayload,
      }

      setResult(nextResult)
      setMessages(previous => [
        ...previous,
        { role: 'assistant', content: nextResult.message },
      ].slice(-20))
    } catch (error) {
      setResult({
        status: 'error',
        route: 'approval',
        message: error.message || 'Approval or execution failed.',
      })
    } finally {
      setApprovalBusy(false)
      setThinking(false)
    }
  }, [approvalBusy, setThinking])

  const rejectApproval = useCallback(async (approvalId) => {
    if (!approvalId || approvalBusy) return

    setApprovalBusy(true)

    try {
      const response = await fetch(
        `/api/approvals/${encodeURIComponent(approvalId)}/reject`,
        {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
        }
      )
      const payload = await response.json().catch(() => ({}))

      if (!response.ok || payload.status !== 'rejected') {
        throw new Error(
          typeof payload.detail === 'string'
            ? payload.detail
            : 'The task could not be rejected.'
        )
      }

      setResult({
        status: 'blocked',
        route: 'approval',
        message: 'The task was rejected. No execution was requested.',
      })
    } catch (error) {
      setResult({
        status: 'error',
        route: 'approval',
        message: error.message || 'Could not reject the task.',
      })
    } finally {
      setApprovalBusy(false)
    }
  }, [approvalBusy])

  useEffect(() => {
    if (!transcript.trim() || !armedRef.current) return
    armedRef.current = false
    window.clearTimeout(restartTimerRef.current)
    executeTask(transcript)
  }, [transcript, executeTask])

  const handleSubmit = (event) => {
    event.preventDefault()
    if (!command.trim() || submitting) return
    const value = command
    setCommand('')
    executeTask(value)
  }

  const toggleVoice = () => {
    if (!isSupported) return
    if (voiceState === 'listening') {
      armedRef.current = false
      stopListening()
    } else {
      armedRef.current = true
      startListening()
    }
  }

  const quickCommand = (value) => setCommand(value)

  const healthPct = bgStatus?.system_health_percent ?? (dashboardStatus ? 100 : 94)
  const powerPct = bgStatus?.power_level_percent ?? 100
  const cpuCores = Array.isArray(bgStatus?.cpu?.cores) && bgStatus.cpu.cores.length > 0
    ? bgStatus.cpu.cores
    : [
        { core: 'CORE 1', percent: Math.round(dashboardStatus?.system?.cpu_percent ?? 18) },
        { core: 'CORE 2', percent: 14 },
        { core: 'CORE 3', percent: 22 },
        { core: 'CORE 4', percent: 12 },
      ]
  const ramPercent = Math.round(bgStatus?.memory?.ram_percent ?? dashboardStatus?.system?.ram_percent ?? 0)
  const swapPercent = Math.round(bgStatus?.memory?.swap_percent ?? 0)
  const activeWorks = Array.isArray(bgStatus?.works) ? bgStatus.works : []
  const statusBlocks = 20
  const filledBlocks = Math.max(1, Math.min(statusBlocks, Math.round((healthPct / 100) * statusBlocks)))

  return (
    <div className={`mdc-page ${speaking ? 'is-speaking' : ''}`}>
      <main className="mdc-main">
        <header className="mdc-topbar mdc-jarvis-topbar">
          <div className="mdc-hud-top-left">
            <span>STARV OS Ver. V4.1</span>
            <span className="mdc-system-status">
              <i /> STATUS: <strong>{bgStatus?.background_running === false ? 'STANDBY' : 'ONLINE'}</strong>
            </span>
          </div>
          <div className="mdc-jarvis-banner">
            <strong>JARVIS</strong>
            <small>JUST A RATHER VERY INTELLIGENT SYSTEM</small>
          </div>
          <div className="mdc-hud-top-right">
            <span>DATE: {clock.toLocaleDateString()}</span>
            <span>TIME: <strong>{clock.toLocaleTimeString()}</strong></span>
            <button type="button" className="mdc-top-icon" aria-label="Search commands" onClick={() => quickCommand('List workflows or run status check')}><Search size={14} /></button>
            <button type="button" className="mdc-top-icon" aria-label="Applications" onClick={() => setActiveSection('Android Devices')}><Grid3X3 size={14} /></button>
            <button type="button" className="mdc-top-icon" aria-label="Notifications" onClick={handleRunBackgroundCycle}><Bell size={14} /></button>
            <button type="button" className="mdc-top-icon" aria-label="Settings" onClick={() => selfDevSectionRef.current?.scrollIntoView({ behavior: 'smooth' })}><Settings size={14} /></button>
            <div className="mdc-profile"><span>J</span><div><strong>Operator</strong><small>MK-VII</small></div></div>
          </div>
        </header>

        <div className="mdc-dashboard">
          {activeSection === 'Android Devices' ? (
            <AndroidDevicesWorkspace
              onBack={() => setActiveSection('Command Center')}
            />
          ) : agents.some(agent => agent.name === activeSection) ? (
            <AgentWorkspace
              agent={agents.find(agent => agent.name === activeSection)}
              dashboardStatus={dashboardStatus}
              onBack={() => setActiveSection('Command Center')}
              onRun={executeAgentTask}
              onEditMessage={handleEditAgentMessage}
              submitting={agentSubmitting}
              result={agentResult}
              onApprove={approveAgentTask}
              onReject={rejectAgentTask}
              approvalBusy={agentApprovalBusy}
              conversations={conversations}
              activeConversationId={activeAgentConversationId}
              messages={agentMessages}
              onNewChat={() => createAgentConversation(activeSection)}
              onOpenConversation={openAgentConversation}
            />
          ) : (
            <>
          {/* 3-COLUMN J.A.R.V.I.S. COCKPIT HUD */}
          <section className="mdc-cockpit-grid">
            {/* LEFT TELEMETRY COLUMN */}
            <div className="mdc-col-left">
              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>SYSTEM DIAGNOSTICS</span><small>CYCLE #{bgStatus?.cycle_count ?? 1}</small></div>
                <div className="mdc-diag-hero">
                  <div className="mdc-ekg-circle" aria-hidden="true">
                    <svg viewBox="0 0 60 60">
                      <circle cx="30" cy="30" r="26" fill="none" stroke="#38d9f3" strokeOpacity=".45" />
                      <path d="M8 31 H18 L22 18 L28 42 L33 24 L37 31 H52" fill="none" stroke="#78f4ff" strokeWidth="2" />
                    </svg>
                  </div>
                  <div className="mdc-diag-readout">
                    <strong>{healthPct}%</strong>
                    <small>SYSTEM HEALTH</small>
                  </div>
                  <div className="mdc-diag-gauge" aria-hidden="true">
                    <Meter label="DISK" value={Math.round(bgStatus?.memory?.disk_percent ?? dashboardStatus?.system?.disk_percent ?? 0)} detail="" />
                  </div>
                </div>
                {dashboardError && <div className="mdc-panel-note">{dashboardError}</div>}
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>CPU USAGE</span><small>{bgStatus?.cpu?.average_percent ?? 0}% AVG</small></div>
                <div className="mdc-bar-list">
                  {cpuCores.map(item => (
                    <div className="mdc-bar-row" key={item.core}>
                      <span>{item.core}</span>
                      <div className="mdc-bar-track"><i style={{ width: `${Math.min(100, Math.max(4, item.percent))}%` }} /></div>
                      <strong>{Math.round(item.percent)}%</strong>
                    </div>
                  ))}
                </div>
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>MEMORY USAGE</span><small>{dashboardStatus?.memory?.entries ?? 0} ENTRIES</small></div>
                <div className="mdc-bar-list">
                  <div className="mdc-bar-row">
                    <span>RAM</span>
                    <div className="mdc-bar-track"><i style={{ width: `${Math.min(100, Math.max(4, ramPercent))}%` }} /></div>
                    <strong>{ramPercent}%</strong>
                  </div>
                  <div className="mdc-bar-row">
                    <span>SWAP</span>
                    <div className="mdc-bar-track"><i style={{ width: `${Math.min(100, Math.max(2, swapPercent))}%` }} /></div>
                    <strong>{swapPercent}%</strong>
                  </div>
                </div>
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>NETWORK STATUS</span><small>BACKGROUND LINK</small></div>
                <div className="mdc-net-stats">
                  <div><small>UPLINK</small><strong>{bgStatus?.network?.uplink_mbps ?? 0} Mbps</strong></div>
                  <div><small>DOWNLINK</small><strong>{bgStatus?.network?.downlink_mbps ?? 0} Mbps</strong></div>
                </div>
                <NetworkSparkline points={bgStatus?.network?.waveform} />
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>ENVIRONMENT</span><small>STARV CORE &amp; CLOUD</small></div>
                <div className="mdc-bar-list">
                  <div className="mdc-bar-row">
                    <span>OLLAMA</span>
                    <div className="mdc-bar-track"><i style={{ width: ollamaStatus?.available && ollamaStatus?.enabled ? '100%' : '35%' }} /></div>
                    <strong>{ollamaStatus?.available && ollamaStatus?.enabled ? 'ACTIVE' : 'READY'}</strong>
                  </div>
                  <div className="mdc-bar-row">
                    <span>SUPABASE</span>
                    <div className="mdc-bar-track"><i style={{ width: suiteStatus?.supabase_langchain?.can_write ? '100%' : (suiteStatus?.supabase_langchain?.configured ? '65%' : '15%') }} /></div>
                    <strong>{suiteStatus?.supabase_langchain?.can_write ? 'RW' : 'LINKED'}</strong>
                  </div>
                  <div className="mdc-bar-row">
                    <span>VOICE AI</span>
                    <div className="mdc-bar-track"><i style={{ width: isSupported ? '100%' : '20%' }} /></div>
                    <strong>{isSupported ? 'ARMED' : 'N/A'}</strong>
                  </div>
                </div>
              </article>
            </div>

            {/* CENTER ARC REACTOR SHOWPIECE */}
            <div className="mdc-col-center">
              <div className="mdc-center-pods">
                <div className="mdc-hud-pod">
                  <small>POWER LEVEL</small>
                  <strong>{powerPct}%</strong>
                  <span>CURRENTLY</span>
                  <div className="mdc-pod-sub">
                    <small>HOLDING</small>
                    <strong>{healthPct}%</strong>
                    <span>STABLE</span>
                  </div>
                </div>

                <JarvisArcReactor powerPct={powerPct} />

                <div className="mdc-hud-pod right">
                  <small>SYSTEM UPTIME</small>
                  <strong className="mono">{bgStatus?.uptime_formatted || '00:00:00:00'}</strong>
                  <div className="mdc-pod-sub">
                    <small>ACTIVE PROCESSES</small>
                    <strong>{bgStatus?.active_processes ?? 0}</strong>
                  </div>
                  <div className="mdc-pod-sub">
                    <small>THREATS DETECTED</small>
                    <strong>{bgStatus?.threats_detected ?? 0}</strong>
                  </div>
                </div>
              </div>

              <div className="mdc-holo-row">
                <button type="button" className="mdc-holo-chip" onClick={() => createAgentConversation('Memory Agent')}>
                  <Brain size={14} /> NEURAL CORE
                </button>
                <button type="button" className="mdc-holo-chip" onClick={() => setActiveSection('Android Devices')}>
                  <Smartphone size={14} /> MULTI-DEVICE
                </button>
                <button type="button" className="mdc-holo-chip" onClick={() => loadRealtimeStatus(true)}>
                  <Globe2 size={14} /> ONLINE WEB SYNC
                </button>
                <button type="button" className="mdc-holo-chip" onClick={() => selfDevSectionRef.current?.scrollIntoView({ behavior: 'smooth' })}>
                  <Database size={14} /> SELF-DEV PIPELINE
                </button>
              </div>

              <div className="mdc-status-banner">
                <small>SYSTEM STATUS</small>
                <strong>{bgStatus?.status || 'ALL SYSTEMS OPERATIONAL'}</strong>
                <div className="mdc-segment-bar" aria-label="Operational health meter">
                  {Array.from({ length: statusBlocks }, (_, i) => (
                    <i key={i} className={i < filledBlocks ? 'on' : ''} />
                  ))}
                </div>
              </div>
            </div>

            {/* RIGHT OPERATIONS & BACKGROUND WORKS COLUMN */}
            <div className="mdc-col-right">
              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading">
                  <span>ALWAYS-RUNNING WORKS</span>
                  <button type="button" className="mdc-mini-btn" disabled={bgBusy} onClick={handleRunBackgroundCycle}>
                    <RefreshCw size={11} /> {bgBusy ? 'SYNC' : 'PULSE'}
                  </button>
                </div>
                <div className="mdc-works-list">
                  {activeWorks.map(work => (
                    <div className="mdc-work-row" key={work.work_id}>
                      <span className="mdc-work-code">{work.work_code}</span>
                      <div className="mdc-work-meta">
                        <strong>{work.title}</strong>
                        <small>{work.detail}</small>
                      </div>
                      <span className={`mdc-work-badge ${String(work.status || '').toLowerCase()}`}>{work.status}</span>
                    </div>
                  ))}
                </div>
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading">
                  <span>ENGINE &amp; SUPABASE DIAGNOSTICS</span>
                  <small>{ollamaStatus?.selected_model || 'STARV LOCAL'}</small>
                </div>
                <div className="mdc-suit-split">
                  <div className="mdc-suit-wireframe" aria-hidden="true">
                    <Cpu size={30} />
                    <small>{ollamaStatus?.local_model || 'STARV BPE-V5'}</small>
                  </div>
                  <div className="mdc-suit-rows">
                    <div><span>OLLAMA ENGINE</span><strong>{ollamaStatus?.available ? (ollamaStatus?.enabled ? '100%' : 'READY') : 'OFFLINE'}</strong></div>
                    <div><span>SUPABASE CLOUD</span><strong>{suiteStatus?.supabase_langchain?.can_write ? 'RW 100%' : 'READ'}</strong></div>
                    <div><span>GOOGLE MAPS</span><strong>{suiteStatus?.google_maps?.ready ? 'READY' : 'STANDBY'}</strong></div>
                    <div><span>RESEARCH GUARD</span><strong>{suiteStatus?.research_and_astra?.hallucination_guard ? 'ARMED' : 'READY'}</strong></div>
                    <div><span>SELF-DEV GUARD</span><strong>{jarvisSelfDevEvent ? 'ACTIVE' : '100%'}</strong></div>
                  </div>
                </div>
                <div className="mdc-ollama-controls">
                  {Array.isArray(ollamaStatus?.models) && ollamaStatus.models.length > 0 && (
                    <select
                      aria-label="Ollama model"
                      value={ollamaStatus?.selected_model || ''}
                      disabled={ollamaBusy}
                      onChange={event => handleOllamaUpdate({ model: event.target.value })}
                    >
                      {ollamaStatus.models.map(item => (
                        <option key={item.name} value={item.name}>{item.name}</option>
                      ))}
                    </select>
                  )}
                  <button type="button" disabled={ollamaBusy || !ollamaStatus?.available} onClick={() => handleOllamaUpdate({ enabled: !ollamaStatus?.enabled })}>
                    {ollamaStatus?.enabled ? 'OLLAMA ON' : 'ENABLE OLLAMA'}
                  </button>
                  <button type="button" disabled={ollamaBusy} onClick={() => loadOllamaStatus(true)}>REFRESH</button>
                </div>
                {suiteStatus?.supabase_langchain?.configured && (
                  <div className="mdc-ollama-controls">
                    {suiteStatus?.supabase_langchain?.can_write ? (
                      <button type="button" disabled={sbAuthBusy} onClick={() => handleSupabaseAuth('signout')}>
                        {sbAuthBusy ? '...' : 'SUPABASE SIGN OUT'}
                      </button>
                    ) : (
                      <>
                        <input type="email" aria-label="Supabase email" value={sbEmail} disabled={sbAuthBusy} onChange={e => setSbEmail(e.target.value)} placeholder="Supabase email" />
                        <input type="password" aria-label="Supabase password" value={sbPassword} disabled={sbAuthBusy} onChange={e => setSbPassword(e.target.value)} placeholder="Password" />
                        <button type="button" disabled={sbAuthBusy} onClick={() => handleSupabaseAuth('signin')}>SB IN</button>
                        <button type="button" disabled={sbAuthBusy} onClick={() => handleSupabaseAuth('signup')}>SB UP</button>
                      </>
                    )}
                  </div>
                )}
                {(ollamaError || sbAuthNotice) && <div className="mdc-panel-note">{ollamaError || sbAuthNotice}</div>}
              </article>

              <article className="mdc-panel mdc-hud-panel">
                <div className="mdc-panel-heading"><span>TARGETING &amp; LIVE WEB RADAR</span><small>{realtimeStatus?.online_reachable ? 'LOCKED ON' : 'STANDBY'}</small></div>
                <div className="mdc-target-split">
                  <TargetingRadar locked={Boolean(realtimeStatus?.online_reachable)} />
                  <div className="mdc-suit-rows">
                    <div><span>LIVE SOURCES</span><strong>{(realtimeStatus?.providers || []).length}</strong></div>
                    <div><span>ONLINE LINK</span><strong>{realtimeStatus?.online_reachable ? 'ONLINE' : 'STANDBY'}</strong></div>
                    <div><span>WEB RESEARCH</span><strong>{realtimeStatus?.web_research_enabled ? 'ARMED' : 'OFF'}</strong></div>
                  </div>
                </div>
                <div className="mdc-ollama-controls">
                  <button type="button" disabled={realtimeBusy} onClick={() => loadRealtimeStatus(true)}>CHECK ONLINE</button>
                  <button type="button" disabled={realtimeBusy} onClick={handleRealtimeToggle}>{realtimeStatus?.web_research_enabled ? 'WEB ON' : 'WEB OFF'}</button>
                  <button type="button" disabled={bgBusy} onClick={handleRunBackgroundCycle}>{bgBusy ? 'SYNCING...' : 'RUN BG SWEEP'}</button>
                </div>
              </article>
            </div>
          </section>

          {/* UNIFIED SINGLE J.A.R.V.I.S. AGENT DOCK (ALL WORKS CONSOLIDATED) */}
          <nav className="mdc-tactical-dock mdc-unified-agent-dock" aria-label="StarV Unified Agent">
            <button
              type="button"
              className="mdc-unified-agent-btn"
              onClick={() => createAgentConversation('StarV Unified Agent')}
            >
              <Cpu size={16} />
              <span className="mdc-unified-copy">
                <strong>J.A.R.V.I.S. UNIFIED AGENT</strong>
                <small>ALL 12 WORKS IN ONE: ANDROID · CODING · RESEARCH · MEMORY · BROWSER · TASK · SYSTEM · SELF-DEV · WORKFLOWS · NEW TASK · CALENDAR · SESSIONS</small>
              </span>
              <span className="mdc-unified-launch">OPEN UNIFIED AGENT <ArrowRight size={14} /></span>
            </button>
          </nav>

          {/* BACKGROUND MISSION TIMELINE STRIP */}
          <section className="mdc-panel mdc-hud-panel mdc-mission-strip">
            <div className="mdc-panel-heading"><span>MISSION TIMELINE &amp; SESSION LOG</span><small>{messages.length} MSGS</small></div>
            <div className="mdc-timeline-row">
              {timeline.map(item => (
                <div className={`mdc-timeline-pill ${item.state}`} key={item.time}>
                  <time>{item.time}</time>
                  <strong>{item.title}</strong>
                </div>
              ))}
            </div>
          </section>

          {result && <ExecutionResult result={result} onApprove={approveAndExecute} onReject={rejectApproval} approvalBusy={approvalBusy} />}

          <section ref={selfDevSectionRef} className="mdc-panel mdc-selfdev-panel" aria-label="JARVIS Self-Development System">
            <div className="mdc-panel-heading">
              <span>SELF-DEVELOPMENT SYSTEM</span>
              <small>{jarvisSelfDevEvent ? `JARVIS ${String(jarvisSelfDevEvent.status || 'ACTIVE').toUpperCase()}` : 'JARVIS WORKING SYSTEM'}</small>
            </div>
            <SelfDevelopmentPanel
              embedded
              isAuthenticated={isAuthenticated}
              jarvisSelfDevEvent={jarvisSelfDevEvent}
            />
          </section>

          {!isSupported && <div className="mdc-browser-warning">Speech recognition is not supported in this browser. Try a supported browser and allow microphone access.</div>}
          {voiceError && <div className="mdc-browser-warning">{voiceError}</div>}
            </>
          )}
        </div>

        <footer className="mdc-footer">
          <div className="mdc-footer-orb" aria-label="JARVIS voice assistant"><VoiceOrb compact showStatus /></div>
          <div className="mdc-environment"><span><HardDrive size={13} /> BG ACTIVE</span><span><Mic size={13} /> VOICE {isSupported ? 'ARMED' : 'N/A'}</span><span><Activity size={13} /> {activeWorks.length || 9} WORKS LINKED</span></div>
          <form className="mdc-talk-form" onSubmit={handleSubmit}>
            <button type="button" className="mdc-talk-mic" onClick={toggleVoice} aria-label="Toggle voice"><Mic size={18} /></button>
            <div className="mdc-talk-copy"><strong>TALK TO JARVIS</strong><small>{submitting ? 'PROCESSING YOUR REQUEST...' : voiceState === 'listening' ? (interimTranscript ? `LISTENING: "${interimTranscript}"` : 'LISTENING FOR YOUR COMMAND...') : 'ENTER A COMMAND OR USE YOUR VOICE'}</small></div>
            <input value={command} onChange={event => setCommand(event.target.value)} placeholder="Type your command here..." aria-label="Command" />
            <button type="submit" disabled={submitting || !command.trim()}>{submitting ? '...' : <>SEND <ArrowRight size={15} /></>}</button>
          </form>
          <button className="mdc-briefing" onClick={() => setCommand('Give me a summary of the current session')}><MessageSquareText size={15} /> SESSION SUMMARY</button>
        </footer>
      </main>
    </div>
  )
}













