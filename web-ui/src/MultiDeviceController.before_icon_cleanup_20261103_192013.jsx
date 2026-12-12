import { useCallback, useEffect, useRef, useState } from 'react'
import { useVoice } from './VoiceContext'
import VoiceOrb from './VoiceOrb'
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
}

const agents = [
  { icon: 'Ã¢Å’Ëœ', name: 'Coding Agent', detail: 'Code generation & debugging', status: 'STANDBY' },
  { icon: 'Ã¢Å’â€¢', name: 'Research Agent', detail: 'Research & information', status: 'STANDBY' },
  { icon: 'Ã¢â€”Ë†', name: 'Memory Agent', detail: 'Knowledge & recall', status: 'ACTIVE' },
  { icon: 'Ã¢â€”Å½', name: 'Browser Agent', detail: 'Web navigation', status: 'STANDBY' },
  { icon: 'Ã¢â€”â€¡', name: 'Task Agent', detail: 'Task planning & execution', status: 'READY' },
  { icon: 'Ã¢Å¡â„¢', name: 'System Agent', detail: 'System operations', status: 'READY' },
]

const timeline = [
  { time: '09:00', title: 'System initialized', detail: 'Personal-AI core started', state: 'done' },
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
        <strong>{STATUS_LABELS[result.status] || 'Personal-AI response'}</strong>
        <small>{result.route || 'SYSTEM RESPONSE'}</small>
      </div>
      <p>{result.message}</p>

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

function AgentWorkspace({ agent, dashboardStatus, onBack, onRun, submitting, result, onApprove, onReject, approvalBusy }) {
  const [workspaceCommand, setWorkspaceCommand] = useState('')

  const descriptions = {
    'Coding Agent': 'Code generation, debugging and development tasks.',
    'Memory Agent': 'Explore and work with the existing local memory system.',
    'System Agent': 'Inspect system telemetry and request system operations.',
    'Task Agent': 'Plan tasks and execute approved actions through the orchestrator.',
    'Research Agent': 'Submit research questions through the existing research pipeline.',
    'Browser Agent': 'Browser automation is not connected yet. Integration is pending.',
  }

  const handleSubmit = (event) => {
    event.preventDefault()
    if (!workspaceCommand.trim() || submitting) return
    onRun(workspaceCommand.trim())
    setWorkspaceCommand('')
  }

  const isBrowser = agent.name === 'Browser Agent'

  return (
    <section className="mdc-workspace">
      <div className="mdc-workspace-heading">
        <button type="button" className="mdc-text-link" onClick={onBack}>
          â† BACK TO COMMAND CENTER
        </button>
        <span className="mdc-workspace-label">AGENT WORKSPACE</span>
      </div>

      <article className="mdc-panel mdc-workspace-main">
        <div className="mdc-workspace-title">
          <span className="mdc-agent-icon">{agent.icon}</span>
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

        {isBrowser ? (
          <div className="mdc-workspace-notice">
            Browser automation is not implemented or connected yet.
            No browser actions will be simulated.
          </div>
        ) : (
          <>
            <form className="mdc-workspace-form" onSubmit={handleSubmit}>
              <label htmlFor="agent-workspace-command">ENTER YOUR COMMAND</label>
              <textarea
                id="agent-workspace-command"
                value={workspaceCommand}
                onChange={event => setWorkspaceCommand(event.target.value)}
                placeholder={`Give ${agent.name} a task...`}
                rows={4}
              />
              <button type="submit" disabled={submitting || !workspaceCommand.trim()}>
                {submitting ? 'PROCESSING...' : 'EXECUTE THROUGH PERSONAL-AI'}
              </button>
            </form>
            <p className="mdc-workspace-note">
              Requests use the existing shared orchestrator, authentication,
              permissions and approval workflow.
            </p>
            {result && <ExecutionResult result={result} onApprove={onApprove} onReject={onReject} approvalBusy={approvalBusy} />}
          </>
        )}
      </article>
    </section>
  )
}
function Icon({ children }) {
  return <span className="mdc-icon" aria-hidden="true">{children}</span>
}

function Globe() {
  return (
    <div className="mdc-globe-wrap" aria-label="Personal AI core visualization">
      <div className="mdc-globe-label">J.A.R.V.I.S <span>AI CORE</span></div>
      <svg className="mdc-globe" viewBox="0 0 420 320" role="img">
        <defs>
          <radialGradient id="globeFill">
            <stop offset="0%" stopColor="#16c8ed" stopOpacity=".2" />
            <stop offset="75%" stopColor="#087aab" stopOpacity=".05" />
            <stop offset="100%" stopColor="#061b2a" stopOpacity="0" />
          </radialGradient>
          <filter id="glow">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
        </defs>
        <ellipse cx="210" cy="160" rx="150" ry="145" fill="url(#globeFill)" stroke="#20c8ec" strokeOpacity=".55" />
        <ellipse cx="210" cy="160" rx="150" ry="55" fill="none" stroke="#20c8ec" strokeOpacity=".7" transform="rotate(-30 210 160)" />
        <ellipse cx="210" cy="160" rx="150" ry="55" fill="none" stroke="#20c8ec" strokeOpacity=".55" transform="rotate(30 210 160)" />
        <ellipse cx="210" cy="160" rx="55" ry="145" fill="none" stroke="#20c8ec" strokeOpacity=".55" />
        <ellipse cx="210" cy="160" rx="105" ry="145" fill="none" stroke="#20c8ec" strokeOpacity=".3" />
        <path d="M60 160 H360 M80 110 Q210 145 340 110 M80 210 Q210 175 340 210" fill="none" stroke="#20c8ec" strokeOpacity=".45" />
        <path d="M210 15 V305 M70 85 L350 235 M70 235 L350 85" stroke="#20c8ec" strokeOpacity=".22" />
        <circle cx="210" cy="160" r="5" fill="#70f4ff" filter="url(#glow)" />
        <circle cx="110" cy="104" r="3" fill="#70f4ff" />
        <circle cx="300" cy="207" r="3" fill="#70f4ff" />
        <circle cx="260" cy="48" r="2.5" fill="#70f4ff" />
        <ellipse cx="210" cy="160" rx="190" ry="70" fill="none" stroke="#28d7fa" strokeOpacity=".35" transform="rotate(-16 210 160)" />
      </svg>
      <div className="mdc-globe-caption">INTELLIGENCE Ã¢â‚¬Â¢ CONNECTIVITY Ã¢â‚¬Â¢ CONTROL</div>
      <div className="mdc-globe-version">PERSONAL-AI / LOCAL CORE</div>
    </div>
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

export default function MultiDeviceController() {
  const [speaking, setSpeaking] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [approvalBusy, setApprovalBusy] = useState(false)
  const [messages, setMessages] = useState([])
  const [result, setResult] = useState(null)
  const [command, setCommand] = useState('')
  const [clock, setClock] = useState(() => new Date())
  const [activeSection, setActiveSection] = useState('Command Center')
  const [dashboardStatus, setDashboardStatus] = useState(null)
  const [dashboardError, setDashboardError] = useState('')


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
        message: error.message || 'Could not connect to Personal-AI.',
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

      if (!executeResponse.ok) {
        throw new Error(
          typeof executePayload.detail === 'string'
            ? executePayload.detail
            : 'The approved task could not be executed.'
        )
      }

      const normalized = executePayload.result || {}
      const verifiedSuccess =
        executePayload.status === 'completed' &&
        normalized.status === 'success' &&
        normalized.verified === true

      const nextResult = {
        status: verifiedSuccess ? 'success' : 'error',
        route: 'action',
        message: normalized.message || (
          verifiedSuccess
            ? 'The approved task completed successfully.'
            : 'The approved task did not complete with verified success.'
        ),
        data: executePayload,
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

  const statusText = submitting
    ? 'PROCESSING'
    : voiceState === 'listening'
      ? 'LISTENING'
      : voiceState === 'speaking' || speaking
        ? 'SPEAKING'
        : 'STANDBY'

  return (
    <div className={`mdc-page ${speaking ? 'is-speaking' : ''}`}>
      <main className="mdc-main">
        <header className="mdc-topbar">
          <div className="mdc-system-status"><i /> SYSTEM STATUS <strong>OPTIMAL</strong></div>
          <div className="mdc-date">{clock.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: '2-digit', year: 'numeric' })} <strong>{clock.toLocaleTimeString()}</strong></div>
          <div className="mdc-top-actions">
            <span className="mdc-search-hint">Ã¢Å’â€¢ Search commands...</span>
            <button aria-label="Applications">Ã¢â€“Â¦</button>
            <button aria-label="Notifications">Ã¢â„¢Â§</button>
            <button aria-label="Settings">Ã¢Å¡â„¢</button>
            <div className="mdc-profile"><span>O</span><div><strong>Operator</strong><small>COMMANDER</small></div></div>
          </div>
        </header>

        <div className="mdc-dashboard">
          {agents.some(agent => agent.name === activeSection) ? (
            <AgentWorkspace
              agent={agents.find(agent => agent.name === activeSection)}
              dashboardStatus={dashboardStatus}
              onBack={() => setActiveSection('Command Center')}
              onRun={executeTask}
              submitting={submitting}
              result={result}
              onApprove={approveAndExecute}
              onReject={rejectApproval}
              approvalBusy={approvalBusy}
            />
          ) : (
            <>
          <section className="mdc-hero-grid">
            <article className="mdc-panel mdc-core-panel">
              <div className="mdc-panel-heading"><span>AI CORE OVERVIEW</span><i className="mdc-live-dot" /></div>
              {[
                ['Ã¢â€”Ë†', 'AI Core', 'Active', 'online'],
                ['Ã¢â€“Â¤', 'Memory', 'Local system', 'normal'],
                ['Ã¢â€”â€°', 'Voice', isSupported ? 'Available' : 'Unsupported', isSupported ? 'online' : 'muted'],
                ['Ã¢â€”â€¡', 'Agents', 'Ready', 'normal'],
                ['Ã¢â€“Â¦', 'LLM', 'Local model', 'normal'],
                ['Ã¢Å’Â', 'System', 'Operational', 'online'],
              ].map(([icon, label, value, state]) => (
                <div className="mdc-core-row" key={label}>
                  <span className="mdc-core-icon">{icon}</span><span>{label}</span><strong className={state}>{value}</strong>
                </div>
              ))}
            </article>

            <article className="mdc-panel mdc-globe-panel"><Globe /></article>

            <article className="mdc-panel mdc-feed-panel">
              <div className="mdc-panel-heading"><span>LIVE INTELLIGENCE FEED</span><i className="mdc-live-dot" /></div>
              <div className="mdc-feed-item"><i className="online" /><div><strong>Personal-AI interface loaded</strong><small>Current session</small></div><b>READY</b></div>
              <div className="mdc-feed-item"><i className="online" /><div><strong>Voice engine status checked</strong><small>Browser capability</small></div><b>INFO</b></div>
              <div className="mdc-feed-item"><i className="normal" /><div><strong>Local execution endpoint</strong><small>Available when backend is running</small></div><b>LOCAL</b></div>
              <div className="mdc-feed-item"><i className="normal" /><div><strong>Security approval layer</strong><small>Handled by existing backend</small></div><b>GUARDED</b></div>
              {result && <div className="mdc-feed-item"><i className={result.status === 'success' ? 'online' : 'normal'} /><div><strong>{STATUS_LABELS[result.status] || 'Response'}</strong><small>{result.message}</small></div><b>{result.status.toUpperCase()}</b></div>}
              <button className="mdc-text-link" onClick={() => setActiveSection('Conversations')}>VIEW SESSION ACTIVITY Ã¢â€ â€”</button>
            </article>
          </section>

          <section className="mdc-middle-grid">
            <article className="mdc-panel mdc-agents-panel">
              <div className="mdc-panel-heading"><span>ACTIVE AGENTS</span><small>LOCAL AGENT MODULES</small></div>
              <div className="mdc-agent-grid">
                {agents.map(agent => (
                  <button
                    type="button"
                    className={`mdc-agent ${activeSection === agent.name ? 'selected' : ''}`}
                    key={agent.name}
                    onClick={() => setActiveSection(agent.name)}
                    aria-pressed={activeSection === agent.name}
                  >
                    <span className="mdc-agent-icon">{agent.icon}</span>
                    <span className="mdc-agent-copy"><strong>{agent.name}</strong><small>{agent.detail}</small></span>
                    <span className={`mdc-agent-status ${agent.status.toLowerCase()}`}>{agent.status}</span>
                  </button>
                ))}
              </div>
            </article>

            <article className="mdc-panel mdc-timeline-panel">
              <div className="mdc-panel-heading"><span>MISSION TIMELINE</span><small>SESSION</small></div>
              <div className="mdc-timeline">
                {timeline.map(item => (
                  <div className={`mdc-timeline-item ${item.state}`} key={item.time}>
                    <time>{item.time}</time><i /><div><strong>{item.title}</strong><small>{item.detail}</small></div>
                  </div>
                ))}
              </div>
            </article>

            <article className="mdc-panel mdc-quick-panel">
              <div className="mdc-panel-heading"><span>QUICK COMMANDS</span></div>
              {[
                ['Ã¯Â¼â€¹', 'Start New Task', 'Help me plan a new task'],
                ['Ã¢â€“Â¦', 'Open Calendar', 'Show my calendar'],
                ['Ã¢â€”â€°', 'Start Voice Chat', null],
                ['Ã¢Å¸Â³', 'Run Workflow', 'Show available workflows'],
              ].map(([icon, label, value]) => (
                <button className="mdc-quick-command" key={label} onClick={() => value ? quickCommand(value) : toggleVoice()}>
                  <span>{icon}</span>{label}<b>Ã¢â€ â€”</b>
                </button>
              ))}
            </article>
          </section>

          <section className="mdc-bottom-grid">
            <article className="mdc-panel mdc-monitor-panel">
              <div className="mdc-panel-heading">
                <span>SYSTEM MONITOR</span>
                <small>{dashboardStatus ? 'LIVE SYSTEM TELEMETRY' : 'CONNECTING...'}</small>
              </div>
              <div className="mdc-meters">
                <Meter
                  label="CPU"
                  value={Math.round(dashboardStatus?.system?.cpu_percent ?? 0)}
                  detail={dashboardStatus ? 'Processor usage' : 'Waiting for data'}
                />
                <Meter
                  label="RAM"
                  value={Math.round(dashboardStatus?.system?.ram_percent ?? 0)}
                  detail={dashboardStatus
                    ? `${dashboardStatus.system.ram_used_gb} / ${dashboardStatus.system.ram_total_gb} GB`
                    : 'Waiting for data'}
                />
                <Meter
                  label="DISK"
                  value={Math.round(dashboardStatus?.system?.disk_percent ?? 0)}
                  detail={dashboardStatus
                    ? `${dashboardStatus.system.disk_used_gb} / ${dashboardStatus.system.disk_total_gb} GB`
                    : 'Waiting for data'}
                />
              </div>
              <div className="mdc-panel-note">
                {dashboardError || (dashboardStatus
                  ? `Backend online ? Process RAM ${dashboardStatus.system.process_ram_mb} MB ? Updated ${new Date(dashboardStatus.timestamp).toLocaleTimeString()}`
                  : 'Waiting for authenticated backend connection.')}
              </div>
            </article>

            <article className="mdc-panel mdc-memory-panel">
              <div className="mdc-panel-heading"><span>MEMORY INSIGHTS</span><small>LOCAL MEMORY</small></div>
              <div className="mdc-memory-visual">
                <div className="mdc-memory-node center">AI</div>
                {Array.from({ length: 8 }, (_, index) => <i key={index} className={`node node-${index + 1}`} />)}
                <svg viewBox="0 0 220 120"><path d="M110 60 L35 20 M110 60 L185 20 M110 60 L20 65 M110 60 L200 65 M110 60 L35 105 M110 60 L185 105 M110 60 L110 5 M110 60 L110 115" /></svg>
              </div>
              <div className="mdc-memory-stats">
                <div><strong>{messages.length}</strong><small>SESSION MESSAGES</small></div>
                <div><strong>{messages.filter(item => item.role === 'user').length}</strong><small>USER REQUESTS</small></div>
                <div>
                  <strong>{dashboardStatus?.memory?.entries ?? '?'}</strong>
                  <small>PERSISTENT MEMORY ENTRIES</small>
                </div>
              </div>
            </article>

            <article className="mdc-panel mdc-llm-panel">
              <div className="mdc-panel-heading"><span>LLM STATUS</span><small>PROVIDER CONNECTIONS NOT VERIFIED</small></div>
              <div className="mdc-provider-grid">
                {['Local Model', 'PyTorch', 'Claude', 'OpenAI', 'Gemini', 'Groq', 'OpenRouter', 'Ollama', 'Copilot'].map((name, index) => (
                  <div className="mdc-provider" key={name}>
                    <span>{['Ã¢â€”Ë†', 'ÃÅ¸', 'C', 'Ã¢â€”Å½', 'Ã¢Å“Â¦', 'G', 'Ã¢â€”â€°', 'O', 'Ã¢Å’Ëœ'][index]}</span>
                    <strong>{name}</strong>
                    <small>{index < 2 ? 'LOCAL STACK' : 'NOT CONNECTED'}</small>
                  </div>
                ))}
              </div>
              <div className="mdc-panel-note">No external AI provider is being used by this dashboard.</div>
            </article>
          </section>

          {result && <ExecutionResult result={result} onApprove={approveAndExecute} onReject={rejectApproval} approvalBusy={approvalBusy} />}

          {!isSupported && <div className="mdc-browser-warning">Speech recognition is not supported in this browser. Try a supported browser and allow microphone access.</div>}
          {voiceError && <div className="mdc-browser-warning">{voiceError}</div>}
            </>
          )}
        </div>

        <footer className="mdc-footer">
          <div className="mdc-footer-orb" aria-label="JARVIS voice assistant"><VoiceOrb compact showStatus /></div>
          <div className="mdc-environment"><span>Ã¢Å’â€“ LOCAL</span><span>Ã¢â€”â€° VOICE {isSupported ? 'AVAILABLE' : 'UNAVAILABLE'}</span><span>Ã¢Å’Â BACKEND SESSION</span></div>
          <form className="mdc-talk-form" onSubmit={handleSubmit}>
            <button type="button" className="mdc-talk-mic" onClick={toggleVoice} aria-label="Toggle voice">Ã¢â€”â€°</button>
            <div className="mdc-talk-copy"><strong>TALK TO JARVIS</strong><small>{submitting ? 'PROCESSING YOUR REQUEST...' : voiceState === 'listening' ? 'LISTENING FOR YOUR COMMAND...' : 'ENTER A COMMAND OR USE YOUR VOICE'}</small></div>
            <input value={command} onChange={event => setCommand(event.target.value)} placeholder="Type your command here..." aria-label="Command" />
            <button type="submit" disabled={submitting || !command.trim()}>{submitting ? '...' : 'SEND Ã¢â€ â€”'}</button>
          </form>
          <button className="mdc-briefing" onClick={() => setCommand('Give me a summary of the current session')}>Ã¢â€“Â¤ SESSION SUMMARY</button>
        </footer>
      </main>
    </div>
  )
}


