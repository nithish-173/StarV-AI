import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ShieldCheck,
  RefreshCw,
  Check,
  X,
  RotateCcw,
  Play,
  FileSearch,
  ArrowLeft,
  Mic,
} from 'lucide-react'
import { useVoice } from './useVoice'
import './SelfDevelopmentPanel.css'

function _isSelfDevelopmentVoiceCommand(text) {
  const normalized = String(text || '').trim().toLowerCase()
  if (!normalized) return false
  if (
    normalized.includes('self development') ||
    normalized.includes('self-development') ||
    normalized.includes('self update') ||
    normalized.includes('self-update')
  ) {
    return true
  }
  return /^(?:start|run|begin|prepare|open)\s+(?:the\s+)?(?:project\s+)?(?:update|self[- ]development|ast\s+inspection)\b/.test(
    normalized,
  ) || /^(?:update|upgrade)\s+(?:instruction|instructions|process|project|starv|code|ui|component|module)\b/.test(
    normalized,
  )
}

async function apiJson(url, options = {}) {
  const response = await fetch(url, {
    credentials: 'include',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.detail || data.message || `Request failed (${response.status})`)
  }
  return data
}

export default function SelfDevelopmentPanel({
  isAuthenticated,
  embedded = false,
  jarvisSelfDevEvent = null,
  onBack = null,
  initialVoiceInstruction = null,
  onVoiceInstructionHandled = null,
}) {
  const [activeTab, setActiveTab] = useState('code')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const [inspection, setInspection] = useState(null)
  const [planRequest, setPlanRequest] = useState('')
  const [targetFilesInput, setTargetFilesInput] = useState('')
  const [proposedPath, setProposedPath] = useState('')
  const [proposedContent, setProposedContent] = useState('')
  const [activeChangeSet, setActiveChangeSet] = useState(null)
  const [planResult, setPlanResult] = useState(null)
  const [autoStartStatus, setAutoStartStatus] = useState(null)

  const [approvals, setApprovals] = useState([])
  const [backups, setBackups] = useState([])
  const [selectedDetail, setSelectedDetail] = useState(null)

  const [unknownQuestions, setUnknownQuestions] = useState([])
  const [answerDrafts, setAnswerDrafts] = useState({})
  const [learningSummary, setLearningSummary] = useState(null)

  const voiceArmedRef = useRef(false)
  const handledVoiceIdRef = useRef(null)

  const {
    voiceState,
    transcript,
    interimTranscript,
    isSupported,
    startListening,
    stopListening,
    speak,
    clearTranscript,
  } = useVoice()

  const loadApprovals = useCallback(async () => {
    if (!isAuthenticated) return
    const data = await apiJson('/api/self-development/approvals')
    setApprovals(data.approvals || [])
    setBackups(data.backups || [])
  }, [isAuthenticated])

  const loadLearning = useCallback(async () => {
    if (!isAuthenticated) return
    const [uqData, sumData] = await Promise.all([
      apiJson('/api/learning/unknown-questions'),
      apiJson('/api/learning/self-improvement/summary'),
    ])
    setUnknownQuestions(uqData.questions || [])
    setLearningSummary(sumData)
  }, [isAuthenticated])

  const startVoiceDrivenUpdate = useCallback(
    async (spokenText, { announceSpeech = true } = {}) => {
      const cleaned = String(spokenText || '').trim()
      if (!cleaned) return
      setActiveTab('code')
      setPlanRequest(cleaned)
      setError('')
      setNotice('')
      setLoading(true)
      setAutoStartStatus({
        state: 'running',
        instruction: cleaned,
        steps: [
          { label: 'Voice Instruction Captured', done: true },
          { label: 'Running AST Inspection', done: false, running: true },
          { label: 'Preparing Impact Plan', done: false, running: false },
        ],
      })

      try {
        const res = await apiJson('/api/self-development/voice-start', {
          method: 'POST',
          body: JSON.stringify({ instruction: cleaned, max_files: 1000 }),
        })
        if (res.inspection) setInspection(res.inspection)
        if (res.plan) setPlanResult(res.plan)
        if (Array.isArray(res.matched_targets) && res.matched_targets.length > 0) {
          setTargetFilesInput(res.matched_targets.join(', '))
        }
        setAutoStartStatus({
          state: 'started',
          instruction: cleaned,
          summary: res.spoken_summary,
          matchedTargets: res.matched_targets || [],
          steps: [
            { label: 'Voice Instruction Captured', done: true },
            { label: 'AST Inspection Complete', done: true },
            { label: 'Update Plan & Impact Ready', done: true },
            { label: 'Awaiting Change-Set & Approval', done: false, running: true },
          ],
        })
        setNotice(
          res.spoken_summary ||
            `Update started automatically from voice instruction: "${cleaned}".`,
        )
        await loadApprovals()
        if (announceSpeech && res.spoken_summary) {
          speak(res.spoken_summary)
        }
      } catch (err) {
        setError(err.message)
        setAutoStartStatus({
          state: 'error',
          instruction: cleaned,
          summary: err.message,
          steps: [
            { label: 'Voice Instruction Captured', done: true },
            { label: 'Auto-Start Halted', done: false, running: false },
          ],
        })
      } finally {
        setLoading(false)
      }
    },
    [loadApprovals, speak],
  )

  useEffect(() => {
    if (!isAuthenticated) return undefined
    const timer = window.setTimeout(() => {
      setError('')
      Promise.all([loadApprovals(), loadLearning()]).catch((err) =>
        setError(err.message),
      )
    }, 0)
    return () => window.clearTimeout(timer)
  }, [isAuthenticated, loadApprovals, loadLearning])

  // Sync automatically whenever normal JARVIS conversation handles a self-development turn.
  useEffect(() => {
    if (!jarvisSelfDevEvent?.id || handledVoiceIdRef.current === jarvisSelfDevEvent.id) return undefined
    handledVoiceIdRef.current = jarvisSelfDevEvent.id

    const timer = window.setTimeout(() => {
      const payload = jarvisSelfDevEvent.data || {}
      const instructionText = payload.voice_instruction || payload.request || ''
      setActiveTab('code')
      if (instructionText) setPlanRequest(instructionText)
      if (payload.inspection) setInspection(payload.inspection)
      if (payload.plan) setPlanResult(payload.plan)
      if (Array.isArray(payload.matched_targets) && payload.matched_targets.length > 0) {
        setTargetFilesInput(payload.matched_targets.join(', '))
      }

      const blocked = jarvisSelfDevEvent.status === 'blocked'
      setAutoStartStatus({
        state: blocked ? 'error' : 'started',
        instruction: instructionText || jarvisSelfDevEvent.message,
        summary: payload.spoken_summary || jarvisSelfDevEvent.message,
        matchedTargets: payload.matched_targets || [],
        steps: blocked
          ? [
              { label: 'JARVIS Instruction Received', done: true },
              { label: 'Blocked: Protected Target Guard', done: false, running: false },
            ]
          : [
              { label: 'JARVIS Instruction Received', done: true },
              { label: 'AST Inspection Complete', done: true },
              { label: 'Update Plan & Impact Ready', done: true },
              { label: 'Awaiting Change-Set & Approval', done: false, running: true },
            ],
      })
      if (blocked) {
        setError(jarvisSelfDevEvent.message || 'Protected file blocked.')
        setNotice('')
      } else {
        setError('')
        setNotice(jarvisSelfDevEvent.message || 'Update started automatically by JARVIS.')
        loadApprovals().catch(() => {})
      }
    }, 0)
    return () => window.clearTimeout(timer)
  }, [jarvisSelfDevEvent, loadApprovals])

  // Auto-start update workflow when arriving with an explicit voice trigger.
  useEffect(() => {
    if (!isAuthenticated || !initialVoiceInstruction?.instruction) return
    const incomingId =
      initialVoiceInstruction.id || initialVoiceInstruction.instruction
    if (handledVoiceIdRef.current === incomingId) return
    handledVoiceIdRef.current = incomingId

    startVoiceDrivenUpdate(initialVoiceInstruction.instruction, {
      announceSpeech: true,
    }).finally(() => {
      onVoiceInstructionHandled?.()
    })
  }, [
    isAuthenticated,
    initialVoiceInstruction,
    startVoiceDrivenUpdate,
    onVoiceInstructionHandled,
  ])

  // Listen directly to microphone transcript when voice mode inside Self-Development Process is armed.
  useEffect(() => {
    if (!isAuthenticated || !voiceArmedRef.current || !transcript.trim()) return
    const spoken = transcript.trim()
    voiceArmedRef.current = false
    clearTranscript()
    startVoiceDrivenUpdate(spoken, { announceSpeech: true })
  }, [isAuthenticated, transcript, clearTranscript, startVoiceDrivenUpdate])

  function toggleVoiceInstruction() {
    if (!isSupported || loading) return
    if (voiceState === 'listening') {
      voiceArmedRef.current = false
      stopListening()
      return
    }
    clearTranscript()
    voiceArmedRef.current = true
    setNotice('Listening for your Self-Development update instruction...')
    startListening()
  }

  async function runInspect() {
    setLoading(true)
    setError('')
    setNotice('')
    try {
      const res = await apiJson('/api/self-development/inspect', {
        method: 'POST',
        body: JSON.stringify({ max_files: 1000 }),
      })
      setInspection(res.data || res)
      setNotice('Read-only AST inspection completed.')
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function runPlan(event) {
    event.preventDefault()
    if (!planRequest.trim()) return
    setLoading(true)
    setError('')
    setNotice('')
    try {
      const targetFiles = targetFilesInput
        .split(',')
        .map((item) => item.trim())
        .filter(Boolean)
      const proposedChanges =
        proposedPath.trim() && proposedContent
          ? [{ path: proposedPath.trim(), content: proposedContent }]
          : []
      const res = await apiJson('/api/self-development/plan', {
        method: 'POST',
        body: JSON.stringify({
          request: planRequest.trim(),
          target_files: targetFiles,
          proposed_changes: proposedChanges,
        }),
      })
      setPlanResult(res.plan)
      setActiveChangeSet(res.change_set || null)
      if (res.approval_id) {
        setNotice(`Pending approval created: ${res.approval_id}`)
      } else {
        setNotice('Draft plan & impact analysis prepared (no files changed).')
      }
      await loadApprovals()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleApprovalAction(approval, action) {
    setLoading(true)
    setError('')
    setNotice('')
    try {
      if (action === 'approve' || action === 'reject') {
        await apiJson(`/api/self-development/approvals/${approval.approval_id}/${action}`, {
          method: 'POST',
          body: JSON.stringify({ expected_fingerprint: approval.change_set_fingerprint }),
        })
        setNotice(`Approval ${action} completed.`)
      } else if (action === 'backup' || action === 'execute') {
        if (
          !activeChangeSet ||
          activeChangeSet.change_set_sha256 !== approval.change_set_fingerprint
        ) {
          throw new Error('Stage or match the corresponding change-set preview before backup/apply.')
        }
        const res = await apiJson(`/api/self-development/approvals/${approval.approval_id}/${action}`, {
          method: 'POST',
          body: JSON.stringify({ change_set: activeChangeSet }),
        })
        setNotice(`Action ${action} succeeded (${res.status}).`)
      } else if (action === 'rollback') {
        const res = await apiJson(`/api/self-development/approvals/${approval.approval_id}/rollback`, {
          method: 'POST',
          body: JSON.stringify({ expected_fingerprint: approval.change_set_fingerprint }),
        })
        setNotice(`Rollback status: ${res.status}`)
      }
      await loadApprovals()
      const detail = await apiJson(`/api/self-development/approvals/${approval.approval_id}`)
      setSelectedDetail(detail)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function inspectApprovalDetail(approvalId) {
    setError('')
    try {
      const detail = await apiJson(`/api/self-development/approvals/${approvalId}`)
      setSelectedDetail(detail)
    } catch (err) {
      setError(err.message)
    }
  }

  async function handleUnknownQuestion(item, action) {
    setLoading(true)
    setError('')
    setNotice('')
    try {
      if (action === 'approve') {
        const draft = (answerDrafts[item.id] ?? item.answer ?? '').trim()
        await apiJson(`/api/learning/unknown-questions/${item.id}/approve`, {
          method: 'POST',
          body: JSON.stringify({
            topic_name: item.question,
            description: draft,
          }),
        })
        setNotice(`Promoted "${item.question}" to curated knowledge and Knowledge Memory.`)
      } else {
        await apiJson(`/api/learning/unknown-questions/${item.id}/reject`, {
          method: 'POST',
          body: JSON.stringify({ reason: 'Rejected in owner review.' }),
        })
        setNotice(`Rejected candidate "${item.question}".`)
      }
      await loadLearning()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  if (!isAuthenticated) {
    return (
      <div className={`sd-workbench ${embedded ? 'sd-embedded' : ''}`}>
        {onBack && !embedded ? (
          <div>
            <button type="button" className="sd-btn" onClick={onBack}>
              <ArrowLeft size={15} /> Back to Command Center
            </button>
          </div>
        ) : null}
        <div className="sd-card">
          <div className="sd-row">
            <ShieldCheck size={20} />
            <strong>Authentication Required</strong>
          </div>
          <p className="sd-subtitle">
            Sign in to inspect self-development change-sets, manage single-use approvals, verify backups/rollbacks, or start updates via JARVIS voice conversation.
          </p>
        </div>
      </div>
    )
  }

  const stage1Done = Boolean(inspection)
  const stage2Done = Boolean(planResult || activeChangeSet)
  const stage3Done = backups.length > 0 || approvals.some((a) => a.status === 'approved')
  const stage4Done = approvals.some((a) => a.status === 'executed' || a.status === 'applied')
  const hudStages = [
    { code: 'PHASE 01', label: 'AST SCAN', status: stage1Done ? 'VERIFIED' : (loading ? 'SCANNING' : 'STANDBY'), done: stage1Done, active: !stage1Done && loading },
    { code: 'PHASE 02', label: 'IMPACT PLAN', status: stage2Done ? 'STAGED' : (stage1Done ? 'READY' : 'QUEUED'), done: stage2Done, active: stage1Done && !stage2Done },
    { code: 'PHASE 03', label: 'SHA256 BACKUP', status: stage3Done ? 'GUARDED' : (stage2Done ? 'READY' : 'LOCKED'), done: stage3Done, active: stage2Done && !stage3Done },
    { code: 'PHASE 04', label: 'SAFE APPLY', status: stage4Done ? 'DEPLOYED' : (stage3Done ? 'ARMED' : 'AWAITING'), done: stage4Done, active: stage3Done && !stage4Done },
  ]

  return (
    <div className={`sd-workbench ${embedded ? 'sd-embedded' : ''}`}>
      {!embedded ? (
        <header className="sd-header">
          <div className="sd-title-group">
            <span className="sd-kicker">J.A.R.V.I.S. // SELF-EVOLUTION PROTOCOL MK-VII</span>
            <div className="sd-row" style={{ marginBottom: 4, marginTop: 4 }}>
              {onBack ? (
                <button type="button" className="sd-btn" onClick={onBack}>
                  <ArrowLeft size={15} /> Command Center
                </button>
              ) : null}
              <h2>Self-Development Process</h2>
            </div>
            <p className="sd-subtitle">
              JARVIS Working System — speak updated instructions in conversation to start AST inspection & impact planning automatically.
            </p>
          </div>
          <div className="sd-tabs">
            <button
              className={`sd-tab ${activeTab === 'code' ? 'active' : ''}`}
              onClick={() => setActiveTab('code')}
            >
              Code Pipeline (Phases 1–2E)
            </button>
            <button
              className={`sd-tab ${activeTab === 'learning' ? 'active' : ''}`}
              onClick={() => setActiveTab('learning')}
            >
              Knowledge & Self-Improvement
            </button>
          </div>
        </header>
      ) : (
        <div className="sd-row" style={{ justifyContent: 'space-between' }}>
          <span className="sd-kicker">
            J.A.R.V.I.S. // CONNECTED TO CONVERSATION — SPEAK OR TYPE IN TALK TO JARVIS
          </span>
          <div className="sd-tabs">
            <button
              className={`sd-tab ${activeTab === 'code' ? 'active' : ''}`}
              onClick={() => setActiveTab('code')}
            >
              Code Pipeline
            </button>
            <button
              className={`sd-tab ${activeTab === 'learning' ? 'active' : ''}`}
              onClick={() => setActiveTab('learning')}
            >
              Knowledge & Learning
            </button>
          </div>
        </div>
      )}

      <div className="sd-hud-rail" aria-label="Self-development pipeline stages">
        {hudStages.map((stage) => (
          <div
            key={stage.code}
            className={`sd-hud-stage ${stage.done ? 'done' : stage.active ? 'active' : ''}`}
          >
            <small>{stage.code}</small>
            <strong>{stage.label}</strong>
            <span>{stage.status}</span>
          </div>
        ))}
      </div>

      <div className={`sd-voice-bar ${voiceState === 'listening' ? 'listening' : ''}`}>
        <div>
          <strong>Voice Update Automation</strong>
          <div className="sd-subtitle">
            {voiceState === 'listening'
              ? interimTranscript
                ? `Listening: "${interimTranscript}"`
                : 'Listening — speak your updated instruction to auto-start update preparation...'
              : 'Speak updated instructions in Voice AI or here to automatically start inspection and planning.'}
          </div>
        </div>
        <button
          type="button"
          className={`sd-btn ${voiceState === 'listening' ? 'danger' : 'primary'}`}
          onClick={toggleVoiceInstruction}
          disabled={!isSupported || loading}
        >
          <Mic size={15} />
          {voiceState === 'listening' ? 'Stop Listening' : 'Speak Update Instruction'}
        </button>
      </div>

      {autoStartStatus ? (
        <div className="sd-auto-banner" role="status" aria-live="polite">
          <div className="sd-row" style={{ justifyContent: 'space-between' }}>
            <strong>
              {autoStartStatus.state === 'running'
                ? 'Update Started Automatically (Voice Instruction)'
                : autoStartStatus.state === 'started'
                  ? 'Voice Update Started Automatically'
                  : 'Voice Update Halted'}
            </strong>
            <span className="sd-badge verified">
              {autoStartStatus.state === 'started' ? 'AUTO-STARTED' : autoStartStatus.state}
            </span>
          </div>
          <div className="sd-mono">Instruction: {autoStartStatus.instruction}</div>
          {autoStartStatus.summary ? (
            <div className="sd-subtitle">{autoStartStatus.summary}</div>
          ) : null}
          <div className="sd-step-pills">
            {autoStartStatus.steps?.map((st) => (
              <span
                key={st.label}
                className={`sd-step-pill ${st.running ? 'running' : ''}`}
              >
                {st.done ? '✓ ' : st.running ? '● ' : ''}{st.label}
              </span>
            ))}
          </div>
        </div>
      ) : null}

      {error ? <div className="sd-error">{error}</div> : null}
      {notice ? <div className="sd-notice">{notice}</div> : null}

      {activeTab === 'code' ? (
        <>
          <section className="sd-card">
            <div className="sd-row" style={{ justifyContent: 'space-between' }}>
              <strong>1. Read-Only AST Inspection & Dependency Impact</strong>
              <button className="sd-btn primary" onClick={runInspect} disabled={loading}>
                <FileSearch size={15} /> Run Project Inspection
              </button>
            </div>
            {inspection ? (
              <div className="sd-grid">
                <div className="sd-stat">
                  <span className="sd-stat-label">Python Files Inspected</span>
                  <span className="sd-stat-value">{inspection.python_files_inspected}</span>
                </div>
                <div className="sd-stat">
                  <span className="sd-stat-label">Syntax Errors</span>
                  <span className="sd-stat-value">{inspection.syntax_errors?.length ?? 0}</span>
                </div>
                <div className="sd-stat">
                  <span className="sd-stat-label">Protected Files Guarded</span>
                  <span className="sd-stat-value">{inspection.protected_files_found?.length ?? 0}</span>
                </div>
              </div>
            ) : null}
          </section>

          <section className="sd-card">
            <strong>2. Prepare Plan & Change-Set Preview</strong>
            <form onSubmit={runPlan} className="sd-card" style={{ padding: 0, border: 'none', background: 'transparent' }}>
              <input
                className="sd-input"
                placeholder="Development request (or speak above to auto-fill & start)"
                value={planRequest}
                onChange={(e) => setPlanRequest(e.target.value)}
              />
              <input
                className="sd-input"
                placeholder="Target relative file paths (comma-separated, optional)"
                value={targetFilesInput}
                onChange={(e) => setTargetFilesInput(e.target.value)}
              />
              <input
                className="sd-input"
                placeholder="Optional staged change-set path (relative, non-protected)"
                value={proposedPath}
                onChange={(e) => setProposedPath(e.target.value)}
              />
              <textarea
                className="sd-textarea"
                placeholder="Optional proposed file content to stage SHA256 change-set"
                value={proposedContent}
                onChange={(e) => setProposedContent(e.target.value)}
              />
              <div className="sd-row">
                <button type="submit" className="sd-btn primary" disabled={loading}>
                  Prepare Plan / Stage Preview
                </button>
              </div>
            </form>

            {planResult?.impact_analysis ? (
              <div className="sd-item">
                <strong>Impact Analysis</strong>
                <pre className="sd-diff">{JSON.stringify(planResult.impact_analysis, null, 2)}</pre>
              </div>
            ) : null}

            {activeChangeSet ? (
              <div className="sd-item">
                <div>
                  <strong>Active Staged Change-Set</strong>{' '}
                  <span className="sd-mono">{activeChangeSet.change_set_sha256}</span>
                </div>
                {activeChangeSet.changes?.map((ch) => (
                  <pre key={ch.path} className="sd-diff">{ch.diff || `(new file ${ch.path})`}</pre>
                ))}
              </div>
            ) : null}
          </section>

          <section className="sd-card">
            <div className="sd-row" style={{ justifyContent: 'space-between' }}>
              <strong>3. Approvals, Verified Backups & Controlled Apply / Rollback ({approvals.length})</strong>
              <button className="sd-btn" onClick={() => loadApprovals()} disabled={loading}>
                <RefreshCw size={14} /> Refresh
              </button>
            </div>
            {approvals.length === 0 ? (
              <p className="sd-subtitle">No owner-scoped change-set approvals recorded yet.</p>
            ) : (
              approvals.map((app) => {
                const matchedBackup = backups.find((b) => b.approval_id === app.approval_id)
                return (
                  <div key={app.approval_id} className="sd-item">
                    <div className="sd-row" style={{ justifyContent: 'space-between' }}>
                      <span>
                        <strong>{app.summary?.request || app.approval_id}</strong>{' '}
                        <span className={`sd-badge ${app.status}`}>{app.status}</span>
                        {matchedBackup ? (
                          <span className={`sd-badge ${matchedBackup.verification_status}`} style={{ marginLeft: 6 }}>
                            backup: {matchedBackup.verification_status}
                          </span>
                        ) : null}
                      </span>
                      <button className="sd-btn" onClick={() => inspectApprovalDetail(app.approval_id)}>
                        Inspect
                      </button>
                    </div>
                    <div className="sd-mono">SHA256: {app.change_set_fingerprint}</div>
                    <div className="sd-row">
                      {app.status === 'pending' ? (
                        <>
                          <button className="sd-btn primary" onClick={() => handleApprovalAction(app, 'approve')} disabled={loading}>
                            <Check size={14} /> Approve
                          </button>
                          <button className="sd-btn danger" onClick={() => handleApprovalAction(app, 'reject')} disabled={loading}>
                            <X size={14} /> Reject
                          </button>
                        </>
                      ) : null}
                      {app.status === 'approved' ? (
                        <>
                          <button className="sd-btn" onClick={() => handleApprovalAction(app, 'backup')} disabled={loading}>
                            Create Verified Backup
                          </button>
                          <button className="sd-btn primary" onClick={() => handleApprovalAction(app, 'execute')} disabled={loading}>
                            <Play size={14} /> Apply Change-Set
                          </button>
                        </>
                      ) : null}
                      {matchedBackup ? (
                        <button className="sd-btn danger" onClick={() => handleApprovalAction(app, 'rollback')} disabled={loading}>
                          <RotateCcw size={14} /> Execute Rollback
                        </button>
                      ) : null}
                    </div>
                  </div>
                )
              })
            )}

            {selectedDetail ? (
              <div className="sd-item">
                <strong>Approval Audit Detail ({selectedDetail.approval?.approval_id})</strong>
                <pre className="sd-diff">{JSON.stringify(selectedDetail, null, 2)}</pre>
              </div>
            ) : null}
          </section>
        </>
      ) : (
        <>
          <section className="sd-card">
            <div className="sd-row" style={{ justifyContent: 'space-between' }}>
              <strong>Self-Improvement Performance & History</strong>
              <button className="sd-btn" onClick={() => loadLearning()} disabled={loading}>
                <RefreshCw size={14} /> Refresh
              </button>
            </div>
            {learningSummary?.performance ? (
              <div className="sd-grid">
                <div className="sd-stat">
                  <span className="sd-stat-label">Total Evaluations</span>
                  <span className="sd-stat-value">{learningSummary.performance.total}</span>
                </div>
                <div className="sd-stat">
                  <span className="sd-stat-label">Successful</span>
                  <span className="sd-stat-value">{learningSummary.performance.successful}</span>
                </div>
                <div className="sd-stat">
                  <span className="sd-stat-label">Success Rate</span>
                  <span className="sd-stat-value">{learningSummary.performance.success_rate}%</span>
                </div>
              </div>
            ) : null}
          </section>

          <section className="sd-card">
            <strong>Unknown Questions Promotion Review ({unknownQuestions.length})</strong>
            {unknownQuestions.length === 0 ? (
              <p className="sd-subtitle">No pending or researched unknown questions in the runtime queue.</p>
            ) : (
              unknownQuestions.map((item) => (
                <div key={item.id} className="sd-item">
                  <div className="sd-row" style={{ justifyContent: 'space-between' }}>
                    <strong>{item.question}</strong>
                    <span className={`sd-badge ${String(item.status || '').toLowerCase()}`}>
                      {item.status}
                    </span>
                  </div>
                  <textarea
                    className="sd-textarea"
                    placeholder="Verified knowledge description required to promote..."
                    value={answerDrafts[item.id] ?? item.answer ?? ''}
                    onChange={(e) =>
                      setAnswerDrafts((prev) => ({ ...prev, [item.id]: e.target.value }))
                    }
                  />
                  <div className="sd-row">
                    <button
                      className="sd-btn primary"
                      disabled={loading || item.status === 'APPROVED' || item.status === 'REJECTED'}
                      onClick={() => handleUnknownQuestion(item, 'approve')}
                    >
                      <Check size={14} /> Approve & Promote
                    </button>
                    <button
                      className="sd-btn danger"
                      disabled={loading || item.status === 'APPROVED' || item.status === 'REJECTED'}
                      onClick={() => handleUnknownQuestion(item, 'reject')}
                    >
                      <X size={14} /> Reject
                    </button>
                  </div>
                </div>
              ))
            )}
          </section>
        </>
      )}
    </div>
  )
}
