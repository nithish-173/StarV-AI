import { useCallback, useEffect, useState } from 'react'
import { ClipboardList, X, RefreshCw } from 'lucide-react'
import './EcoAIDashboard.css'

function display(value, suffix = '') {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return 'Unavailable'
  }
  return `${value}${suffix}`
}

function timestampLabel(value) {
  if (!value) return 'Timestamp unavailable'
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? 'Timestamp unavailable'
    : date.toLocaleString()
}

function MetricCard({ label, value, detail, tone = 'normal' }) {
  return (
    <article className={`eco-metric-card ${tone}`}>
      <span className="eco-metric-label">{label}</span>
      <strong className="eco-metric-value">{value}</strong>
      {detail ? <span className="eco-metric-detail">{detail}</span> : null}
    </article>
  )
}

function WaterMetric({ title, item, note }) {
  const litres = item?.litres
  const available = litres !== null && litres !== undefined

  return (
    <div className="eco-water-row">
      <div className="eco-water-info">
        <strong>{title}</strong>
        <span>{note}</span>
      </div>
      <div className="eco-water-value">
        <strong>{available ? `${Number(litres).toFixed(4)} L` : 'Unavailable'}</strong>
        <span>{item?.status || 'No measurement'}</span>
      </div>
    </div>
  )
}

function NotesPanel({
  open,
  onClose,
  completeness,
  recommendations,
  recommendationReport,
}) {
  if (!open) return null

  return (
    <div className="eco-notes-overlay" onMouseDown={onClose}>
      <aside
        className="eco-notes-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="eco-notes-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="eco-notes-header">
          <div className="eco-notes-title-wrap">
            <span className="eco-notes-icon">
              <ClipboardList size={21} />
            </span>
            <div>
              <h2 id="eco-notes-title">Eco-AI Notes</h2>
              <p>Measurement details and recommendations</p>
            </div>
          </div>
          <button
            type="button"
            className="eco-icon-button"
            onClick={onClose}
            aria-label="Close notes"
            title="Close notes"
          >
            <X size={19} />
          </button>
        </header>

        <div className="eco-notes-content">
          <section className="eco-notes-section">
            <div className="eco-notes-section-heading">
              <h3>Measurement Details</h3>
              <span className={`eco-completeness ${completeness.status || 'unknown'}`}>
                {completeness.status || 'unknown'}
              </span>
            </div>

            <div className="eco-completeness-grid">
              <div>
                <h4>Available</h4>
                {(completeness.available || []).length ? (
                  <ul>
                    {completeness.available.map((item) => (
                      <li key={item}>{item.replaceAll('_', ' ')}</li>
                    ))}
                  </ul>
                ) : <p>None reported</p>}
              </div>

              <div>
                <h4>Unavailable</h4>
                {(completeness.unavailable || []).length ? (
                  <ul>
                    {completeness.unavailable.map((item) => (
                      <li key={item}>{item.replaceAll('_', ' ')}</li>
                    ))}
                  </ul>
                ) : <p>None reported</p>}
              </div>
            </div>

            {(completeness.limitations || []).length > 0 && (
              <div className="eco-limitations">
                <h4>Measurement Limitations</h4>
                <ul>
                  {completeness.limitations.map((item, index) => (
                    <li key={`${index}-${item}`}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          <section className="eco-notes-section">
            <div className="eco-notes-section-heading">
              <h3>Recommendations</h3>
              <span className="eco-advisory-count">
                {recommendationReport.recommendation_count ?? recommendations.length} advisory items
              </span>
            </div>

            {recommendations.length ? (
              <div className="eco-recommendation-list">
                {recommendations.map((item, index) => (
                  <article
                    className="eco-recommendation"
                    key={`${item.category || 'item'}-${index}`}
                  >
                    <div className="eco-recommendation-heading">
                      <span className={`eco-severity ${item.severity || 'info'}`}>
                        {item.severity || 'info'}
                      </span>
                      <strong>{item.category || 'General'}</strong>
                    </div>
                    <p>{item.message}</p>
                    {item.suggestion && <span>{item.suggestion}</span>}
                  </article>
                ))}
              </div>
            ) : (
              <p className="eco-muted-note">No recommendations in this snapshot.</p>
            )}

            <p className="eco-safety-note">
              Monitor and recommend mode · System actions executed: {
                recommendationReport.system_actions_executed === false
                  ? 'No'
                  : 'Not confirmed'
              }.
            </p>
          </section>
        </div>
      </aside>
    </div>
  )
}

export default function EcoAIDashboard({ isAuthenticated }) {
  const [report, setReport] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notesOpen, setNotesOpen] = useState(false)
  const [historyRecords, setHistoryRecords] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')

  const loadHistory = useCallback(async () => {
    if (!isAuthenticated) return

    setHistoryLoading(true)
    setHistoryError('')

    try {
      const response = await fetch('/api/eco-ai/history?limit=20', {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        headers: { Accept: 'application/json' },
      })

      if (response.status === 401) {
        throw new Error('Your session is not authenticated. Please sign in again.')
      }

      if (!response.ok) {
        throw new Error(`Eco-AI history request failed (${response.status}).`)
      }

      const data = await response.json()
      setHistoryRecords(Array.isArray(data.records) ? data.records : [])
    } catch (requestError) {
      setHistoryError(requestError.message || 'Could not load Eco-AI history.')
    } finally {
      setHistoryLoading(false)
    }
  }, [isAuthenticated])

  const loadSnapshot = useCallback(async (captureHistory = false) => {
    if (!isAuthenticated) return

    setLoading(true)
    setError('')

    const endpoint = captureHistory
      ? '/api/eco-ai/history/capture'
      : '/api/eco-ai/snapshot'

    try {
      const response = await fetch(endpoint, {
        method: captureHistory ? 'POST' : 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        headers: { Accept: 'application/json' },
      })

      if (response.status === 401) {
        throw new Error('Your session is not authenticated. Please sign in again.')
      }

      if (!response.ok) {
        throw new Error(
          `Eco-AI ${captureHistory ? 'history capture' : 'snapshot'} request failed (${response.status}).`
        )
      }

      setReport(await response.json())

      if (captureHistory) {
        await loadHistory()
      }
    } catch (requestError) {
      setError(requestError.message || 'Could not load Eco-AI snapshot.')
    } finally {
      setLoading(false)
    }
  }, [isAuthenticated, loadHistory])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      loadSnapshot()
      loadHistory()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [loadSnapshot, loadHistory])

  if (!isAuthenticated) {
    return (
      <main className="eco-dashboard-shell">
        <div className="eco-empty-state">
          <h1>Eco-AI</h1>
          <p>Sign in to view your local system measurements.</p>
        </div>
      </main>
    )
  }

  const system = report?.system || {}
  const cpu = system.cpu || {}
  const memory = system.memory || {}
  const gpu = report?.gpu || {}
  const energy = report?.energy || {}
  const battery = report?.battery || {}
  const water = report?.water || {}
  const completeness = report?.measurement_completeness || {}
  const recommendationReport = report?.recommendation_report || {}
  const recommendations = Array.isArray(recommendationReport.recommendations)
    ? recommendationReport.recommendations
    : []
  const systemBattery = system.battery || {}
  const batteryPercent = battery.battery_percent ?? systemBattery.percent
  const directWater = water.direct_cooling_water || {}
  const indirectWater = water.indirect_electricity_water || {}
  const manufacturingWater = water.manufacturing_water || {}

  return (
    <main className="eco-dashboard-shell">
      <header className="eco-dashboard-header">
        <div className="eco-heading">
          <div className="eco-heading-title">
            <h1>Eco-AI</h1>
            <span className="eco-status-dot" />
            <span className="eco-status-text">
              {report?.eco_ai_status === 'success' ? 'Monitoring active' : 'System monitor'}
            </span>
          </div>
          <p>Monitor your system, energy usage and environmental footprint.</p>
        </div>

        <div className="eco-header-actions">
          <button
            type="button"
            className={`eco-icon-button eco-notes-trigger ${notesOpen ? 'active' : ''}`}
            onClick={() => setNotesOpen((value) => !value)}
            aria-label={notesOpen ? 'Close measurement notes' : 'Open measurement notes'}
            aria-expanded={notesOpen}
            title="Measurement details and recommendations"
          >
            <ClipboardList size={21} />
          </button>

          <button
            type="button"
            className="eco-refresh-button"
            onClick={() => loadSnapshot(true)}
            disabled={loading}
          >
            <RefreshCw size={15} className={loading ? 'eco-spinning' : ''} />
            <span>{loading ? 'Refreshing' : 'Refresh'}</span>
          </button>
        </div>
      </header>

      {error && <div className="eco-error" role="alert">{error}</div>}
      {loading && !report && (
        <div className="eco-loading">Collecting local measurements...</div>
      )}

      {report && (
        <>
          <div className="eco-updated-line">
            <span>Last updated</span>
            <strong>{timestampLabel(report.timestamp_utc)}</strong>
            <span className="eco-updated-platform">{system.platform || 'Platform unavailable'}</span>
          </div>

          <section className="eco-section">
            <div className="eco-section-heading">
              <div>
                <h2>System Overview</h2>
                <p>Current hardware resource usage</p>
              </div>
            </div>

            <div className="eco-metric-grid">
              <MetricCard
                label="CPU Usage"
                value={display(cpu.usage_percent, '%')}
                detail={`${display(cpu.logical_cores)} logical cores`}
              />
              <MetricCard
                label="Memory Usage"
                value={display(memory.usage_percent, '%')}
                detail={memory.total_bytes
                  ? `${(memory.used_bytes / 1073741824).toFixed(2)} / ${(memory.total_bytes / 1073741824).toFixed(2)} GB`
                  : 'Memory capacity unavailable'}
                tone={Number(memory.usage_percent) >= 85 ? 'warning' : 'normal'}
              />
              <MetricCard
                label="GPU Active Engines"
                value={display(gpu.active_engine_count)}
                detail={`Highest individual engine: ${display(gpu.highest_engine_utilization_percent, '%')}`}
              />
              <MetricCard
                label="Battery"
                value={display(batteryPercent, '%')}
                detail={systemBattery.plugged_in
                  ? 'External power connected'
                  : battery.discharging ? 'Discharging' : battery.charging ? 'Charging' : 'Power state unknown'}
              />
            </div>
            <p className="eco-inline-note">
              GPU engine readings do not represent total GPU utilization.
            </p>
          </section>

          <section className="eco-section">
            <div className="eco-section-heading">
              <div>
                <h2>Energy Usage</h2>
                <p>Available power and energy measurements</p>
              </div>
            </div>

            <div className="eco-metric-grid eco-two-column">
              <MetricCard
                label="CPU Package Power"
                value={display(energy.average_package_power_w, ' W')}
                detail={energy.measurement_source || 'Source unavailable'}
              />
              <MetricCard
                label="Interval CPU Package Energy"
                value={display(energy.energy_consumed_wh, ' Wh')}
                detail={energy.interval_seconds != null
                  ? `Measured over ${energy.interval_seconds} seconds`
                  : 'Interval unavailable'}
              />
              <MetricCard
                label="Battery-side Discharge Rate"
                value={display(battery.discharge_rate_w, ' W')}
                detail={battery.discharge_rate_raw_unit || 'Battery-side measurement'}
              />
              <MetricCard
                label="Whole-device Electricity"
                value="Unavailable"
                detail="Not measured by current hardware telemetry"
              />
            </div>
            <p className="eco-inline-note">
              CPU package energy is not whole-laptop energy. Battery-side power is separate,
              and its WMI unit conversion is assumed and unverified.
            </p>
          </section>

          <section className="eco-section">
            <div className="eco-section-heading">
              <div>
                <h2>Water Footprint</h2>
                <p>Operational and manufacturing measurements</p>
              </div>
            </div>

            <div className="eco-water-panel">
              <WaterMetric
                title="Direct Cooling Water"
                item={directWater}
                note={`Cooling type: ${directWater.cooling_type || 'unknown'} · Provenance: ${directWater.provenance || 'unavailable'}`}
              />
              <WaterMetric
                title="Indirect Electricity Water"
                item={indirectWater}
                note={`Electricity scope: ${water.electricity?.scope || 'unknown'} · Intensity: ${display(indirectWater.intensity_l_per_kwh, ' L/kWh')}`}
              />
              <WaterMetric
                title="Manufacturing Water"
                item={manufacturingWater}
                note="Embodied/manufacturing water is separate from operational water."
              />
            </div>
            <p className="eco-inline-note">
              Unavailable measurements are not treated as zero. No total water figure
              is inferred from missing inputs.
            </p>
          </section>

          <section className="eco-section eco-history-section">
            <div className="eco-section-heading">
              <div>
                <h2>Historical Records</h2>
                <p>Saved measurements from your explicit Refresh actions</p>
              </div>
              <span className="eco-history-count">
                {historyRecords.length} saved
              </span>
            </div>

            {historyLoading && historyRecords.length === 0 && (
              <p className="eco-muted-note">Loading saved history...</p>
            )}

            {historyError && (
              <p className="eco-history-error" role="alert">{historyError}</p>
            )}

            {!historyLoading && !historyError && historyRecords.length === 0 && (
              <p className="eco-muted-note">
                No saved measurements yet. Click Refresh to capture your first historical record.
              </p>
            )}

            {historyRecords.length > 0 && (
              <div className="eco-history-list">
                {historyRecords.map((record) => {
                  const saved = record.snapshot || {}
                  const savedSystem = saved.system || {}
                  const savedCpu = savedSystem.cpu || {}
                  const savedMemory = savedSystem.memory || {}
                  const savedEnergy = saved.energy || {}
                  const savedWater = saved.water || {}

                  return (
                    <article className="eco-history-record" key={record.id}>
                      <div className="eco-history-record-header">
                        <strong>{timestampLabel(record.captured_at)}</strong>
                        <span>Record #{record.id}</span>
                      </div>

                      <div className="eco-history-metrics">
                        <div>
                          <span>CPU</span>
                          <strong>{display(savedCpu.usage_percent, '%')}</strong>
                        </div>
                        <div>
                          <span>RAM</span>
                          <strong>{display(savedMemory.usage_percent, '%')}</strong>
                        </div>
                        <div>
                          <span>CPU package energy</span>
                          <strong>{display(savedEnergy.energy_consumed_wh, ' Wh')}</strong>
                        </div>
                        <div>
                          <span>Whole-device energy</span>
                          <strong>Unavailable</strong>
                        </div>
                      </div>

                      <div className="eco-history-water">
                        <span>Direct water: {display(savedWater.direct_cooling_water?.litres, ' L')}</span>
                        <span>Indirect water: {display(savedWater.indirect_electricity_water?.litres, ' L')}</span>
                        <span>Manufacturing water: {display(savedWater.manufacturing_water?.litres, ' L')}</span>
                      </div>
                    </article>
                  )
                })}
              </div>
            )}

            <p className="eco-inline-note">
              Showing up to 20 recent saved records. Historical values are snapshots,
              not continuous measurements. Missing readings remain unavailable.
            </p>
          </section>
        </>
      )}

      <NotesPanel
        open={notesOpen}
        onClose={() => setNotesOpen(false)}
        completeness={completeness}
        recommendations={recommendations}
        recommendationReport={recommendationReport}
      />
    </main>
  )
}
