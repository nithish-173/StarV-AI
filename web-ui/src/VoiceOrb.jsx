import { useVoice } from './useVoice'
import './VoiceOrb.css'

export default function VoiceOrb({ compact = false, showStatus = true }) {
  const { voiceState } = useVoice()

  const statusLabels = {
    idle: 'Ready',
    listening: 'Listening...',
    thinking: 'Thinking...',
    speaking: 'Speaking...',
  }

  return (
    <div
      className={`voice-orb-container ${compact ? 'compact' : 'full'} state-${voiceState}`}
      role="img"
      aria-label={`StarV voice assistant: ${statusLabels[voiceState] || 'Ready'}`}
    >
      <div className="voice-orb-glow" aria-hidden="true" />
      <div className="voice-orb-image-wrap">
        <img
          className="voice-orb-image"
          src="/orb-transparent-v3.png"
          alt=""
          draggable="false"
        />
      </div>

      {showStatus && (
        <div className="voice-orb-status" aria-live="polite">
          <span className="voice-orb-status-dot" />
          {statusLabels[voiceState] || 'Ready'}
        </div>
      )}
    </div>
  )
}
