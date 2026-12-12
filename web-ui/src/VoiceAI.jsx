import { useEffect, useRef, useState } from 'react'
import { useVoice } from './useVoice'
import VoiceOrb from './VoiceOrb'
import './VoiceAI.css'

export default function VoiceAI({ onSendMessage, loading = false }) {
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
    clearTranscript,
  } = useVoice()

  const armedRef = useRef(false)
  const processingRef = useRef(false)
  const [message, setMessage] = useState(
    'Tap the microphone and speak to StarV.'
  )

  useEffect(() => {
    if (!transcript.trim() || !armedRef.current || processingRef.current) {
      return
    }

    const question = transcript.trim()
    armedRef.current = false
    processingRef.current = true

    async function processVoiceRequest() {
      setMessage('Processing your request...')
      setThinking(true)

      try {
        const answer = await onSendMessage(question)

        if (answer) {
          setMessage('Your answer is ready.')
          speak(answer)
        } else {
          setMessage('I could not get a response. Please try again.')
          setThinking(false)
        }
      } catch (error) {
        console.error('Voice AI request failed:', error)
        setMessage('Something went wrong. Please try again.')
        setThinking(false)
      } finally {
        processingRef.current = false
      }
    }

    processVoiceRequest()
  }, [transcript, onSendMessage, setThinking, speak])

  function toggleListening() {
    if (voiceState === 'listening') {
      armedRef.current = false
      stopListening()
      setMessage('Listening stopped.')
      return
    }

    if (!isSupported || loading || processingRef.current) return

    clearTranscript()
    armedRef.current = true
    setMessage('Listening. Speak now...')
    startListening()
  }

  return (
    <section className="voice-ai-page">
      <header className="voice-ai-header">
        <div className="voice-ai-brand">
          <span className="voice-ai-brand-mark">✦</span>
          <span>STARV</span>
        </div>
        <div className="voice-ai-live">
          <span />
          VOICE INTERFACE
        </div>
      </header>

      <main className="voice-ai-main">
        <div className="voice-ai-heading">
          <p className="voice-ai-eyebrow">YOUR STARV ASSISTANT</p>
          <h1>Voice AI</h1>
          <p>Talk naturally. Let StarV take care of the rest.</p>
        </div>

        <div className="voice-ai-orb-stage">
          <div className="voice-ai-orb-halo" />
          <div className="voice-ai-orb-ring voice-ai-orb-ring-one" />
          <div className="voice-ai-orb-ring voice-ai-orb-ring-two" />
          <VoiceOrb />
        </div>

        <div className="voice-ai-status" aria-live="polite">
          <span className={`voice-ai-status-dot ${voiceState}`} />
          <span>
            {voiceState === 'listening' ? 'Listening'
              : voiceState === 'thinking' ? 'Thinking'
                : voiceState === 'speaking' ? 'Speaking'
                  : loading ? 'Processing' : 'Ready'}
          </span>
        </div>

        <p className="voice-ai-message">{message}</p>

        {(transcript || interimTranscript) && (
          <div className="voice-ai-transcript">
            <span>YOU SAID</span>
            <p>{[transcript, interimTranscript].filter(Boolean).join(' ')}</p>
          </div>
        )}

        {voiceError && (
          <p className="voice-ai-error" role="alert">{voiceError}</p>
        )}

        <button
          className={`voice-ai-mic-button ${voiceState === 'listening' ? 'active' : ''}`}
          type="button"
          onClick={toggleListening}
          disabled={!isSupported || loading || voiceState === 'thinking' || voiceState === 'speaking'}
          aria-label={voiceState === 'listening' ? 'Stop listening' : 'Start voice conversation'}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <rect x="9" y="2" width="6" height="13" rx="3" />
            <path d="M5 11a7 7 0 0 0 14 0M12 18v4m-4 0h8" />
          </svg>
        </button>

        <p className="voice-ai-mic-hint">
          {voiceState === 'listening'
            ? 'Tap to stop listening'
            : 'Tap the microphone to speak'}
        </p>

        {!isSupported && (
          <p className="voice-ai-error">
            Speech recognition is not supported in this browser.
          </p>
        )}
      </main>

      <footer className="voice-ai-footer">
        <span>PRIVATE VOICE EXPERIENCE</span>
        <span>STARV</span>
      </footer>
    </section>
  )
}