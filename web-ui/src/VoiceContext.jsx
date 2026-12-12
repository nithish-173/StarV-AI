import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react'
import { VoiceContext } from './useVoice'

export function VoiceProvider({ children }) {
  const [voiceState, setVoiceState] = useState('idle')
  const [transcript, setTranscript] = useState('')
  const [interimTranscript, setInterimTranscript] = useState('')
  const [voiceError, setVoiceError] = useState('')
  const [isSupported] = useState(() => (
    typeof window !== 'undefined' &&
    Boolean(window.SpeechRecognition || window.webkitSpeechRecognition)
  ))

  const recognitionRef = useRef(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition

    if (!SpeechRecognition) return undefined

    const recognition = new SpeechRecognition()
    recognition.continuous = false
    recognition.interimResults = true
    recognition.lang = 'en-US'

    recognition.onresult = (event) => {
      let finalText = ''
      let interimText = ''

      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        const result = event.results[index]
        const text = result[0]?.transcript || ''

        if (result.isFinal) {
          finalText += text
        } else {
          interimText += text
        }
      }

      if (!mountedRef.current) return

      if (finalText.trim()) {
        setTranscript(finalText.trim())
        setInterimTranscript('')
      } else {
        setInterimTranscript(interimText)
      }
    }

    recognition.onerror = (event) => {
      if (!mountedRef.current) return

      // Silence and intentional cancellation are not user-facing errors.
      if (event.error === 'no-speech' || event.error === 'aborted') {
        setVoiceError('')
        return
      }

      const errorMessages = {
        'not-allowed': 'Microphone permission denied. Allow microphone access in browser settings.',
        'service-not-allowed': 'Speech recognition service is unavailable.',
        'audio-capture': 'No microphone detected. Check your microphone connection.',
        'network': 'Speech recognition network error. Check your connection.',
      }

      setVoiceError(
        errorMessages[event.error] || 'Speech recognition failed. Please try again.'
      )
      setVoiceState('idle')
    }

    recognition.onend = () => {
      if (!mountedRef.current) return

      setVoiceState('idle')
      setInterimTranscript('')
      window.dispatchEvent(new CustomEvent('personal-ai:voice-end'))
    }

    recognitionRef.current = recognition

    return () => {
      mountedRef.current = false
      recognition.onresult = null
      recognition.onerror = null
      recognition.onend = null

      try {
        recognition.stop()
      } catch {
        // Recognition may already be stopped.
      }

      recognitionRef.current = null
    }
  }, [])

  const startListening = useCallback(() => {
    const recognition = recognitionRef.current

    if (!recognition) {
      setVoiceError('Speech recognition is not supported in this browser.')
      return false
    }

    window.speechSynthesis?.cancel()
    setTranscript('')
    setInterimTranscript('')
    setVoiceError('')

    try {
      recognition.start()
      setVoiceState('listening')
      window.dispatchEvent(new CustomEvent('personal-ai:voice-listening'))
      return true
    } catch (error) {
      setVoiceError(error.message || 'Could not start microphone.')
      return false
    }
  }, [])

  const stopListening = useCallback(() => {
    try {
      recognitionRef.current?.stop()
    } catch {
      // Recognition may already be stopped.
    }

    setVoiceState('idle')
  }, [])

  const speak = useCallback((text) => {
    if (!text || !window.speechSynthesis || !window.SpeechSynthesisUtterance) {
      return false
    }

    window.speechSynthesis.cancel()

    const utterance = new SpeechSynthesisUtterance(text)
    utterance.lang = 'en-US'

    utterance.onstart = () => {
      setVoiceState('speaking')
      window.dispatchEvent(new CustomEvent('personal-ai:voice-start'))
    }

    utterance.onend = () => {
      setVoiceState('idle')
      window.dispatchEvent(new CustomEvent('personal-ai:voice-end'))
    }

    utterance.onerror = () => {
      setVoiceState('idle')
      window.dispatchEvent(new CustomEvent('personal-ai:voice-end'))
    }

    window.speechSynthesis.speak(utterance)
    return true
  }, [])

  const stopSpeaking = useCallback(() => {
    window.speechSynthesis?.cancel()
    setVoiceState('idle')
    window.dispatchEvent(new CustomEvent('personal-ai:voice-end'))
  }, [])

  const setThinking = useCallback((enabled) => {
    setVoiceState(enabled ? 'thinking' : 'idle')
    window.dispatchEvent(
      new CustomEvent('personal-ai:voice-state', {
        detail: { state: enabled ? 'thinking' : 'idle' },
      }),
    )
  }, [])

  const value = {
    voiceState,
    transcript,
    interimTranscript,
    voiceError,
    isSupported,
    startListening,
    stopListening,
    speak,
    stopSpeaking,
    setThinking,
    clearTranscript: () => {
      setTranscript('')
      setInterimTranscript('')
    },
  }

  return (
    <VoiceContext.Provider value={value}>
      {children}
    </VoiceContext.Provider>
  )
}



