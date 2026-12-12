import { useEffect, useState } from 'react'
import './MultiDeviceController.css'

export default function MultiDeviceController() {
  const [speaking, setSpeaking] = useState(false)

  useEffect(() => {
    const updateVoice = () => {
      setSpeaking(Boolean(window.speechSynthesis?.speaking))
    }

    const timer = window.setInterval(updateVoice, 100)
    const onStart = () => setSpeaking(true)
    const onEnd = () => setSpeaking(false)

    window.addEventListener('personal-ai:voice-start', onStart)
    window.addEventListener('personal-ai:voice-end', onEnd)

    return () => {
      clearInterval(timer)
      window.removeEventListener('personal-ai:voice-start', onStart)
      window.removeEventListener('personal-ai:voice-end', onEnd)
    }
  }, [])

  return (
    <div className={`mdc-page ${speaking ? 'is-speaking' : ''}`}>
      <div className="hud-background">
        <div className="hud-blueprint" />
        <div className="hud-blueprint-detail" />

        <div className="hud-interface">
          <div className="hud-outer-shell">
            <div className="hud-shell-highlight" />
            <div className="hud-shell-break shell-break-one" />
            <div className="hud-shell-break shell-break-two" />

            <div className="hud-ticks hud-ticks-outer" />
            <div className="hud-ticks hud-ticks-inner" />

            <div className="hud-ring hud-ring-one" />
            <div className="hud-ring hud-ring-two" />
            <div className="hud-ring hud-ring-four" />

            <div className="hud-gold-sector" />

            <div className="hud-center">
              <div className="hud-center-grid" />
              <div className="hud-center-circles" />
              <div className="hud-center-text">PERSONAL-AI</div>
              <div className="hud-center-underline" />
            </div>

            <div className="hud-marker marker-one" />
            <div className="hud-marker marker-two" />
            <div className="hud-marker marker-three" />
            <div className="hud-marker marker-four" />
            <div className="hud-marker marker-five" />
            <div className="hud-marker marker-six" />
          </div>
        </div>
      </div>
    </div>
  )
}



