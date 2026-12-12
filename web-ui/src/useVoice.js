import { createContext, useContext } from 'react'

export const VoiceContext = createContext(null)

export function useVoice() {
  const context = useContext(VoiceContext)

  if (!context) {
    throw new Error('useVoice must be used inside VoiceProvider')
  }

  return context
}
