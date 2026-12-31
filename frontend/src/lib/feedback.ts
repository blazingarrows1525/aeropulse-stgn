let audioCtx: AudioContext | null = null
let soundEnabled = false

export function setSoundEnabled(on: boolean) {
  soundEnabled = on
  if (on && typeof window !== 'undefined' && !audioCtx) {
    const Ctx = (window as any).AudioContext || (window as any).webkitAudioContext
    if (Ctx) audioCtx = new Ctx()
  }
}

export function isSoundEnabled() {
  return soundEnabled
}

export function triggerTactile(kind: 'tap' | 'switch' | 'shock' | 'confirm' = 'tap') {
  if (typeof navigator !== 'undefined' && 'vibrate' in navigator) {
    try {
      navigator.vibrate(kind === 'shock' ? [12, 24, 10] : kind === 'confirm' ? 14 : 6)
    } catch {}
  }
  if (!soundEnabled) return
  try {
    const Ctx = (window as any).AudioContext || (window as any).webkitAudioContext
    if (!Ctx) return
    if (!audioCtx) audioCtx = new Ctx()
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {})
    const now = audioCtx.currentTime
    const osc = audioCtx.createOscillator()
    const gain = audioCtx.createGain()
    osc.type = kind === 'shock' ? 'triangle' : 'sine'
    const baseFreq = kind === 'shock' ? 150 : kind === 'confirm' ? 620 : kind === 'switch' ? 420 : 520
    osc.frequency.setValueAtTime(baseFreq, now)
    osc.frequency.exponentialRampToValueAtTime(kind === 'shock' ? 62 : baseFreq * 0.55, now + (kind === 'shock' ? 0.18 : 0.055))
    gain.gain.setValueAtTime(0.0001, now)
    gain.gain.linearRampToValueAtTime(kind === 'shock' ? 0.08 : 0.04, now + 0.006)
    gain.gain.exponentialRampToValueAtTime(0.0001, now + (kind === 'shock' ? 0.2 : 0.065))
    osc.connect(gain)
    gain.connect(audioCtx.destination)
    osc.start(now)
    osc.stop(now + 0.22)
  } catch {}
}
