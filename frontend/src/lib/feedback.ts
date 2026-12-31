// Physical response for controls: a short vibration where the device has one, and a
// synthesised switch click when sound is turned on. Sound is off until asked for.
let ctx: AudioContext | null = null
let on = false
export const soundOn = () => on
export function setSound(v: boolean) { on = v; if (v) { ctx ??= new AudioContext(); void ctx.resume() } }

export function press(kind: 'key' | 'detent' | 'land' = 'key') {
  if (kind !== 'detent' && navigator.userActivation?.hasBeenActive) navigator.vibrate?.(kind === 'land' ? [8, 40, 14] : 9)
  if (!on || !ctx) return
  const t = ctx.currentTime, len = kind === 'detent' ? 0.018 : 0.05
  const buf = ctx.createBuffer(1, ctx.sampleRate * len, ctx.sampleRate), d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.exp((-i / d.length) * 9)
  const src = ctx.createBufferSource(), bp = ctx.createBiquadFilter(), g = ctx.createGain()
  src.buffer = buf; bp.type = 'bandpass'; bp.frequency.value = kind === 'land' ? 900 : kind === 'detent' ? 3400 : 1900; bp.Q.value = 1.2
  g.gain.value = kind === 'detent' ? 0.1 : 0.34
  src.connect(bp).connect(g).connect(ctx.destination); src.start(t)
}
