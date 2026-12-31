import { useEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from 'react'
import { press } from '../lib/feedback'
import { stage } from '../world/Stage'

export function Key({ tone = '', small, onClick, className = '', ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { tone?: '' | 'go'; small?: boolean }) {
  return <button type="button" {...rest} className={`key ${tone} ${small ? 'small' : ''} ${className}`} onPointerDown={() => press()} onClick={onClick} />
}

/** One-of-many cockpit selector, exposed to assistive tech as a radio group. */
export function Selector<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; text: string }[]; onChange: (v: T) => void }) {
  const move = (e: React.KeyboardEvent, i: number) => {
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0
    if (!d) return
    e.preventDefault(); const n = (i + d + options.length) % options.length; press(); onChange(options[n].value)
    ;(e.currentTarget.parentElement!.children[n] as HTMLElement).focus()
  }
  return <div className="field"><span>{label}</span><div className="keys even" role="radiogroup" aria-label={label}>
    {options.map((o, i) => <button key={o.value} type="button" role="radio" aria-checked={o.value === value} tabIndex={o.value === value ? 0 : -1} className="key small" onPointerDown={() => press()} onClick={() => onChange(o.value)} onKeyDown={(e) => move(e, i)}>{o.text}</button>)}
  </div></div>
}

export function Lever({ label, value, min, max, step = 1, show, onChange, disabled }: { label: string; value: number; min: number; max: number; step?: number; show: string; onChange: (v: number) => void; disabled?: boolean }) {
  return <div className="field"><label><span>{label}</span><b>{show}</b></label>
    <input type="range" aria-label={label} aria-valuetext={show} min={min} max={max} step={step} value={value} disabled={disabled}
      style={{ '--at': `${((value - min) / (max - min)) * 100}%`, opacity: disabled ? 0.35 : 1 } as React.CSSProperties} onChange={(e) => { press('detent'); onChange(Number(e.target.value)) }} />
  </div>
}

const ROLL = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:+-%'
function Flap({ to, delay }: { to: string; delay: number }) {
  const [s, set] = useState({ now: to, prev: to, n: 0 })
  const seen = useRef(to)
  useEffect(() => {
    if (to === seen.current) return
    const from = seen.current; seen.current = to
    if (stage.still) { set({ now: to, prev: to, n: 0 }); return }
    // Roll through a few real characters, as a split-flap drum does, then settle.
    const end = Math.max(0, ROLL.indexOf(to)), hops = 3 + Math.floor(Math.random() * 3), seq = [...Array(hops)].map((_, i) => ROLL[(end - hops + i + ROLL.length) % ROLL.length]).concat(to)
    let i = 0, prev = from, id = 0
    const tick = () => { const now = seq[i++]; const p = prev; set((q) => ({ now, prev: p, n: q.n + 1 })); prev = now; if (i < seq.length) id = window.setTimeout(tick, 105) }
    id = window.setTimeout(tick, delay)
    return () => clearTimeout(id)
  }, [to, delay])
  return <span className="flap"><i className="t"><b>{s.now}</b></i><i className="b"><b>{s.prev}</b></i>{s.n > 0 && <><i key={`t${s.n}`} className="t ft"><b>{s.prev}</b></i><i key={`b${s.n}`} className="b fb"><b>{s.now}</b></i></>}</span>
}

export function FlapRow({ label, text, width, tone = '', size }: { label: string; text: string; width: number; tone?: '' | 'warn' | 'good' | 'note'; size?: number }) {
  const cells = text.toUpperCase().padEnd(width).slice(0, width).split('')
  return <div className="flaprow"><span>{label}</span><span className="sr">{text}</span>
    <div className={`flaps ${tone}`} aria-hidden style={size ? ({ '--fs': `${size}px` } as React.CSSProperties) : undefined}>{cells.map((c, i) => <Flap key={i} to={c} delay={i * 34} />)}</div></div>
}

export const Field = ({ label, children }: { label: string; children: ReactNode }) => <label className="field"><span>{label}</span>{children}</label>
