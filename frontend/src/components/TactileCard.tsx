import React, { useRef, useState } from 'react'
import { triggerTactile } from '../lib/feedback'

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  children: React.ReactNode
  tiltMax?: number
}

interface Ripple { id: number; x: number; y: number }

export const TactileCard: React.FC<CardProps> = ({
  children, className = '', tiltMax = 4.2, onClick, ...rest
}) => {
  const ref = useRef<HTMLDivElement>(null)
  const [tf, setTf] = useState('perspective(1200px) rotateX(0deg) rotateY(0deg)')
  const [spot, setSpot] = useState({ x: 50, y: 30, active: false })
  const [ripples, setRipples] = useState<Ripple[]>([])

  const onMove = (x: number, y: number) => {
    const el = ref.current
    if (!el) return
    const r = el.getBoundingClientRect()
    const px = (x - r.left) / r.width
    const py = (y - r.top) / r.height
    setTf(`perspective(1200px) rotateX(${((0.5 - py) * tiltMax * 2).toFixed(2)}deg) rotateY(${((px - 0.5) * tiltMax * 2).toFixed(2)}deg)`)
    setSpot({ x: px * 100, y: py * 100, active: true })
  }

  const spawn = (x: number, y: number) => {
    const el = ref.current
    if (!el) return
    const r = el.getBoundingClientRect()
    const id = Date.now() + Math.random()
    setRipples((prev) => [...prev.slice(-3), { id, x: x - r.left, y: y - r.top }])
    window.setTimeout(() => setRipples((prev) => prev.filter((i) => i.id !== id)), 660)
  }

  return (
    <div
      ref={ref}
      onPointerMove={(e) => { if (e.pointerType !== 'touch') onMove(e.clientX, e.clientY) }}
      onPointerDown={(e) => { onMove(e.clientX, e.clientY); spawn(e.clientX, e.clientY) }}
      onPointerLeave={() => { setTf('perspective(1200px) rotateX(0deg) rotateY(0deg)'); setSpot((s) => ({ ...s, active: false })) }}
      onClick={(e) => { if (onClick) { triggerTactile('tap'); onClick(e) } }}
      style={{
        transform: tf,
        transition: spot.active ? 'transform 85ms ease-out' : 'transform 460ms cubic-bezier(0.22, 1, 0.36, 1)',
      }}
      className={`ti-panel reticle-box ${className}`}
      {...rest}
    >
      <div
        className="pointer-events-none absolute inset-0 transition-opacity duration-200"
        style={{
          opacity: spot.active ? 1 : 0,
          background: `radial-gradient(320px circle at ${spot.x}% ${spot.y}%, rgba(229,190,103,0.11), transparent 60%)`,
        }}
      />
      {ripples.map((rp) => (
        <span key={rp.id} className="ripple-ring" style={{ left: rp.x, top: rp.y, width: 96, height: 96 }} />
      ))}
      <div className="relative z-10 h-full">{children}</div>
    </div>
  )
}

interface MagProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'default' | 'gold' | 'active' | 'alert'
  strength?: number
}

export const MagneticButton: React.FC<MagProps> = ({
  children, className = '', variant = 'default', strength = 0.22, onClick, ...rest
}) => {
  const ref = useRef<HTMLButtonElement>(null)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [ripples, setRipples] = useState<Ripple[]>([])

  const cls =
    variant === 'gold' ? 'mag-btn mag-btn-gold'
    : variant === 'active' ? 'mag-btn mag-btn-active'
    : variant === 'alert' ? 'mag-btn mag-btn-alert'
    : 'mag-btn'

  return (
    <button
      ref={ref}
      onPointerMove={(e) => {
        if (e.pointerType === 'touch' || !ref.current) return
        const r = ref.current.getBoundingClientRect()
        setOffset({
          x: (e.clientX - (r.left + r.width / 2)) * strength,
          y: (e.clientY - (r.top + r.height / 2)) * strength,
        })
      }}
      onPointerLeave={() => setOffset({ x: 0, y: 0 })}
      onPointerDown={(e) => {
        if (!ref.current) return
        const r = ref.current.getBoundingClientRect()
        const id = Date.now() + Math.random()
        setRipples((p) => [...p.slice(-2), { id, x: e.clientX - r.left, y: e.clientY - r.top }])
        window.setTimeout(() => setRipples((p) => p.filter((i) => i.id !== id)), 650)
      }}
      onClick={(e) => { triggerTactile(variant === 'gold' ? 'confirm' : 'tap'); onClick?.(e) }}
      style={{ transform: `translate3d(${offset.x.toFixed(1)}px, ${offset.y.toFixed(1)}px, 0)` }}
      className={`${cls} ${className}`}
      {...rest}
    >
      {ripples.map((rp) => (
        <span key={rp.id} className="ripple-ring" style={{ left: rp.x, top: rp.y, width: 72, height: 72 }} />
      ))}
      <span className="relative z-10 inline-flex items-center gap-2">{children}</span>
    </button>
  )
}
