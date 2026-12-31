import React, { useRef, useState } from 'react'
import { triggerTactile } from '../lib/feedback'

interface Props extends React.HTMLAttributes<HTMLDivElement> {
  children: React.ReactNode
  tiltMax?: number
  enableRipple?: boolean
}

interface Ripple { id: number; x: number; y: number }

export const TactileCard: React.FC<Props> = ({
  children,
  className = '',
  tiltMax = 5.5,
  enableRipple = true,
  onClick,
  ...rest
}) => {
  const ref = useRef<HTMLDivElement>(null)
  const [tf, setTf] = useState('perspective(1100px) rotateX(0deg) rotateY(0deg) translateZ(0px)')
  const [spot, setSpot] = useState<{ x: number; y: number; active: boolean }>({ x: 50, y: 30, active: false })
  const [ripples, setRipples] = useState<Ripple[]>([])

  const updateTilt = (clientX: number, clientY: number) => {
    const el = ref.current
    if (!el) return
    const r = el.getBoundingClientRect()
    const px = (clientX - r.left) / r.width
    const py = (clientY - r.top) / r.height
    const rx = (0.5 - py) * tiltMax * 2
    const ry = (px - 0.5) * tiltMax * 2
    setTf(`perspective(1100px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateZ(6px)`)
    setSpot({ x: px * 100, y: py * 100, active: true })
  }

  const spawnRipple = (clientX: number, clientY: number) => {
    if (!enableRipple || !ref.current) return
    const r = ref.current.getBoundingClientRect()
    const id = Date.now() + Math.random()
    setRipples((prev) => [...prev.slice(-3), { id, x: clientX - r.left, y: clientY - r.top }])
    window.setTimeout(() => setRipples((prev) => prev.filter((item) => item.id !== id)), 650)
  }

  return (
    <div
      ref={ref}
      onPointerMove={(e) => { if (e.pointerType !== 'touch') updateTilt(e.clientX, e.clientY) }}
      onPointerDown={(e) => {
        updateTilt(e.clientX, e.clientY)
        spawnRipple(e.clientX, e.clientY)
      }}
      onPointerLeave={() => {
        setTf('perspective(1100px) rotateX(0deg) rotateY(0deg) translateZ(0px)')
        setSpot((s) => ({ ...s, active: false }))
      }}
      onClick={(e) => {
        if (onClick) {
          triggerTactile('tap')
          onClick(e)
        }
      }}
      style={{
        transform: tf,
        transition: spot.active
          ? 'transform 90ms ease-out, box-shadow 180ms ease'
          : 'transform 420ms cubic-bezier(0.22, 1, 0.36, 1), box-shadow 260ms ease',
        boxShadow: spot.active ? 'var(--slab-shadow-hover)' : 'var(--slab-shadow)',
      }}
      className={`tactile-slab chart-corners ${className}`}
      {...rest}
    >
      {/* Dynamic directional studio specular */}
      <div
        className="pointer-events-none absolute inset-0 transition-opacity duration-200"
        style={{
          opacity: spot.active ? 1 : 0,
          background: `radial-gradient(360px circle at ${spot.x}% ${spot.y}%, rgba(255,255,255,0.22), transparent 55%)`,
        }}
      />
      {/* Live touch/click ripple rings */}
      {ripples.map((rp) => (
        <span
          key={rp.id}
          className="ripple-ring"
          style={{ left: rp.x, top: rp.y, width: 90, height: 90 }}
        />
      ))}
      <div className="relative z-10 h-full">{children}</div>
    </div>
  )
}
