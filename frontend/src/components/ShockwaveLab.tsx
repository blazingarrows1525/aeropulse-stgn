import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { ContactShadows, Environment, Html, Lightformer, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { Activity, CloudLightning, Zap } from 'lucide-react'
import type { AirportNode } from '../lib/api'
import { US_BOUNDS, usLonLatToTable } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'
import { TactileCard } from './TactileCard'

interface Props {
  airports: AirportNode[]
  shockwaveData: any
  initialHub?: string
  isNight?: boolean
}

function WaveMembraneScene({
  airports, hubs, hub, setHub, severity, impacts, impactMap, byIata, isNight, waveTrigger, overlayRef,
}: {
  airports: AirportNode[]; hubs: string[]; hub: string; setHub: (h: string) => void
  severity: number; impacts: any[]; impactMap: Record<string, any>
  byIata: Record<string, AirportNode>; isNight: boolean; waveTrigger: number
  overlayRef: React.RefObject<HTMLDivElement | null>
}) {
  const meshRef = useRef<THREE.Mesh>(null)
  const triggerTimeRef = useRef(0)
  const clockRef = useRef(0)

  const src = byIata[hub]
  const [ex, ez] = src ? usLonLatToTable(src.lon, src.lat) : [0, 0]

  useEffect(() => {
    triggerTimeRef.current = clockRef.current
  }, [hub, severity, waveTrigger])

  const arcObjs = useMemo(() => {
    if (!src) return []
    return impacts.filter((x) => x.iata !== hub && byIata[x.iata]).slice(0, 14).map((imp) => {
      const target = byIata[imp.iata]
      const [tx, tz] = usLonLatToTable(target.lon, target.lat)
      const d = Math.hypot(tx - ex, tz - ez)
      const p1 = new THREE.Vector3(ex, 0.35, ez)
      const p2 = new THREE.Vector3(tx, 0.25 + Math.min(1.6, imp.delta_delay_min * 0.14), tz)
      const mid = new THREE.Vector3((ex + tx) / 2, 0.8 + d * 0.26, (ez + tz) / 2)
      const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2)
      const tubeGeo = new THREE.TubeGeometry(curve, 28, Math.max(0.018, Math.min(0.055, imp.delta_delay_min * 0.0045)), 8, false)
      return { iata: imp.iata, tubeGeo, delta: imp.delta_delay_min }
    })
  }, [src, impacts, hub, byIata, ex, ez])

  useEffect(() => () => { arcObjs.forEach((a) => a.tubeGeo.dispose()) }, [arcObjs])

  // Real-time vertex-deforming elastic shockwave membrane!
  useFrame((state) => {
    const t = state.clock.elapsedTime
    clockRef.current = t
    const mesh = meshRef.current
    if (!mesh) return
    const pos = mesh.geometry.attributes.position as THREE.BufferAttribute
    const age = t - triggerTimeRef.current
    const amp = (0.3 + (severity / 120) * 0.55) * (0.45 + 0.55 * Math.exp(-age * 0.35))
    const speed = 3.2
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i)
      const vz = pos.getY(i) // PlaneGeometry rotated -PI/2 around X maps local Y -> -Z
      const dist = Math.hypot(vx - ex, -vz - ez)
      const wave1 = Math.sin(dist * 2.1 - (t * speed)) * Math.exp(-dist * 0.26)
      const burst = Math.exp(-Math.pow(dist - (age % 5.5) * 2.8, 2) * 0.7) * Math.exp(-dist * 0.18)
      pos.setZ(i, wave1 * amp * 0.42 + burst * amp * 0.85)
    }
    pos.needsUpdate = true
    mesh.geometry.computeVertexNormals()
  })

  const usAirports = useMemo(() =>
    airports.filter((a) => a.lon >= US_BOUNDS.lonMin && a.lon <= US_BOUNDS.lonMax && a.lat >= US_BOUNDS.latMin && a.lat <= US_BOUNDS.latMax),
    [airports]
  )

  return (
    <group>
      {/* Deforming 3D shockwave membrane */}
      <mesh ref={meshRef} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[15.5, 9.2, 68, 44]} />
        <meshStandardMaterial
          color={isNight ? '#242b33' : '#e1e7ee'}
          roughness={isNight ? 0.6 : 0.55}
          metalness={isNight ? 0.3 : 0.1}
          wireframe={false}
        />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.015, 0]}>
        <planeGeometry args={[15.5, 9.2, 26, 16]} />
        <meshBasicMaterial color={isNight ? '#6fa3cf' : '#1b4d7a'} wireframe transparent opacity={isNight ? 0.14 : 0.12} />
      </mesh>

      {/* Solid arched propagation ribbons */}
      {arcObjs.map((a) => (
        <mesh key={a.iata} geometry={a.tubeGeo}>
          <meshStandardMaterial color={a.delta >= 5 ? '#d9481e' : '#b87d14'} roughness={0.3} metalness={0.25} transparent opacity={0.85} />
        </mesh>
      ))}

      {/* Epicenter 3D beacon spire */}
      {src && (
        <group position={[ex, 0.25, ez]}>
          <mesh position={[0, (severity / 120) * 1.45, 0]} castShadow>
            <cylinderGeometry args={[0.14, 0.22, (severity / 120) * 2.9, 10]} />
            <meshStandardMaterial color="#d9481e" roughness={0.28} metalness={0.35} />
          </mesh>
          <Html portal={overlayRef} position={[0, (severity / 120) * 2.9 + 0.35, 0]} center>
            <div className="aero-hud rounded-lg px-2 py-0.5 text-[11px] font-mono-num font-bold" style={{ color: 'var(--signal)' }}>
              {hub} +{severity}m
            </div>
          </Html>
        </group>
      )}

      {/* Tappable US hub pylons */}
      {usAirports.map((a) => {
        if (a.iata === hub) return null
        const [x, z] = usLonLatToTable(a.lon, a.lat)
        const imp = impactMap[a.iata]
        const dm = imp?.delta_delay_min || 0
        const h = imp ? Math.max(0.24, Math.min(2.4, dm * 0.22)) : 0.12
        const clickable = hubs.includes(a.iata)
        const col = dm >= 6 ? '#d9481e' : dm >= 2.5 ? '#b87d14' : dm > 0.2 ? (isNight ? '#6fa3cf' : '#1b4d7a') : (isNight ? '#4a5562' : '#9aa8b6')
        return (
          <mesh
            key={a.iata}
            position={[x, h / 2 + 0.08, z]}
            castShadow
            onPointerOver={(e) => { if (clickable) { e.stopPropagation(); document.body.style.cursor = 'pointer' } }}
            onPointerOut={() => { document.body.style.cursor = 'auto' }}
            onClick={(e) => {
              if (clickable) {
                e.stopPropagation()
                setHub(a.iata)
                triggerTactile('shock')
              }
            }}
          >
            <cylinderGeometry args={[imp ? 0.1 : 0.055, imp ? 0.14 : 0.075, h, 8]} />
            <meshStandardMaterial color={col} roughness={0.32} metalness={0.3} />
          </mesh>
        )
      })}
    </group>
  )
}

export const ShockwaveLab: React.FC<Props> = ({ airports, shockwaveData, initialHub = 'ATL', isNight = false }) => {
  const hubs: string[] = shockwaveData?.hubs || ['ATL', 'ORD', 'DFW', 'DEN', 'JFK']
  const [hub, setHub] = useState(hubs.includes(initialHub) ? initialHub : hubs[0])
  const [severity, setSeverity] = useState<30 | 60 | 120>(60)
  const [horizon, setHorizon] = useState<'h+1h' | 'h+3h' | 'h+6h'>('h+3h')
  const [waveTrigger, setWaveTrigger] = useState(0)
  const overlayRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (initialHub && hubs.includes(initialHub)) setHub(initialHub)
  }, [initialHub])

  const byIata = useMemo(() => { const m: Record<string, AirportNode> = {}; airports.forEach((a) => { m[a.iata] = a }); return m }, [airports])
  const impacts: { iata: string; delta_del15_pct: number; delta_delay_min: number }[] = shockwaveData?.shockwaves?.[String(severity)]?.[hub]?.[horizon] || []
  const impactMap = useMemo(() => { const m: Record<string, any> = {}; impacts.forEach((r) => { m[r.iata] = r }); return m }, [impacts])
  const downstream = impacts.filter((x) => x.iata !== hub).slice(0, 12)
  const bg = isNight ? '#15181c' : '#e4eaf0'

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-8 relative min-h-[540px] lg:h-[calc(100vh-116px)] rounded-3xl overflow-hidden border stage-3d" style={{ borderColor: 'var(--rule)', background: bg }}>
        <Canvas shadows="percentage" camera={{ position: [0, 8.2, 12.6], fov: 39 }} dpr={[1, 2]}>
          <color attach="background" args={[bg]} />
          <fog attach="fog" args={[bg, 22, 42]} />
          <ambientLight intensity={isNight ? 0.58 : 0.78} />
          <directionalLight position={[10, 14, 9]} intensity={isNight ? 1.5 : 2.1} color="#fff8ef" castShadow />
          <Environment resolution={256}><Lightformer form="rect" intensity={2} position={[0, 10, 4]} scale={[16, 6, 1]} color="#ffffff" /></Environment>
          <WaveMembraneScene airports={airports} hubs={hubs} hub={hub} setHub={setHub} severity={severity} impacts={impacts} impactMap={impactMap} byIata={byIata} isNight={isNight} waveTrigger={waveTrigger} overlayRef={overlayRef} />
          <ContactShadows position={[0, -1.0, 0]} opacity={isNight ? 0.5 : 0.22} scale={22} blur={2.4} far={5} frames={1} />
          <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.1} minDistance={5.5} maxDistance={22} />
        </Canvas>
        <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
        <div className="absolute top-4 left-4 aero-hud rounded-xl px-3.5 py-2 flex items-center gap-2 text-xs">
          <Zap className="w-4 h-4" style={{ color: 'var(--signal)' }} />
          <span className="font-display font-bold">Graph WaveNet 3D Shockwave Membrane</span>
          <span className="font-mono-num" style={{ color: 'var(--ink-muted)' }}>{hub} +{severity}m {horizon}</span>
        </div>
        <button
          onClick={() => { setWaveTrigger((w) => w + 1); triggerTactile('shock') }}
          className="tactile-btn tactile-btn-primary absolute bottom-4 right-4 px-4 py-2 text-xs"
        >
          Re-pulse wave
        </button>
      </div>

      <div className="lg:col-span-4 flex flex-col gap-4 max-h-[calc(100vh-116px)] overflow-y-auto pr-1">
        <TactileCard className="p-5">
          <div className="flex items-center gap-2 mb-2">
            <CloudLightning className="w-5 h-5" style={{ color: 'var(--signal)' }} />
            <h2 className="font-display text-lg font-bold">Shockwave Controls</h2>
          </div>
          <p className="text-xs leading-relaxed mb-4" style={{ color: 'var(--ink-muted)' }}>
            Tap any 3D pylon on the membrane or select a hub below to trigger a Graph WaveNet counterfactual forward pass across 24 held-out 2025 windows.
          </p>
          <label className="block text-xs font-semibold mb-1.5">Epicenter hub</label>
          <select value={hub} onChange={(e) => { setHub(e.target.value); triggerTactile('shock') }}
            className="w-full rounded-xl border px-3 py-2.5 text-sm font-mono-num mb-4"
            style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }}>
            {hubs.map((h) => <option key={h} value={h}>{h} — {byIata[h]?.city || h}</option>)}
          </select>
          <label className="block text-xs font-semibold mb-1.5">Storm delay injection</label>
          <div className="grid grid-cols-3 gap-2 mb-4">
            {([30, 60, 120] as const).map((s) => (
              <button key={s} onClick={() => { setSeverity(s); triggerTactile('shock') }}
                className={`tactile-btn py-2 text-xs font-mono-num ${severity === s ? 'tactile-btn-primary' : ''}`}>+{s}m</button>
            ))}
          </div>
          <label className="block text-xs font-semibold mb-1.5">Propagation horizon</label>
          <div className="grid grid-cols-3 gap-2">
            {(['h+1h', 'h+3h', 'h+6h'] as const).map((hz) => (
              <button key={hz} onClick={() => { setHorizon(hz); triggerTactile('switch') }}
                className={`tactile-btn py-2 text-xs font-mono-num ${horizon === hz ? 'tactile-btn-active' : ''}`}>{hz.replace('h+', '+')}</button>
            ))}
          </div>
        </TactileCard>

        <TactileCard className="p-5 flex-1">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4" style={{ color: 'var(--cobalt)' }} />
            <h3 className="font-display text-sm font-bold">Downstream Cascade ({horizon.replace('h+', '+')})</h3>
          </div>
          <div className="flex flex-col gap-2">
            {downstream.map((r, i) => {
              const w = Math.min(100, Math.max(6, (r.delta_delay_min / Math.max(downstream[0]?.delta_delay_min || 1, 1)) * 100))
              return (
                <div key={r.iata} className="rounded-xl px-3 py-2 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="font-mono-num font-semibold">{i + 1}. {r.iata} <span className="font-sans font-normal" style={{ color: 'var(--ink-muted)' }}>{byIata[r.iata]?.city?.split(',')[0]}</span></span>
                    <span className="font-mono-num font-semibold" style={{ color: 'var(--signal)' }}>+{r.delta_delay_min.toFixed(1)}m / +{r.delta_del15_pct.toFixed(1)}%</span>
                  </div>
                  <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ background: 'var(--canvas-deep)' }}>
                    <div className="h-full rounded-full" style={{ width: `${w}%`, background: r.delta_delay_min >= 5 ? 'var(--signal)' : 'var(--cobalt)' }} />
                  </div>
                </div>
              )
            })}
          </div>
        </TactileCard>
      </div>
    </div>
  )
}
