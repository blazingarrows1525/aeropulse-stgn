import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { ContactShadows, Environment, Html, Lightformer, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import type { AirportNode, RouteEdge } from '../lib/api'
import { buildAirlinerGeometry, createEarthTextures, latLonToSphere } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'

const R = 2.02

interface Ripple { id: number; pos: THREE.Vector3; quat: THREE.Quaternion; t0: number }

function StudioGlobeScene({
  airports,
  routes,
  isNight,
  overlayRef,
  onSelectHub,
}: {
  airports: AirportNode[]
  routes: RouteEdge[]
  isNight: boolean
  overlayRef: React.RefObject<HTMLDivElement | null>
  onSelectHub?: (hub: AirportNode) => void
}) {
  const globeGroupRef = useRef<THREE.Group>(null)
  const gimbalRef = useRef<THREE.Mesh>(null)
  const cloudRef = useRef<THREE.Group>(null)
  const planeRefs = useRef<(THREE.Group | null)[]>([])
  const rippleMeshRefs = useRef<(THREE.Mesh | null)[]>([])
  const [hovered, setHovered] = useState<string | null>(null)
  const [selected, setSelected] = useState<AirportNode | null>(null)
  const [ripples, setRipples] = useState<Ripple[]>([])
  const clockRef = useRef(0)

  const { map, bumpMap } = useMemo(() => createEarthTextures(isNight), [isNight])
  useEffect(() => () => { map.dispose(); bumpMap.dispose() }, [map, bumpMap])

  const byIata = useMemo(() => {
    const m = new Map<string, AirportNode>()
    airports.forEach((a) => m.set(a.iata, a))
    return m
  }, [airports])

  const flightPaths = useMemo(() => {
    return routes.slice(0, 48).map((rt, idx) => {
      const a = byIata.get(rt.origin)
      const b = byIata.get(rt.dest)
      if (!a || !b) return null
      const p1 = latLonToSphere(a.lat, a.lon, R + 0.018)
      const p2 = latLonToSphere(b.lat, b.lon, R + 0.018)
      const dist = p1.distanceTo(p2)
      const lift = R + 0.14 + dist * 0.22
      const mid = p1.clone().add(p2).multiplyScalar(0.5).normalize().multiplyScalar(lift)
      const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2)
      const geom = new THREE.BufferGeometry().setFromPoints(curve.getPoints(36))
      const color = rt.del15_rate >= 0.22 ? (isNight ? '#f05a2b' : '#d9481e') : rt.del15_rate >= 0.17 ? (isNight ? '#dca030' : '#b87d14') : (isNight ? '#6fa3cf' : '#1b4d7a')
      const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color, transparent: true, opacity: idx < 18 ? 0.78 : 0.34 }))
      return { rt, curve, line, color, speed: 0.09 + (idx % 7) * 0.018, offset: (idx * 0.173) % 1, hasPlane: idx < 18 }
    }).filter(Boolean) as { rt: RouteEdge; curve: THREE.QuadraticBezierCurve3; line: THREE.Line; color: string; speed: number; offset: number; hasPlane: boolean }[]
  }, [byIata, routes, isNight])

  const planeModels = useMemo(() => {
    return Array.from({ length: 18 }, (_, i) => {
      const accent = i % 3 === 0 ? (isNight ? '#f05a2b' : '#d9481e') : (isNight ? '#6fa3cf' : '#1b4d7a')
      const g = buildAirlinerGeometry(isNight ? '#e4eaf0' : '#ffffff', accent, '#111922')
      g.scale.setScalar(0.125)
      return g
    })
  }, [isNight])

  const clouds = useMemo(() => {
    return Array.from({ length: 20 }, (_, i) => {
      const lat = -20 + ((i * 37) % 80)
      const lon = -165 + ((i * 53) % 330)
      const pos = latLonToSphere(lat, lon, R + 0.17 + (i % 3) * 0.045)
      const nrm = pos.clone().normalize()
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), nrm)
      return { pos, q, s: 0.068 + (i % 4) * 0.025 }
    })
  }, [])

  const spawnRipple = (worldLocal: THREE.Vector3) => {
    const nrm = worldLocal.clone().normalize()
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), nrm)
    const id = Date.now() + Math.random()
    const pos = nrm.multiplyScalar(R + 0.026)
    setRipples((prev) => [...prev.slice(-4), { id, pos, quat, t0: clockRef.current }])
    window.setTimeout(() => setRipples((prev) => prev.filter((rp) => rp.id !== id)), 1400)
  }

  const tmpPos = useMemo(() => new THREE.Vector3(), [])
  const tmpNext = useMemo(() => new THREE.Vector3(), [])
  const tmpUp = useMemo(() => new THREE.Vector3(), [])
  const tmpMat = useMemo(() => new THREE.Matrix4(), [])
  const tmpQuat = useMemo(() => new THREE.Quaternion(), [])

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime
    clockRef.current = t
    if (globeGroupRef.current && !selected) {
      globeGroupRef.current.rotation.y += delta * 0.028
    }
    if (gimbalRef.current) gimbalRef.current.rotation.z += delta * 0.045
    if (cloudRef.current) cloudRef.current.rotation.y += delta * 0.012
    flightPaths.forEach((fp, i) => {
      if (!fp.hasPlane) return
      const grp = planeRefs.current[i]
      if (!grp) return
      const u = (t * fp.speed + fp.offset) % 1
      fp.curve.getPoint(u, tmpPos)
      fp.curve.getPoint(Math.min(0.999, u + 0.01), tmpNext)
      tmpUp.copy(tmpPos).normalize()
      grp.position.copy(tmpPos)
      tmpMat.lookAt(tmpNext, tmpPos, tmpUp)
      tmpQuat.setFromRotationMatrix(tmpMat)
      grp.quaternion.copy(tmpQuat)
    })
    ripples.forEach((rp, idx) => {
      const m = rippleMeshRefs.current[idx]
      if (!m) return
      const p = Math.min(1, (t - rp.t0) / 1.3)
      const s = 0.6 + p * 4.8
      m.scale.set(s, s, 1)
      ;(m.material as THREE.MeshBasicMaterial).opacity = (1 - p) * 0.85
    })
  })

  return (
    <group rotation={[0.42, 0.12, 0]} position={[1.18, 0.16, 0]}>
      <group ref={globeGroupRef}>
        <mesh
          receiveShadow
          castShadow
          onClick={(e) => {
            e.stopPropagation()
            if (globeGroupRef.current) {
              spawnRipple(globeGroupRef.current.worldToLocal(e.point.clone()))
              triggerTactile('tap')
            }
          }}
        >
          <sphereGeometry args={[R, 72, 72]} />
          <meshStandardMaterial map={map} bumpMap={bumpMap} bumpScale={0.048} roughness={isNight ? 0.65 : 0.72} metalness={isNight ? 0.25 : 0.06} />
        </mesh>

        <mesh ref={gimbalRef} rotation={[Math.PI / 2.25, 0.12, 0]}>
          <torusGeometry args={[R * 1.19, 0.012, 14, 140]} />
          <meshStandardMaterial color={isNight ? '#8b96a3' : '#5e6d7c'} metalness={0.85} roughness={0.28} />
        </mesh>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[R * 1.11, 0.006, 10, 140]} />
          <meshStandardMaterial color={isNight ? '#f05a2b' : '#d9481e'} metalness={0.4} roughness={0.38} transparent opacity={0.6} />
        </mesh>

        <group ref={cloudRef}>
          {clouds.map((cl, i) => (
            <group key={i} position={cl.pos} quaternion={cl.q} scale={cl.s}>
              <mesh><sphereGeometry args={[1, 10, 10]} /><meshStandardMaterial color={isNight ? '#424b57' : '#ffffff'} transparent opacity={isNight ? 0.22 : 0.56} roughness={1} /></mesh>
              <mesh position={[0.7, -0.1, 0.2]} scale={0.75}><sphereGeometry args={[1, 8, 8]} /><meshStandardMaterial color={isNight ? '#424b57' : '#ffffff'} transparent opacity={isNight ? 0.18 : 0.48} roughness={1} /></mesh>
            </group>
          ))}
        </group>

        {airports.slice(0, 75).map((a) => {
          const p = latLonToSphere(a.lat, a.lon, R + 0.012)
          const nrm = p.clone().normalize()
          const h = Math.min(0.32, 0.035 + Math.sqrt(a.total_flights / 4_000_000) * 0.27)
          const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), nrm)
          const mid = p.clone().add(nrm.clone().multiplyScalar(h / 2))
          const isActive = hovered === a.iata || selected?.iata === a.iata
          const col = isActive ? '#d9481e' : a.pagerank > 0.028 ? (isNight ? '#f05a2b' : '#d9481e') : a.pagerank > 0.015 ? (isNight ? '#dca030' : '#b87d14') : (isNight ? '#6fa3cf' : '#1b4d7a')
          return (
            <group key={a.iata}>
              <mesh
                position={mid}
                quaternion={q}
                castShadow
                onPointerOver={(e) => { e.stopPropagation(); setHovered(a.iata); document.body.style.cursor = 'pointer' }}
                onPointerOut={() => { setHovered(null); document.body.style.cursor = 'auto' }}
                onClick={(e) => {
                  e.stopPropagation()
                  setSelected(a)
                  spawnRipple(p)
                  triggerTactile('confirm')
                  onSelectHub?.(a)
                }}
              >
                <cylinderGeometry args={[isActive ? 0.022 : 0.011, isActive ? 0.028 : 0.018, h, 8]} />
                <meshStandardMaterial color={col} roughness={0.32} metalness={0.35} />
              </mesh>
              <mesh position={p.clone().add(nrm.clone().multiplyScalar(0.006))} quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), nrm)}>
                <ringGeometry args={[0.022, 0.036, 18]} />
                <meshBasicMaterial color={col} transparent opacity={isActive ? 0.95 : 0.45} side={THREE.DoubleSide} />
              </mesh>
              {selected?.iata === a.iata && (
                <Html portal={overlayRef} position={p.clone().add(nrm.clone().multiplyScalar(h + 0.14))} center>
                  <div className="pointer-events-auto aero-hud rounded-xl px-3 py-2 text-xs min-w-[165px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display font-bold text-sm" style={{ color: 'var(--ink)' }}>{a.iata}</span>
                      <button onClick={() => setSelected(null)} className="text-[10px] font-mono-num px-1.5 py-0.5 rounded bg-black/10 hover:bg-black/20">x</button>
                    </div>
                    <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>{a.city}</div>
                    <div className="font-mono-num text-[11px] mt-1 font-semibold" style={{ color: 'var(--signal)' }}>
                      {(a.total_flights / 1e6).toFixed(2)}M flights, PR {a.pagerank.toFixed(3)}
                    </div>
                  </div>
                </Html>
              )}
            </group>
          )
        })}

        {flightPaths.map((fp, i) => (
          <group key={i}>
            <primitive object={fp.line} />
            {fp.hasPlane && (
              <group ref={(el) => { planeRefs.current[i] = el }}>
                <primitive object={planeModels[i]} />
              </group>
            )}
          </group>
        ))}

        {ripples.map((rp, idx) => (
          <mesh key={rp.id} ref={(el) => { rippleMeshRefs.current[idx] = el }} position={rp.pos} quaternion={rp.quat}>
            <ringGeometry args={[0.04, 0.068, 32]} />
            <meshBasicMaterial color={isNight ? '#f05a2b' : '#d9481e'} transparent opacity={0.85} side={THREE.DoubleSide} />
          </mesh>
        ))}
      </group>
    </group>
  )
}

export const HeroOrbScene: React.FC<{
  airports: AirportNode[]
  routes: RouteEdge[]
  isNight?: boolean
  onSelectHub?: (hub: AirportNode) => void
  className?: string
}> = ({ airports, routes, isNight = false, onSelectHub, className = '' }) => {
  const overlayRef = useRef<HTMLDivElement>(null)
  const bg = isNight ? '#15181c' : '#e4eaf0'

  return (
    <div className={`relative w-full h-full stage-3d ${className}`}>
      <Canvas shadows="percentage" camera={{ position: [0.25, 0.95, 6.85], fov: 38 }} dpr={[1, 2]} gl={{ antialias: true, powerPreference: 'high-performance' }}>
        <color attach="background" args={[bg]} />
        <fog attach="fog" args={[bg, 10, 20]} />
        <ambientLight intensity={isNight ? 0.55 : 0.72} />
        <directionalLight position={[6, 8, 5]} intensity={isNight ? 1.5 : 2.1} color={isNight ? '#ffe8d6' : '#fff8ee'} castShadow shadow-mapSize-width={1024} shadow-mapSize-height={1024} />
        <directionalLight position={[-6, -2, -5]} intensity={isNight ? 0.6 : 0.65} color={isNight ? '#7da6cf' : '#c3d9ee'} />
        <Environment resolution={256}>
          <Lightformer form="rect" intensity={isNight ? 1.2 : 2.4} position={[0, 6, 4]} scale={[12, 4, 1]} color="#fffaf2" />
          <Lightformer form="circle" intensity={isNight ? 0.8 : 1.4} position={[-6, 3, -3]} scale={6} color="#b8d4ee" />
        </Environment>
        <StudioGlobeScene airports={airports} routes={routes} isNight={isNight} overlayRef={overlayRef} onSelectHub={onSelectHub} />
        <ContactShadows position={[1.18, -2.18, 0]} opacity={isNight ? 0.55 : 0.30} scale={11} blur={2.4} far={5} frames={1} color={isNight ? '#000000' : '#1b3550'} />
        <OrbitControls enableZoom minDistance={4.2} maxDistance={10.5} enablePan={false} enableDamping dampingFactor={0.07} />
      </Canvas>
      <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
    </div>
  )
}
