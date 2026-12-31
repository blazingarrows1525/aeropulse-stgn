import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useLoader } from '@react-three/fiber'
import { Html, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { Layers, Pause, Play, Radio, RotateCcw } from 'lucide-react'
import type { AirportNode, ReplayFrame, RouteEdge, StormReplay } from '../lib/api'
import { fetchLiveOpenSky } from '../lib/api'
import { US_BOUNDS, usLonLatToTable } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'
import { MagneticButton, TactileCard } from './TactileCard'

const W = 15.6
const D = 8.4

function riskHex(rate: number): string {
  if (rate >= 0.42) return '#ff5722'
  if (rate >= 0.25) return '#e5be67'
  if (rate >= 0.16) return '#9cb3c9'
  return '#58b98e'
}

const US_MAP_VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`

const US_MAP_FRAG = `
  uniform sampler2D uDay;
  uniform sampler2D uNight;
  uniform vec2 uLonRange;
  uniform vec2 uLatRange;
  varying vec2 vUv;
  void main() {
    // Exact equirectangular crop of NASA Blue Marble & Night Lights to continental US!
    float lon = mix(uLonRange.x, uLonRange.y, vUv.x);
    float lat = mix(uLatRange.x, uLatRange.y, vUv.y);
    vec2 gUv = vec2((lon + 180.0) / 360.0, (lat + 90.0) / 180.0);

    vec3 day = texture2D(uDay, gUv).rgb;
    float luma = dot(day, vec3(0.299, 0.587, 0.114));
    vec3 night = texture2D(uNight, gUv).rgb;
    vec3 graded = mix(vec3(luma * 0.18), day * 0.22, 0.45) + pow(night, vec3(0.9)) * vec3(1.9, 1.45, 0.72);

    // Subtle radar latitude/longitude coordinate grid
    float gx = 1.0 - smoothstep(0.008, 0.025, abs(fract(lon / 5.0) - 0.5));
    float gy = 1.0 - smoothstep(0.008, 0.025, abs(fract(lat / 5.0) - 0.5));
    float grid = max(gx, gy) * 0.14;
    graded += vec3(0.62, 0.70, 0.78) * grid;

    // Soft cinema edge feathering
    float ex = smoothstep(0.0, 0.06, vUv.x) * (1.0 - smoothstep(0.94, 1.0, vUv.x));
    float ey = smoothstep(0.0, 0.08, vUv.y) * (1.0 - smoothstep(0.92, 1.0, vUv.y));
    gl_FragColor = vec4(graded * ex * ey + vec3(0.027, 0.031, 0.039) * (1.0 - ex * ey), 1.0);
  }
`

const ARC_VERT = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`
const ARC_FRAG = `
  uniform float uTime; uniform float uSpeed; uniform float uPhase; uniform vec3 uColor;
  varying vec2 vUv;
  void main() {
    float p = fract(uTime * uSpeed + uPhase);
    float dist = min(abs(vUv.x - p), 1.0 - abs(vUv.x - p));
    float pulse = exp(-dist * 16.0);
    float ends = smoothstep(0.0, 0.06, vUv.x) * (1.0 - smoothstep(0.94, 1.0, vUv.x));
    vec3 col = mix(uColor, vec3(1.0, 0.96, 0.85), pulse * 0.65);
    gl_FragColor = vec4(col, (0.14 + 0.86 * pulse) * ends);
  }
`

function SatelliteUSTwinScene({
  airports, routes, activeFrame, showArcs, showLive, liveAircraft, selected, setSelected, overlayRef,
}: {
  airports: AirportNode[]; routes: RouteEdge[]; activeFrame: ReplayFrame | undefined
  showArcs: boolean; showLive: boolean; liveAircraft: any[]
  selected: AirportNode | null; setSelected: (a: AirportNode) => void
  overlayRef: React.RefObject<HTMLDivElement | null>
}) {
  const [dayTex, nightTex] = useLoader(THREE.TextureLoader, [
    '/textures/earth-blue-marble.jpg',
    '/textures/earth-night.jpg',
  ])
  useEffect(() => {
    dayTex.colorSpace = THREE.SRGBColorSpace
    nightTex.colorSpace = THREE.SRGBColorSpace
    dayTex.anisotropy = 4
    nightTex.anisotropy = 4
  }, [dayTex, nightTex])

  const mapMat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: US_MAP_VERT,
    fragmentShader: US_MAP_FRAG,
    uniforms: {
      uDay: { value: dayTex },
      uNight: { value: nightTex },
      uLonRange: { value: new THREE.Vector2(US_BOUNDS.lonMin, US_BOUNDS.lonMax) },
      uLatRange: { value: new THREE.Vector2(US_BOUNDS.latMin, US_BOUNDS.latMax) },
    },
  }), [dayTex, nightTex])

  const byIata = useMemo(() => { const m: Record<string, AirportNode> = {}; airports.forEach((a) => { m[a.iata] = a }); return m }, [airports])
  const inUS = (a?: AirportNode) => !!a && a.lon >= US_BOUNDS.lonMin && a.lon <= US_BOUNDS.lonMax && a.lat >= US_BOUNDS.latMin && a.lat <= US_BOUNDS.latMax
  const usAirports = useMemo(() => airports.filter(inUS), [airports])

  const arcs = useMemo(() => {
    return routes.slice(0, 72).map((r, i) => {
      const a = byIata[r.origin]; const b = byIata[r.dest]
      if (!inUS(a) || !inUS(b)) return null
      const [x1, z1] = usLonLatToTable(a.lon, a.lat, W, D)
      const [x2, z2] = usLonLatToTable(b.lon, b.lat, W, D)
      const d = Math.hypot(x2 - x1, z2 - z1)
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(x1, 0.06, z1),
        new THREE.Vector3((x1 + x2) / 2, 0.38 + d * 0.24, (z1 + z2) / 2),
        new THREE.Vector3(x2, 0.06, z2)
      )
      const geo = new THREE.TubeGeometry(curve, 28, i < 22 ? 0.018 : 0.011, 5, false)
      const col = r.del15_rate >= 0.22 ? '#ff5722' : r.del15_rate >= 0.17 ? '#e5be67' : '#9cb3c9'
      const mat = new THREE.ShaderMaterial({
        vertexShader: ARC_VERT, fragmentShader: ARC_FRAG,
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
        uniforms: { uTime: { value: 0 }, uSpeed: { value: 0.14 + (i % 6) * 0.03 }, uPhase: { value: (i * 0.17) % 1 }, uColor: { value: new THREE.Color(col) } },
      })
      return { geo, mat }
    }).filter(Boolean) as { geo: THREE.TubeGeometry; mat: THREE.ShaderMaterial }[]
  }, [routes, byIata])

  useEffect(() => () => { mapMat.dispose(); arcs.forEach((a) => { a.geo.dispose(); a.mat.dispose() }) }, [mapMat, arcs])

  const stormRingRefs = useRef<(THREE.Mesh | null)[]>([])
  useFrame((state) => {
    const t = state.clock.elapsedTime
    arcs.forEach((a) => { a.mat.uniforms.uTime.value = t })
    stormRingRefs.current.forEach((m, i) => {
      if (!m) return
      const s = 0.7 + ((t * 0.7 + i * 0.23) % 1) * 1.4
      m.scale.set(s, s, 1)
      ;(m.material as THREE.MeshBasicMaterial).opacity = (1 - ((t * 0.7 + i * 0.23) % 1)) * 0.75
    })
  })

  return (
    <group>
      {/* Real NASA Satellite US Night+Day Surface */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} material={mapMat}>
        <planeGeometry args={[W, D, 1, 1]} />
      </mesh>

      {/* GLSL Animated Laser Route Corridors */}
      {showArcs && arcs.map((a, i) => <mesh key={i} geometry={a.geo} material={a.mat} />)}

      {/* Razor-thin optical hub spires + animated storm radar rings */}
      {usAirports.map((a, idx) => {
        const [x, z] = usLonLatToTable(a.lon, a.lat, W, D)
        const rate = activeFrame ? activeFrame.del15[a.idx] ?? 0.16 : 0.16
        const h = Math.max(0.14, Math.min(2.2, rate * 3.1))
        const isSel = selected?.iata === a.iata
        const isTs = activeFrame ? activeFrame.ts_flag[a.idx] > 0 : false
        const col = isSel ? '#ffffff' : riskHex(rate)
        return (
          <group key={a.iata} position={[x, 0, z]}>
            <mesh position={[0, h / 2, 0]}
              onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer' }}
              onPointerOut={() => { document.body.style.cursor = 'auto' }}
              onClick={(e) => { e.stopPropagation(); setSelected(a); triggerTactile('confirm') }}
            >
              <cylinderGeometry args={[0.02, isSel ? 0.068 : 0.044, h, 8]} />
              <meshBasicMaterial color={col} transparent opacity={isSel ? 1 : 0.9} />
            </mesh>
            <mesh position={[0, h, 0]}>
              <sphereGeometry args={[isSel ? 0.095 : 0.055, 10, 10]} />
              <meshBasicMaterial color={col} />
            </mesh>
            <mesh position={[0, 0.015, 0]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.08, isSel ? 0.24 : 0.14, 24]} />
              <meshBasicMaterial color={col} transparent opacity={isSel ? 0.95 : 0.45} side={THREE.DoubleSide} />
            </mesh>
            {isTs && (
              <mesh ref={(el) => { stormRingRefs.current[idx] = el }} position={[0, 0.022, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[0.25, 0.31, 32]} />
                <meshBasicMaterial color="#ff5722" transparent opacity={0.75} side={THREE.DoubleSide} blending={THREE.AdditiveBlending} />
              </mesh>
            )}
            {isSel && (
              <Html portal={overlayRef} position={[0, h + 0.35, 0]} center>
                <div className="ti-panel px-2.5 py-1 font-mono-num text-[10px] text-[#e5be67] whitespace-nowrap">
                  {a.iata} · {(rate * 100).toFixed(1)}%
                </div>
              </Html>
            )}
          </group>
        )
      })}

      {/* Live OpenSky ADS-B airborne dots */}
      {showLive && liveAircraft.slice(0, 120).map((ac, i) => {
        const [x, z] = usLonLatToTable(ac.lon, ac.lat, W, D)
        return (
          <mesh key={ac.icao24 || i} position={[x, 0.35 + Math.min(0.65, (ac.alt_m || 8000) / 14000), z]}>
            <octahedronGeometry args={[0.045, 0]} />
            <meshBasicMaterial color="#58b98e" />
          </mesh>
        )
      })}
    </group>
  )
}

export const Airspace3DMap: React.FC<{
  airports: AirportNode[]
  routes: RouteEdge[]
  replays: StormReplay[]
  onSelectHubForShock?: (iata: string) => void
}> = ({ airports, routes, replays, onSelectHubForShock }) => {
  const [replayIdx, setReplayIdx] = useState(0)
  const [frameIdx, setFrameIdx] = useState(22)
  const [playing, setPlaying] = useState(true)
  const [showArcs, setShowArcs] = useState(true)
  const [showLive, setShowLive] = useState(false)
  const [liveAircraft, setLiveAircraft] = useState<any[]>([])
  const [selected, setSelected] = useState<AirportNode | null>(airports[0] || null)
  const overlayRef = useRef<HTMLDivElement>(null)

  const activeReplay = replays[replayIdx]
  const activeFrame = activeReplay?.frames[Math.min(frameIdx, Math.max(0, (activeReplay?.frames?.length || 1) - 1))]

  useEffect(() => {
    if (!playing || !activeReplay) return
    const id = window.setInterval(() => setFrameIdx((f) => (f + 1) % activeReplay.frames.length), 900)
    return () => window.clearInterval(id)
  }, [playing, activeReplay])

  useEffect(() => {
    if (!showLive) return
    let mounted = true
    const load = async () => { const ac = await fetchLiveOpenSky(); if (mounted && ac.length) setLiveAircraft(ac) }
    load()
    const id = window.setInterval(load, 25000)
    return () => { mounted = false; window.clearInterval(id) }
  }, [showLive])

  const si = selected?.idx ?? 0
  const sDel = activeFrame ? activeFrame.del15[si] : 0
  const sMin = activeFrame ? activeFrame.delay_min[si] : 0
  const sVol = activeFrame ? activeFrame.vol[si] : 0
  const sCat = activeFrame ? ['VFR', 'MVFR', 'IFR', 'LIFR'][Math.min(3, Math.round(activeFrame.fcat[si] || 0))] : 'VFR'
  const sTs = activeFrame ? activeFrame.ts_flag[si] > 0 : false

  return (
    <div className="relative w-full h-[calc(100vh-88px)] min-h-[600px] overflow-hidden rounded-2xl border border-white/10 bg-[#07080a] stage-3d">
      <Canvas camera={{ position: [0, 8.6, 11.4], fov: 39 }} dpr={[1, 2]}>
        <color attach="background" args={['#07080a']} />
        <React.Suspense fallback={null}>
          <SatelliteUSTwinScene
            airports={airports} routes={routes} activeFrame={activeFrame}
            showArcs={showArcs} showLive={showLive} liveAircraft={liveAircraft}
            selected={selected} setSelected={setSelected} overlayRef={overlayRef}
          />
        </React.Suspense>
        <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.1} minDistance={4.8} maxDistance={22} />
      </Canvas>
      <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
      <div className="pointer-events-none absolute inset-0 cinema-vignette" />

      <div className="absolute top-4 left-4 flex flex-col gap-2.5 z-20 max-w-[340px]">
        <div className="flex flex-wrap gap-2">
          <MagneticButton variant={showArcs ? 'active' : 'default'} onClick={() => setShowArcs((v) => !v)}><Layers className="w-3.5 h-3.5" /> Corridors</MagneticButton>
          <MagneticButton variant={showLive ? 'alert' : 'default'} onClick={() => setShowLive((v) => !v)}><Radio className="w-3.5 h-3.5" /> Live ADS-B</MagneticButton>
        </div>
        <TactileCard className="p-3.5">
          <div className="font-mono-num text-[10px] text-[#787e87] mb-2">2025 RECORDED DISRUPTIONS</div>
          <div className="flex flex-wrap gap-1.5">
            {replays.map((rp, i) => (
              <MagneticButton key={rp.date} variant={replayIdx === i ? 'gold' : 'default'} className="px-2.5 py-1 text-[11px]" onClick={() => { setReplayIdx(i); setFrameIdx(22) }}>{rp.date}</MagneticButton>
            ))}
          </div>
          {showLive && <div className="mt-2 font-mono-num text-[10px] text-[#58b98e]">OPENSKY TRACKS: {liveAircraft.length || 'SYNCING'}</div>}
        </TactileCard>
      </div>

      {selected && (
        <TactileCard className="absolute top-4 right-4 w-[268px] p-4 z-20 hidden sm:block">
          <div className="flex items-start justify-between">
            <div>
              <div className="font-display text-2xl font-bold text-[#e5be67]">{selected.iata}</div>
              <div className="text-xs text-[#858b94]">{selected.city}</div>
            </div>
            <span className="font-mono-num text-[10px] px-2 py-0.5 rounded border border-white/15" style={{ color: sTs ? '#ff5722' : '#9cb3c9' }}>{sCat}</span>
          </div>
          <div className="grid grid-cols-2 gap-2 mt-3.5">
            <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">DELAY ≥15M</div><div className="font-mono-num text-lg font-semibold text-[#ff5722]">{(sDel * 100).toFixed(1)}%</div></div>
            <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">MEAN</div><div className="font-mono-num text-lg font-semibold">{sMin.toFixed(1)}m</div></div>
            <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">DEPS/HR</div><div className="font-mono-num text-sm">{sVol}</div></div>
            <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">PAGERANK</div><div className="font-mono-num text-sm">{selected.pagerank.toFixed(3)}</div></div>
          </div>
          {onSelectHubForShock && (
            <MagneticButton variant="gold" className="w-full mt-3" onClick={() => onSelectHubForShock(selected.iata)}>
              Simulate {selected.iata} Shockwave
            </MagneticButton>
          )}
        </TactileCard>
      )}

      <div className="absolute bottom-4 left-4 right-4 z-20">
        <div className="ti-panel px-4 py-3 flex flex-wrap items-center gap-3">
          <MagneticButton className="w-9 h-9 p-0" onClick={() => setPlaying((p) => !p)}>{playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}</MagneticButton>
          <MagneticButton className="w-9 h-9 p-0" onClick={() => setFrameIdx(0)}><RotateCcw className="w-3.5 h-3.5" /></MagneticButton>
          <div className="min-w-[175px]">
            <div className="font-mono-num text-xs text-[#f2f1ec]">{activeFrame?.ts?.replace('T', ' ').slice(0, 16)} UTC</div>
            <div className="font-mono-num text-[10px] text-[#e5be67]">NAS ≥15m: {activeFrame ? (activeFrame.nas_del15 * 100).toFixed(1) : '—'}%</div>
          </div>
          <input type="range" min={0} max={Math.max(0, (activeReplay?.frames?.length || 1) - 1)} value={frameIdx} onChange={(e) => { setPlaying(false); setFrameIdx(Number(e.target.value)) }} className="ti-slider flex-1 min-w-[140px]" />
          <div className="hidden lg:flex items-center gap-3 font-mono-num text-[10px] text-[#787e87]">
            <span><span className="inline-block w-2 h-2 mr-1 bg-[#58b98e]" />&lt;16%</span>
            <span><span className="inline-block w-2 h-2 mr-1 bg-[#9cb3c9]" />16–25%</span>
            <span><span className="inline-block w-2 h-2 mr-1 bg-[#e5be67]" />25–42%</span>
            <span><span className="inline-block w-2 h-2 mr-1 bg-[#ff5722]" />≥42%</span>
          </div>
        </div>
      </div>
    </div>
  )
}
