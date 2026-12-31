import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { ContactShadows, Environment, Html, Lightformer, OrbitControls } from '@react-three/drei'
import DeckGL from '@deck.gl/react'
import { ArcLayer, ColumnLayer, ScatterplotLayer } from '@deck.gl/layers'
import { Map as MapLibreMap } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import * as THREE from 'three'
import { Box, CloudLightning, Layers, Map as MapIcon, Pause, Play, Radio, RotateCcw } from 'lucide-react'
import type { AirportNode, ReplayFrame, RouteEdge, StormReplay } from '../lib/api'
import { fetchLiveOpenSky } from '../lib/api'
import { buildAirlinerGeometry, createUSReliefGeometry, US_BOUNDS, usLonLatToTable } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'
import { TactileCard } from './TactileCard'

const LIGHT_MAP_STYLE = 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json'
const DARK_MAP_STYLE = 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json'

interface MapProps {
  airports: AirportNode[]
  routes: RouteEdge[]
  replays: StormReplay[]
  isNight?: boolean
  onSelectHubForShock?: (iata: string) => void
}

function delayHex(rate: number, isNight: boolean): string {
  if (rate >= 0.42) return isNight ? '#f05a2b' : '#d9481e'
  if (rate >= 0.25) return isNight ? '#dca030' : '#b87d14'
  if (rate >= 0.16) return isNight ? '#6fa3cf' : '#1b4d7a'
  return isNight ? '#43a37b' : '#1f6e52'
}

function delayRgba(rate: number, alpha = 230): [number, number, number, number] {
  if (rate >= 0.42) return [217, 72, 30, alpha]
  if (rate >= 0.25) return [184, 125, 20, alpha]
  if (rate >= 0.16) return [27, 77, 122, alpha]
  return [31, 110, 82, alpha]
}

interface TableRipple { id: number; x: number; z: number; t0: number }

function USReliefTableScene({
  airports, routes, activeFrame, showArcs, liveAircraft, showLive, selected, setSelected, isNight, overlayRef,
}: {
  airports: AirportNode[]; routes: RouteEdge[]; activeFrame: ReplayFrame | undefined
  showArcs: boolean; liveAircraft: any[]; showLive: boolean; selected: AirportNode | null
  setSelected: (a: AirportNode) => void; isNight: boolean; overlayRef: React.RefObject<HTMLDivElement | null>
}) {
  const reliefGeo = useMemo(() => createUSReliefGeometry(14, 7.6, 0.28), [])
  useEffect(() => () => reliefGeo.dispose(), [reliefGeo])

  const planeRefs = useRef<(THREE.Group | null)[]>([])
  const rippleRefs = useRef<(THREE.Mesh | null)[]>([])
  const stormGroupRef = useRef<THREE.Group>(null)
  const [ripples, setRipples] = useState<TableRipple[]>([])
  const clockRef = useRef(0)

  const byIata = useMemo(() => {
    const m: Record<string, AirportNode> = {}
    airports.forEach((a) => { m[a.iata] = a })
    return m
  }, [airports])

  const inUS = (a?: AirportNode) =>
    !!a && a.lon >= US_BOUNDS.lonMin && a.lon <= US_BOUNDS.lonMax && a.lat >= US_BOUNDS.latMin && a.lat <= US_BOUNDS.latMax

  const topCorridors = useMemo(() => {
    return routes.slice(0, 65).map((r, i) => {
      const a = byIata[r.origin]
      const b = byIata[r.dest]
      if (!inUS(a) || !inUS(b)) return null
      const [x1, z1] = usLonLatToTable(a.lon, a.lat)
      const [x2, z2] = usLonLatToTable(b.lon, b.lat)
      const d = Math.hypot(x2 - x1, z2 - z1)
      const p1 = new THREE.Vector3(x1, 0.4, z1)
      const p2 = new THREE.Vector3(x2, 0.4, z2)
      const mid = new THREE.Vector3((x1 + x2) / 2, 0.65 + d * 0.22, (z1 + z2) / 2)
      const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2)
      const geom = new THREE.BufferGeometry().setFromPoints(curve.getPoints(28))
      const col = r.del15_rate >= 0.22 ? '#d9481e' : r.del15_rate >= 0.17 ? '#b87d14' : (isNight ? '#6fa3cf' : '#1b4d7a')
      const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: i < 20 ? 0.68 : 0.28 }))
      return { curve, line, speed: 0.11 + (i % 6) * 0.02, offset: (i * 0.19) % 1, hasPlane: i < 16 }
    }).filter(Boolean) as { curve: THREE.QuadraticBezierCurve3; line: THREE.Line; speed: number; offset: number; hasPlane: boolean }[]
  }, [routes, byIata, isNight])

  const planeModels = useMemo(() => Array.from({ length: 16 }, (_, i) => {
    const g = buildAirlinerGeometry(isNight ? '#e4eaf0' : '#ffffff', i % 2 === 0 ? '#d9481e' : '#1b4d7a', '#111922')
    g.scale.setScalar(0.24)
    return g
  }), [isNight])

  const spawnRipple = (x: number, z: number) => {
    const id = Date.now() + Math.random()
    setRipples((prev) => [...prev.slice(-4), { id, x, z, t0: clockRef.current }])
    window.setTimeout(() => setRipples((prev) => prev.filter((rp) => rp.id !== id)), 1200)
  }

  const tmpPos = useMemo(() => new THREE.Vector3(), [])
  const tmpNext = useMemo(() => new THREE.Vector3(), [])
  const tmpMat = useMemo(() => new THREE.Matrix4(), [])
  const tmpUp = useMemo(() => new THREE.Vector3(0, 1, 0), [])

  useFrame((state) => {
    const t = state.clock.elapsedTime
    clockRef.current = t
    if (stormGroupRef.current) {
      stormGroupRef.current.children.forEach((child, i) => { child.position.y = 2.08 + Math.sin(t * 1.4 + i) * 0.07 })
    }
    topCorridors.forEach((c, i) => {
      if (!c.hasPlane) return
      const g = planeRefs.current[i]
      if (!g) return
      const u = (t * c.speed + c.offset) % 1
      c.curve.getPoint(u, tmpPos)
      c.curve.getPoint(Math.min(0.999, u + 0.01), tmpNext)
      g.position.copy(tmpPos)
      tmpMat.lookAt(tmpNext, tmpPos, tmpUp)
      g.quaternion.setFromRotationMatrix(tmpMat)
    })
    ripples.forEach((rp, idx) => {
      const m = rippleRefs.current[idx]
      if (!m) return
      const p = Math.min(1, (t - rp.t0) / 1.15)
      const s = 0.3 + p * 3.8
      m.scale.set(s, s, 1)
      ;(m.material as THREE.MeshBasicMaterial).opacity = (1 - p) * 0.85
    })
  })

  const usAirports = useMemo(() => airports.filter(inUS), [airports])

  return (
    <group>
      <mesh position={[0, -0.14, 0]} receiveShadow onClick={(e) => { e.stopPropagation(); spawnRipple(e.point.x, e.point.z); triggerTactile('tap') }}>
        <boxGeometry args={[16.2, 0.28, 9.6]} />
        <meshStandardMaterial color={isNight ? '#1d2228' : '#d8dfe7'} roughness={0.82} metalness={0.12} />
      </mesh>
      <gridHelper args={[15.8, 22, isNight ? '#343d48' : '#b2bfcc', isNight ? '#272d36' : '#c9d2dc']} position={[0, 0.005, 0]} />
      <mesh geometry={reliefGeo} position={[0, 0.01, 0]} castShadow receiveShadow onClick={(e) => { e.stopPropagation(); spawnRipple(e.point.x, e.point.z); triggerTactile('tap') }}>
        <meshStandardMaterial color={isNight ? '#2a313a' : '#f7f9fb'} roughness={isNight ? 0.68 : 0.6} metalness={isNight ? 0.22 : 0.06} />
      </mesh>

      {showArcs && topCorridors.map((c, i) => (
        <group key={i}>
          <primitive object={c.line} />
          {c.hasPlane && <group ref={(el) => { planeRefs.current[i] = el }}><primitive object={planeModels[i]} /></group>}
        </group>
      ))}

      {usAirports.map((a) => {
        const [x, z] = usLonLatToTable(a.lon, a.lat)
        const rate = activeFrame ? activeFrame.del15[a.idx] ?? 0.16 : 0.16
        const h = Math.min(1.65, Math.max(0.14, rate * 2.15))
        const isSel = selected?.iata === a.iata
        const col = isSel ? '#d9481e' : delayHex(rate, isNight)
        return (
          <group key={a.iata} position={[x, 0.37, z]}>
            <mesh position={[0, h / 2, 0]} castShadow
              onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer' }}
              onPointerOut={() => { document.body.style.cursor = 'auto' }}
              onClick={(e) => { e.stopPropagation(); setSelected(a); spawnRipple(x, z); triggerTactile('confirm') }}
            >
              <cylinderGeometry args={[isSel ? 0.13 : 0.075, isSel ? 0.17 : 0.105, h, 8]} />
              <meshStandardMaterial color={col} roughness={0.32} metalness={0.32} />
            </mesh>
            <mesh position={[0, 0.015, 0]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.11, isSel ? 0.28 : 0.16, 18]} />
              <meshBasicMaterial color={col} transparent opacity={isSel ? 0.95 : 0.35} side={THREE.DoubleSide} />
            </mesh>
            {isSel && (
              <Html portal={overlayRef} position={[0, h + 0.42, 0]} center>
                <div className="aero-hud rounded-xl px-2.5 py-1.5 text-[11px] font-mono-num whitespace-nowrap" style={{ color: 'var(--ink)' }}>
                  <strong>{a.iata}</strong> {(rate * 100).toFixed(1)}%
                </div>
              </Html>
            )}
          </group>
        )
      })}

      <group ref={stormGroupRef}>
        {usAirports.filter((a) => activeFrame && (activeFrame.ts_flag[a.idx] > 0 || activeFrame.sn_flag[a.idx] > 0 || activeFrame.fcat[a.idx] >= 2)).slice(0, 14).map((a) => {
          const [x, z] = usLonLatToTable(a.lon, a.lat)
          const isTs = activeFrame ? activeFrame.ts_flag[a.idx] > 0 : false
          return (
            <group key={`wx-${a.iata}`} position={[x, 2.08, z]}>
              <mesh castShadow><sphereGeometry args={[0.26, 12, 12]} /><meshStandardMaterial color={isTs ? '#424b57' : '#7b8b9c'} roughness={0.95} transparent opacity={0.86} /></mesh>
              <mesh position={[0.22, -0.05, 0.08]} scale={0.78}><sphereGeometry args={[0.24, 10, 10]} /><meshStandardMaterial color={isTs ? '#333b45' : '#8fa0b0'} roughness={0.95} transparent opacity={0.8} /></mesh>
              <mesh position={[-0.2, -0.04, -0.06]} scale={0.72}><sphereGeometry args={[0.22, 10, 10]} /><meshStandardMaterial color={isTs ? '#3c4652' : '#94a3b8'} roughness={0.95} transparent opacity={0.82} /></mesh>
              {isTs && <mesh position={[0, -0.52, 0]}><coneGeometry args={[0.045, 0.55, 5]} /><meshBasicMaterial color="#d9481e" transparent opacity={0.78} /></mesh>}
            </group>
          )
        })}
      </group>

      {showLive && liveAircraft.slice(0, 90).map((ac, i) => {
        const [x, z] = usLonLatToTable(ac.lon, ac.lat)
        const y = 0.65 + Math.min(1.1, (ac.alt_m || 8000) / 14000)
        return (
          <mesh key={ac.icao24 || i} position={[x, y, z]} rotation={[0, -((ac.heading || 0) * Math.PI) / 180, 0]}>
            <coneGeometry args={[0.06, 0.19, 4]} />
            <meshStandardMaterial color="#1f6e52" />
          </mesh>
        )
      })}

      {ripples.map((rp, idx) => (
        <mesh key={rp.id} ref={(el) => { rippleRefs.current[idx] = el }} position={[rp.x, 0.4, rp.z]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.15, 0.25, 32]} />
          <meshBasicMaterial color="#d9481e" transparent opacity={0.85} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </group>
  )
}

const MapBackground: React.FC<{ viewState: any; isNight: boolean }> = ({ viewState, isNight }) => {
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<MapLibreMap | null>(null)
  const styleUrl = isNight ? DARK_MAP_STYLE : LIGHT_MAP_STYLE
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return
    mapRef.current = new MapLibreMap({ container: containerRef.current, style: styleUrl, center: [viewState.longitude, viewState.latitude], zoom: viewState.zoom, pitch: viewState.pitch, bearing: viewState.bearing, interactive: false, attributionControl: false })
    return () => { mapRef.current?.remove(); mapRef.current = null }
  }, [])
  useEffect(() => { mapRef.current?.setStyle(styleUrl) }, [styleUrl])
  useEffect(() => { mapRef.current?.jumpTo({ center: [viewState.longitude, viewState.latitude], zoom: viewState.zoom, pitch: viewState.pitch, bearing: viewState.bearing }) }, [viewState.longitude, viewState.latitude, viewState.zoom, viewState.pitch, viewState.bearing])
  return <div ref={containerRef} className="absolute inset-0 w-full h-full pointer-events-none" />
}

export const Airspace3DMap: React.FC<MapProps> = ({ airports, routes, replays, isNight = false, onSelectHubForShock }) => {
  const [viewMode, setViewMode] = useState<'table' | 'geo'>('table')
  const [viewState, setViewState] = useState({ longitude: -96.5, latitude: 37.8, zoom: 3.9, pitch: 52, bearing: -8, minZoom: 2.6, maxZoom: 10 })
  const [replayIdx, setReplayIdx] = useState(0)
  const [frameIdx, setFrameIdx] = useState(14)
  const [playing, setPlaying] = useState(true)
  const [showArcs, setShowArcs] = useState(true)
  const [showLive, setShowLive] = useState(false)
  const [liveAircraft, setLiveAircraft] = useState<any[]>([])
  const [selected, setSelected] = useState<AirportNode | null>(airports[0] || null)
  const overlayRef = useRef<HTMLDivElement>(null)

  const activeReplay = replays[replayIdx]
  const activeFrame = activeReplay?.frames[frameIdx]

  useEffect(() => {
    if (!playing || !activeReplay) return
    const id = window.setInterval(() => setFrameIdx((f) => (f + 1) % activeReplay.frames.length), 950)
    return () => window.clearInterval(id)
  }, [playing, activeReplay])

  useEffect(() => {
    if (!showLive) return
    let mounted = true
    const load = async () => { const ac = await fetchLiveOpenSky(); if (mounted && ac.length) setLiveAircraft(ac) }
    load()
    const id = window.setInterval(load, 30000)
    return () => { mounted = false; window.clearInterval(id) }
  }, [showLive])

  const byIata = useMemo(() => { const m: Record<string, AirportNode> = {}; airports.forEach((a) => { m[a.iata] = a }); return m }, [airports])

  const geoLayers = useMemo(() => {
    const ls: any[] = []
    if (showArcs) {
      ls.push(new ArcLayer({
        id: 'route-arcs', data: routes.slice(0, 160),
        getSourcePosition: (d: RouteEdge) => byIata[d.origin] ? [byIata[d.origin].lon, byIata[d.origin].lat] : [0, 0],
        getTargetPosition: (d: RouteEdge) => byIata[d.dest] ? [byIata[d.dest].lon, byIata[d.dest].lat] : [0, 0],
        getSourceColor: (d: RouteEdge) => delayRgba(d.del15_rate, 165), getTargetColor: [27, 77, 122, 110],
        getWidth: (d: RouteEdge) => Math.max(1.2, Math.min(4.2, Math.sqrt(d.flights / 25000))), greatCircle: true,
      }))
    }
    ls.push(new ColumnLayer({
      id: 'airport-towers', data: airports, diskResolution: 12, radius: 26000, extruded: true, elevationScale: 1, pickable: true,
      getPosition: (d: AirportNode) => [d.lon, d.lat],
      getElevation: (d: AirportNode) => Math.max(18000, (activeFrame ? activeFrame.del15[d.idx] : 0.16) * 580000),
      getFillColor: (d: AirportNode) => delayRgba(activeFrame ? activeFrame.del15[d.idx] : 0.16, 235),
      updateTriggers: { getElevation: [replayIdx, frameIdx], getFillColor: [replayIdx, frameIdx] },
      onClick: (info: any) => { if (info.object) { setSelected(info.object); triggerTactile('confirm') } },
    }))
    if (showLive && liveAircraft.length) {
      ls.push(new ScatterplotLayer({ id: 'opensky-live', data: liveAircraft, getPosition: (d: any) => [d.lon, d.lat, Math.min(18000, (d.alt_m || 9000) * 1.4)], getFillColor: [31, 110, 82, 235], getRadius: 15000 }))
    }
    return ls
  }, [airports, routes, activeFrame, showArcs, showLive, liveAircraft, replayIdx, frameIdx, byIata])

  const selIdx = selected?.idx ?? 0
  const selDel = activeFrame ? activeFrame.del15[selIdx] : 0
  const selMin = activeFrame ? activeFrame.delay_min[selIdx] : 0
  const selVol = activeFrame ? activeFrame.vol[selIdx] : 0
  const selFcat = activeFrame ? ['VFR', 'MVFR', 'IFR', 'LIFR'][Math.min(3, Math.round(activeFrame.fcat[selIdx] || 0))] : 'VFR'
  const selTs = activeFrame ? activeFrame.ts_flag[selIdx] > 0 : false
  const selWind = activeFrame ? activeFrame.wind[selIdx] : 0

  return (
    <div className="relative w-full h-[calc(100vh-100px)] min-h-[600px] overflow-hidden rounded-3xl border stage-3d" style={{ borderColor: 'var(--rule)', background: isNight ? '#15181c' : '#e4eaf0' }}>
      {viewMode === 'table' ? (
        <>
          <Canvas shadows="percentage" camera={{ position: [0, 8.8, 12.2], fov: 38 }} dpr={[1, 2]}>
            <color attach="background" args={[isNight ? '#15181c' : '#e4eaf0']} />
            <fog attach="fog" args={[isNight ? '#15181c' : '#e4eaf0', 22, 42]} />
            <ambientLight intensity={isNight ? 0.6 : 0.78} />
            <directionalLight position={[10, 14, 9]} intensity={isNight ? 1.5 : 2.1} color="#fff9f0" castShadow shadow-mapSize-width={1024} shadow-mapSize-height={1024} />
            <Environment resolution={256}><Lightformer form="rect" intensity={isNight ? 1.2 : 2.2} position={[0, 10, 4]} scale={[18, 6, 1]} color="#fffaf2" /></Environment>
            <USReliefTableScene airports={airports} routes={routes} activeFrame={activeFrame} showArcs={showArcs} liveAircraft={liveAircraft} showLive={showLive} selected={selected} setSelected={setSelected} isNight={isNight} overlayRef={overlayRef} />
            <ContactShadows position={[0, -0.32, 0]} opacity={isNight ? 0.55 : 0.28} scale={22} blur={2.4} far={5} frames={1} color={isNight ? '#000' : '#1b3550'} />
            <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.12} minDistance={5.5} maxDistance={22} />
          </Canvas>
          <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
        </>
      ) : (
        <>
          <MapBackground viewState={viewState} isNight={isNight} />
          <DeckGL viewState={viewState as any} onViewStateChange={(e: any) => setViewState(e.viewState)} controller={true} layers={geoLayers}
            getTooltip={({ object }: any) => object?.iata ? { text: `${object.iata} - ${object.city}\nDelay >=15m: ${activeFrame ? (activeFrame.del15[object.idx] * 100).toFixed(1) : '-'}%` } : null} />
        </>
      )}

      <div className="absolute top-4 left-4 flex flex-col gap-2.5 max-w-[330px] z-20">
        <div className="flex flex-wrap gap-1.5">
          <button onClick={() => { setViewMode('table'); triggerTactile('switch') }} className={`tactile-btn px-3 py-1.5 text-xs ${viewMode === 'table' ? 'tactile-btn-active' : ''}`}><Box className="w-3.5 h-3.5" /> 3D Table</button>
          <button onClick={() => { setViewMode('geo'); triggerTactile('switch') }} className={`tactile-btn px-3 py-1.5 text-xs ${viewMode === 'geo' ? 'tactile-btn-active' : ''}`}><MapIcon className="w-3.5 h-3.5" /> Geo Map</button>
          <button onClick={() => { setShowArcs((v) => !v); triggerTactile('tap') }} className={`tactile-btn px-2.5 py-1.5 text-xs ${showArcs ? 'tactile-btn-active' : ''}`}><Layers className="w-3.5 h-3.5" /> Arcs</button>
          <button onClick={() => { setShowLive((v) => !v); triggerTactile('tap') }} className={`tactile-btn px-2.5 py-1.5 text-xs ${showLive ? 'tactile-btn-primary' : ''}`}><Radio className="w-3.5 h-3.5" /> Live ADS-B</button>
        </div>
        <TactileCard className="p-3.5">
          <div className="text-[11px] font-mono-num font-semibold mb-2" style={{ color: 'var(--ink-muted)' }}>2025 Recorded Storm Dispatches</div>
          <div className="flex flex-wrap gap-1.5">
            {replays.map((rp, i) => (
              <button key={rp.date} onClick={() => { setReplayIdx(i); setFrameIdx(8); triggerTactile('switch') }} className={`tactile-btn px-2.5 py-1 text-[11px] font-mono-num ${replayIdx === i ? 'tactile-btn-primary' : ''}`}>{rp.date}</button>
            ))}
          </div>
          {showLive && <div className="mt-2 text-[11px] font-mono-num" style={{ color: 'var(--sage)' }}>OpenSky live tracks: {liveAircraft.length || 'syncing...'}</div>}
        </TactileCard>
      </div>

      {selected && (
        <TactileCard className="absolute top-4 right-4 w-[270px] p-4 z-20 hidden sm:block">
          <div className="flex items-start justify-between">
            <div>
              <div className="font-display text-2xl font-extrabold tracking-tight" style={{ color: 'var(--ink)' }}>{selected.iata}</div>
              <div className="text-xs" style={{ color: 'var(--ink-muted)' }}>{selected.city}, {selected.state}</div>
            </div>
            <span className="font-mono-num text-[11px] px-2 py-0.5 rounded-md font-semibold border" style={{ borderColor: 'var(--rule-strong)', color: selTs ? 'var(--signal)' : 'var(--cobalt)' }}>{selFcat}</span>
          </div>
          <div className="grid grid-cols-2 gap-2 mt-3">
            <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}><div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>Delay ≥15m</div><div className="font-mono-num text-lg font-bold" style={{ color: 'var(--signal)' }}>{(selDel * 100).toFixed(1)}%</div></div>
            <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}><div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>Mean delay</div><div className="font-mono-num text-lg font-bold">{selMin.toFixed(1)}m</div></div>
            <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}><div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>Hourly deps</div><div className="font-mono-num text-sm font-bold">{selVol}</div></div>
            <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}><div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>Wind speed</div><div className="font-mono-num text-sm font-bold">{selWind.toFixed(1)} m/s</div></div>
          </div>
          {selTs && <div className="mt-2.5 flex items-center gap-1.5 text-[11px] font-semibold" style={{ color: 'var(--signal)' }}><CloudLightning className="w-3.5 h-3.5" /> Active thunderstorm cell</div>}
          {onSelectHubForShock && <button onClick={() => { triggerTactile('shock'); onSelectHubForShock(selected.iata) }} className="tactile-btn tactile-btn-primary w-full mt-3 py-2 text-xs">Trigger shockwave at {selected.iata}</button>}
        </TactileCard>
      )}

      <div className="absolute bottom-4 left-4 right-4 z-20">
        <div className="aero-hud rounded-2xl px-4 py-3 flex flex-wrap items-center gap-3">
          <button onClick={() => { setPlaying((p) => !p); triggerTactile('tap') }} className="tactile-btn w-9 h-9 p-0" aria-label={playing ? 'Pause' : 'Play'}>{playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}</button>
          <button onClick={() => { setFrameIdx(0); triggerTactile('tap') }} className="tactile-btn w-9 h-9 p-0" aria-label="Restart"><RotateCcw className="w-4 h-4" /></button>
          <div className="min-w-[165px]">
            <div className="font-mono-num text-xs font-bold">{activeFrame?.ts?.replace('T', ' ').slice(0, 16)} UTC</div>
            <div className="font-mono-num text-[11px]" style={{ color: 'var(--signal)' }}>NAS delay ≥15m: {activeFrame ? (activeFrame.nas_del15 * 100).toFixed(1) : '-'}%</div>
          </div>
          <input type="range" min={0} max={Math.max(0, (activeReplay?.frames?.length || 1) - 1)} value={frameIdx} onChange={(e) => { setPlaying(false); setFrameIdx(Number(e.target.value)) }} className="aero-slider flex-1 min-w-[140px]" />
          <div className="hidden lg:flex items-center gap-3 text-[11px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
            <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: '#1f6e52' }} />&lt;16%</span>
            <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: '#1b4d7a' }} />16-25%</span>
            <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: '#b87d14' }} />25-42%</span>
            <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: '#d9481e' }} />&gt;=42%</span>
          </div>
        </div>
      </div>
    </div>
  )
}
