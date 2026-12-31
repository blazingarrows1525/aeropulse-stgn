import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Html, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { Activity, CloudLightning, Zap } from 'lucide-react'
import type { AirportNode } from '../lib/api'
import { US_BOUNDS, usLonLatToTable } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'
import { MagneticButton, TactileCard } from './TactileCard'

const WAVE_VERT = `
  uniform float uTime;
  uniform float uTrigger;
  uniform float uAmp;
  uniform vec2 uEpicenter;
  varying float vElev;
  varying vec2 vPos;
  void main() {
    vec3 p = position;
    vec2 wPos = vec2(p.x, -p.y);
    float d = length(wPos - uEpicenter);
    float age = max(0.0, uTime - uTrigger);
    float pulseRing = exp(-pow(d - mod(age * 2.8, 16.0), 2.0) * 0.55) * exp(-d * 0.14);
    float ripple = sin(d * 2.4 - uTime * 3.0) * exp(-d * 0.24) * 0.35;
    float z = (pulseRing * 1.1 + ripple) * uAmp;
    p.z = z;
    vElev = z;
    vPos = wPos;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`

const WAVE_FRAG = `
  uniform vec2 uEpicenter;
  varying float vElev;
  varying vec2 vPos;
  void main() {
    float h = clamp((vElev + 0.35) / 1.4, 0.0, 1.0);
    // Razor-sharp topographic contour isolines!
    float iso = abs(fract(vElev * 8.0) - 0.5);
    float line = 1.0 - smoothstep(0.012, 0.075, iso);
    float grid = 1.0 - smoothstep(0.008, 0.032, min(abs(fract(vPos.x * 0.8) - 0.5), abs(fract(vPos.y * 0.8) - 0.5)));
    vec3 base = mix(vec3(0.045, 0.052, 0.066), vec3(0.18, 0.14, 0.075), h);
    vec3 gold = vec3(0.90, 0.75, 0.40);
    vec3 alert = vec3(1.0, 0.34, 0.13);
    float d = length(vPos - uEpicenter);
    vec3 lineCol = mix(gold, alert, 1.0 - smoothstep(0.4, 4.5, d));
    vec3 col = base + lineCol * (line * (0.48 + h * 0.85)) + vec3(0.32, 0.36, 0.42) * grid * 0.18;
    float vignette = 1.0 - smoothstep(4.0, 10.5, length(vPos * vec2(0.72, 1.15)));
    gl_FragColor = vec4(col * vignette, 1.0);
  }
`

function GLSLWaveField({
  airports, hubs, hub, setHub, severity, impacts, impactMap, byIata, pulseKey, overlayRef,
}: {
  airports: AirportNode[]; hubs: string[]; hub: string; setHub: (h: string) => void
  severity: number; impacts: any[]; impactMap: Record<string, any>
  byIata: Record<string, AirportNode>; pulseKey: number
  overlayRef: React.RefObject<HTMLDivElement | null>
}) {
  const src = byIata[hub]
  const [ex, ez] = src ? usLonLatToTable(src.lon, src.lat) : [0, 0]
  const clockRef = useRef(0)

  const mat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: WAVE_VERT,
    fragmentShader: WAVE_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uTrigger: { value: 0 },
      uAmp: { value: 0.75 },
      uEpicenter: { value: new THREE.Vector2(0, 0) },
    },
  }), [])

  useEffect(() => {
    mat.uniforms.uEpicenter.value.set(ex, ez)
    mat.uniforms.uAmp.value = 0.45 + (severity / 120) * 0.9
    mat.uniforms.uTrigger.value = clockRef.current
  }, [ex, ez, severity, pulseKey, mat])

  useEffect(() => () => mat.dispose(), [mat])

  const arcs = useMemo(() => {
    if (!src) return []
    return impacts.filter((x) => x.iata !== hub && byIata[x.iata]).slice(0, 14).map((imp) => {
      const tgt = byIata[imp.iata]
      const [tx, tz] = usLonLatToTable(tgt.lon, tgt.lat)
      const d = Math.hypot(tx - ex, tz - ez)
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(ex, 0.25, ez),
        new THREE.Vector3((ex + tx) / 2, 0.9 + d * 0.28, (ez + tz) / 2),
        new THREE.Vector3(tx, 0.2 + Math.min(1.5, imp.delta_delay_min * 0.14), tz)
      )
      return { iata: imp.iata, geo: new THREE.TubeGeometry(curve, 28, Math.max(0.012, Math.min(0.032, imp.delta_delay_min * 0.004)), 6, false), dm: imp.delta_delay_min }
    })
  }, [src, impacts, hub, byIata, ex, ez])

  useEffect(() => () => arcs.forEach((a) => a.geo.dispose()), [arcs])

  useFrame((state) => {
    clockRef.current = state.clock.elapsedTime
    mat.uniforms.uTime.value = state.clock.elapsedTime
  })

  const usAirports = useMemo(() =>
    airports.filter((a) => a.lon >= US_BOUNDS.lonMin && a.lon <= US_BOUNDS.lonMax && a.lat >= US_BOUNDS.latMin && a.lat <= US_BOUNDS.latMax),
    [airports]
  )

  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} material={mat}>
        <planeGeometry args={[16.2, 9.6, 128, 84]} />
      </mesh>

      {arcs.map((a) => (
        <mesh key={a.iata} geometry={a.geo}>
          <meshBasicMaterial color={a.dm >= 5 ? '#ff5722' : '#e5be67'} transparent opacity={0.82} blending={THREE.AdditiveBlending} />
        </mesh>
      ))}

      {src && (
        <group position={[ex, 0, ez]}>
          <mesh position={[0, (severity / 120) * 1.35, 0]}>
            <cylinderGeometry args={[0.025, 0.09, (severity / 120) * 2.7, 10]} />
            <meshBasicMaterial color="#ff5722" />
          </mesh>
          <mesh position={[0, (severity / 120) * 2.7, 0]}>
            <sphereGeometry args={[0.1, 12, 12]} />
            <meshBasicMaterial color="#ffd5c7" />
          </mesh>
          <Html portal={overlayRef} position={[0, (severity / 120) * 2.7 + 0.4, 0]} center>
            <div className="ti-panel px-2 py-0.5 font-mono-num text-[10px] text-[#ff5722] border-[#ff5722]/50">
              {hub} +{severity}M
            </div>
          </Html>
        </group>
      )}

      {usAirports.map((a) => {
        if (a.iata === hub) return null
        const [x, z] = usLonLatToTable(a.lon, a.lat)
        const imp = impactMap[a.iata]
        const dm = imp?.delta_delay_min || 0
        const h = imp ? Math.max(0.28, Math.min(2.2, dm * 0.22)) : 0.09
        const click = hubs.includes(a.iata)
        const col = dm >= 5 ? '#ff5722' : dm >= 2 ? '#e5be67' : dm > 0.2 ? '#9cb3c9' : '#3a404a'
        return (
          <mesh
            key={a.iata}
            position={[x, h / 2, z]}
            onPointerOver={(e) => { if (click) { e.stopPropagation(); document.body.style.cursor = 'pointer' } }}
            onPointerOut={() => { document.body.style.cursor = 'auto' }}
            onClick={(e) => { if (click) { e.stopPropagation(); setHub(a.iata); triggerTactile('shock') } }}
          >
            <cylinderGeometry args={[imp ? 0.025 : 0.014, imp ? 0.055 : 0.028, h, 8]} />
            <meshBasicMaterial color={col} transparent opacity={imp ? 0.95 : 0.55} />
          </mesh>
        )
      })}
    </group>
  )
}

export const ShockwaveLab: React.FC<{ airports: AirportNode[]; shockwaveData: any; initialHub?: string }> = ({
  airports, shockwaveData, initialHub = 'ATL',
}) => {
  const hubs: string[] = shockwaveData?.hubs || ['ATL', 'ORD', 'DFW', 'DEN', 'JFK']
  const [hub, setHub] = useState(hubs.includes(initialHub) ? initialHub : hubs[0])
  const [severity, setSeverity] = useState<30 | 60 | 120>(60)
  const [horizon, setHorizon] = useState<'h+1h' | 'h+3h' | 'h+6h'>('h+3h')
  const [pulseKey, setPulseKey] = useState(0)
  const overlayRef = useRef<HTMLDivElement>(null)

  useEffect(() => { if (initialHub && hubs.includes(initialHub)) setHub(initialHub) }, [initialHub])

  const byIata = useMemo(() => { const m: Record<string, AirportNode> = {}; airports.forEach((a) => { m[a.iata] = a }); return m }, [airports])
  const impacts: { iata: string; delta_del15_pct: number; delta_delay_min: number }[] = shockwaveData?.shockwaves?.[String(severity)]?.[hub]?.[horizon] || []
  const impactMap = useMemo(() => { const m: Record<string, any> = {}; impacts.forEach((r) => { m[r.iata] = r }); return m }, [impacts])
  const downstream = impacts.filter((x) => x.iata !== hub).slice(0, 12)

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-8 relative min-h-[560px] lg:h-[calc(100vh-100px)] rounded-2xl overflow-hidden border border-white/10 bg-[#07080a] stage-3d">
        <Canvas camera={{ position: [0, 8.2, 12.2], fov: 39 }} dpr={[1, 2]}>
          <color attach="background" args={['#07080a']} />
          <GLSLWaveField airports={airports} hubs={hubs} hub={hub} setHub={setHub} severity={severity} impacts={impacts} impactMap={impactMap} byIata={byIata} pulseKey={pulseKey} overlayRef={overlayRef} />
          <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.12} minDistance={5} maxDistance={22} />
        </Canvas>
        <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
        <div className="absolute top-4 left-4 ti-panel px-3.5 py-2 flex items-center gap-2 font-mono-num text-[11px]">
          <Zap className="w-3.5 h-3.5 text-[#ff5722]" />
          <span className="text-[#f2f1ec]">GLSL COUNTERFACTUAL WAVE FIELD</span>
          <span className="text-[#e5be67]">{hub} +{severity}M {horizon.toUpperCase()}</span>
        </div>
        <MagneticButton variant="gold" className="absolute bottom-4 right-4" onClick={() => { setPulseKey((k) => k + 1); triggerTactile('shock') }}>
          Re-pulse Shockwave
        </MagneticButton>
      </div>

      <div className="lg:col-span-4 flex flex-col gap-4 max-h-[calc(100vh-100px)] overflow-y-auto pr-1">
        <TactileCard className="p-5">
          <div className="flex items-center gap-2 mb-2">
            <CloudLightning className="w-4 h-4 text-[#ff5722]" />
            <h2 className="font-display text-base font-bold">Perturbation Controls</h2>
          </div>
          <p className="text-xs text-[#858b94] mb-4 leading-relaxed">
            Tap any spire on the GPU contour mesh or select a hub below to fire a real trained Graph WaveNet forward pass across 24 held-out 2025 windows.
          </p>
          <label className="block font-mono-num text-[10px] text-[#787e87] mb-1">EPICENTER HUB</label>
          <select value={hub} onChange={(e) => { setHub(e.target.value); triggerTactile('shock') }}
            className="w-full rounded-lg border border-white/15 bg-[#0a0c10] px-3 py-2 text-xs font-mono-num text-[#f2f1ec] mb-4 focus:border-[#e5be67] outline-none">
            {hubs.map((h) => <option key={h} value={h}>{h} — {byIata[h]?.city || h}</option>)}
          </select>
          <label className="block font-mono-num text-[10px] text-[#787e87] mb-1.5">INJECTED DELAY</label>
          <div className="grid grid-cols-3 gap-2 mb-4">
            {([30, 60, 120] as const).map((s) => (
              <MagneticButton key={s} variant={severity === s ? 'alert' : 'default'} onClick={() => setSeverity(s)}>+{s}m</MagneticButton>
            ))}
          </div>
          <label className="block font-mono-num text-[10px] text-[#787e87] mb-1.5">HORIZON</label>
          <div className="grid grid-cols-3 gap-2">
            {(['h+1h', 'h+3h', 'h+6h'] as const).map((hz) => (
              <MagneticButton key={hz} variant={horizon === hz ? 'active' : 'default'} onClick={() => setHorizon(hz)}>{hz.replace('h+', '+')}</MagneticButton>
            ))}
          </div>
        </TactileCard>

        <TactileCard className="p-5 flex-1">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-[#e5be67]" />
            <h3 className="font-display text-sm font-bold">Downstream Cascade ({horizon.replace('h+', '+')})</h3>
          </div>
          <div className="flex flex-col gap-2">
            {downstream.map((r, i) => {
              const w = Math.min(100, Math.max(5, (r.delta_delay_min / Math.max(downstream[0]?.delta_delay_min || 1, 1)) * 100))
              return (
                <div key={r.iata} className="bg-black/30 border border-white/8 rounded-lg px-3 py-2">
                  <div className="flex justify-between font-mono-num text-[11px] mb-1">
                    <span className="text-[#f2f1ec]">{String(i + 1).padStart(2, '0')} {r.iata} <span className="text-[#787e87] font-sans">{byIata[r.iata]?.city?.split(',')[0]}</span></span>
                    <span className="text-[#e5be67]">+{r.delta_delay_min.toFixed(1)}m · +{r.delta_del15_pct.toFixed(1)}%</span>
                  </div>
                  <div className="h-[3px] w-full bg-white/10 rounded-full overflow-hidden">
                    <div className="h-full rounded-full" style={{ width: `${w}%`, background: r.delta_delay_min >= 5 ? '#ff5722' : '#e5be67' }} />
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
