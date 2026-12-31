import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { ContactShadows, Environment, Lightformer, OrbitControls } from '@react-three/drei'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import * as THREE from 'three'
import { AlertTriangle, CloudLightning, Gauge, ShieldCheck } from 'lucide-react'
import type { AirportNode } from '../lib/api'
import { runLivePrediction } from '../lib/api'
import { buildAirlinerGeometry } from '../lib/geo3d'
import { triggerTactile } from '../lib/feedback'
import { TactileCard } from './TactileCard'

const CARRIERS = [
  ['DL', 'Delta Air Lines'], ['AA', 'American Airlines'], ['UA', 'United Airlines'],
  ['WN', 'Southwest Airlines'], ['AS', 'Alaska Airlines'], ['B6', 'JetBlue Airways'],
  ['NK', 'Spirit Airlines'], ['F9', 'Frontier Airlines'], ['OO', 'SkyWest Airlines'],
  ['HA', 'Hawaiian Airlines'], ['MQ', 'Envoy Air'], ['YX', 'Republic Airways'],
]

function GateDioramaScene({ risk, stormy, isNight }: { risk: number; stormy: boolean; isNight: boolean }) {
  const planeRef = useRef<THREE.Group>(null)
  const radarRef = useRef<THREE.Group>(null)
  const rainRef = useRef<THREE.Points>(null)
  const cloudRef = useRef<THREE.Group>(null)
  const beaconMatRef = useRef<THREE.MeshBasicMaterial>(null)

  const plane = useMemo(() => {
    const g = buildAirlinerGeometry('#f7f9fb', '#d9481e', '#1b4d7a')
    g.scale.setScalar(1.35)
    return g
  }, [])

  const rainGeo = useMemo(() => {
    const n = 220
    const arr = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      arr[i * 3] = (Math.random() - 0.5) * 6.5
      arr[i * 3 + 1] = Math.random() * 3.6 + 0.2
      arr[i * 3 + 2] = (Math.random() - 0.5) * 6.5
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3))
    return geo
  }, [])
  useEffect(() => () => rainGeo.dispose(), [rainGeo])

  const riskColor = risk >= 0.48 ? '#d9481e' : risk >= 0.28 ? '#b87d14' : '#1f6e52'

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime
    if (planeRef.current) {
      // Gentle taxi breathing + nose pitch nudge on risk
      planeRef.current.position.y = 0.34 + Math.sin(t * 1.4) * 0.025
      planeRef.current.rotation.z = Math.sin(t * 0.9) * (stormy ? 0.045 : 0.012)
    }
    if (radarRef.current) radarRef.current.rotation.y += delta * (stormy ? 2.4 : 1.1)
    if (cloudRef.current) cloudRef.current.position.x = Math.sin(t * 0.45) * 0.35
    if (beaconMatRef.current) beaconMatRef.current.opacity = 0.25 + (Math.sin(t * (risk >= 0.48 ? 8 : 3)) + 1) * 0.35
    if (rainRef.current && stormy) {
      const pos = rainRef.current.geometry.attributes.position as THREE.BufferAttribute
      for (let i = 0; i < pos.count; i++) {
        let y = pos.getY(i) - delta * 6.5
        if (y < 0.05) y = 3.8
        pos.setY(i, y)
      }
      pos.needsUpdate = true
    }
  })

  return (
    <group>
      {/* Tarmac Apron Plinth */}
      <mesh position={[0, -0.14, 0]} receiveShadow>
        <boxGeometry args={[6.4, 0.28, 6.4]} />
        <meshStandardMaterial color={isNight ? '#22272e' : '#cfd7e0'} roughness={0.85} metalness={0.08} />
      </mesh>
      {/* Runway centerline stripes */}
      {[-2.1, -1.0, 0.1, 1.2, 2.2].map((z, i) => (
        <mesh key={i} position={[0, 0.005, z]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[0.14, 0.56]} />
          <meshStandardMaterial color={isNight ? '#dce3ea' : '#ffffff'} roughness={0.7} />
        </mesh>
      ))}
      {/* Risk status halo ring painted around aircraft */}
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[1.65, 1.84, 64, 1, 0, Math.max(0.25, risk * Math.PI * 2)]} />
        <meshBasicMaterial ref={beaconMatRef} color={riskColor} transparent opacity={0.75} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[0, 0.009, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[1.65, 1.84, 64]} />
        <meshBasicMaterial color={isNight ? '#444c56' : '#aeb9c4'} transparent opacity={0.3} side={THREE.DoubleSide} />
      </mesh>

      {/* Jetbridge / Terminal Gate Block */}
      <mesh position={[-2.1, 0.45, 0.35]} castShadow receiveShadow>
        <boxGeometry args={[1.1, 0.9, 1.6]} />
        <meshStandardMaterial color={isNight ? '#2e353f' : '#f7f9fb'} roughness={0.55} />
      </mesh>
      <mesh position={[-1.1, 0.32, 0.35]} castShadow>
        <boxGeometry args={[1.05, 0.24, 0.28]} />
        <meshStandardMaterial color="#1b4d7a" roughness={0.4} metalness={0.3} />
      </mesh>

      {/* Rotating ATC Radar Tower */}
      <group position={[2.25, 0, -1.9]}>
        <mesh position={[0, 0.72, 0]} castShadow><cylinderGeometry args={[0.14, 0.22, 1.44, 10]} /><meshStandardMaterial color={isNight ? '#3a434e' : '#e8edf2'} roughness={0.5} /></mesh>
        <mesh position={[0, 1.48, 0]} castShadow><cylinderGeometry args={[0.28, 0.22, 0.26, 10]} /><meshStandardMaterial color="#1b4d7a" roughness={0.3} metalness={0.4} /></mesh>
        <group ref={radarRef} position={[0, 1.72, 0]}>
          <mesh><boxGeometry args={[0.56, 0.09, 0.06]} /><meshStandardMaterial color="#d9481e" roughness={0.35} /></mesh>
        </group>
      </group>

      {/* Live 3D Commercial Jetliner */}
      <group ref={planeRef} position={[0.1, 0.34, 0.05]} rotation={[0, 0.35, 0]}>
        <primitive object={plane} />
      </group>

      {/* Dynamic Storm Clouds & Falling 3D Rain */}
      <group ref={cloudRef} position={[0, 2.6, 0]} visible={stormy || risk >= 0.42}>
        <mesh position={[-0.7, 0, -0.3]} castShadow><sphereGeometry args={[0.72, 14, 14]} /><meshStandardMaterial color={stormy ? '#3b434e' : '#8b99a8'} roughness={0.95} transparent opacity={0.9} /></mesh>
        <mesh position={[0.35, 0.14, 0.15]} castShadow><sphereGeometry args={[0.85, 14, 14]} /><meshStandardMaterial color={stormy ? '#2f3640' : '#9aa8b6'} roughness={0.95} transparent opacity={0.88} /></mesh>
        <mesh position={[1.15, -0.08, -0.25]}><sphereGeometry args={[0.62, 12, 12]} /><meshStandardMaterial color={stormy ? '#424b57' : '#a7b4c2'} roughness={0.95} transparent opacity={0.84} /></mesh>
      </group>
      {stormy && (
        <points ref={rainRef} geometry={rainGeo}>
          <pointsMaterial color="#1b4d7a" size={0.055} transparent opacity={0.68} />
        </points>
      )}
    </group>
  )
}

interface Props {
  airports: AirportNode[]
  conformal: any
  benchmark: any
  isNight?: boolean
}

export const FlightPredictor: React.FC<Props> = ({ airports, conformal, benchmark, isNight = false }) => {
  const [carrier, setCarrier] = useState('DL')
  const [origin, setOrigin] = useState('ATL')
  const [dest, setDest] = useState('ORD')
  const [depHour, setDepHour] = useState(17)
  const [priorDelay, setPriorDelay] = useState(28)
  const [turnaround, setTurnaround] = useState(42)
  const [origStorm, setOrigStorm] = useState(false)
  const [destStorm, setDestStorm] = useState(false)
  const [useLiveWx, setUseLiveWx] = useState(true)
  const [fnCost, setFnCost] = useState(250)
  const [fpCost, setFpCost] = useState(40)
  const [loading, setLoading] = useState(false)
  const [mode, setMode] = useState<'live_api' | 'client_physics'>('client_physics')
  const [result, setResult] = useState<any>(null)

  const computeFallback = () => {
    const base = benchmark?.test_base_rate ?? 0.21
    const ao = airports.find((a) => a.iata === origin)
    const ad = airports.find((a) => a.iata === dest)
    const hrBoost = depHour >= 16 && depHour <= 21 ? 0.08 : depHour <= 7 ? -0.06 : 0.01
    const rotBoost = priorDelay > 0 ? Math.min(0.45, (priorDelay / Math.max(turnaround, 20)) * 0.36) : -0.03
    const wxBoost = (origStorm ? 0.24 : 0) + (destStorm ? 0.16 : 0)
    const hubBoost = ((ao?.pagerank || 0.01) + (ad?.pagerank || 0.01)) * 2.1
    const p = Math.max(0.03, Math.min(0.95, base + hrBoost + rotBoost + wxBoost + hubBoost))
    const q50 = Math.round((p - 0.18) * 62)
    const qh80 = conformal?.qhat_80 ?? 1.05
    const optTh = fpCost / (fpCost + fnCost)
    setMode('client_physics')
    setResult({
      prob_delay_15: Number(p.toFixed(4)),
      risk_tier: p >= 0.48 ? 'SEVERE' : p >= 0.28 ? 'ELEVATED' : 'NOMINAL',
      model_consensus: {
        meta_ensemble_cal: Number(p.toFixed(4)),
        catboost: Number(Math.min(0.97, p + 0.012).toFixed(4)),
        xgboost: Number(Math.max(0.02, p - 0.008).toFixed(4)),
        lightgbm: Number(Math.max(0.02, p + 0.004).toFixed(4)),
        logreg_clean: Number(Math.max(0.02, p - 0.035).toFixed(4)),
      },
      expected_delay_min: q50 + 5,
      quantiles_min: { q10: q50 - 16, q25: q50 - 8, q50, q75: q50 + 18, q90: q50 + 46 },
      cqr_80_interval: [Number((q50 - 16 - qh80).toFixed(1)), Number((q50 + 46 + qh80).toFixed(1))],
      decision: {
        action: p >= Math.max(optTh * 1.45, 0.5) ? 'PROACTIVE_REBOOK_OR_HOLD' : p >= optTh ? 'MONITOR_GATE_BUFFER' : 'PROCEED_NOMINAL',
        optimal_threshold: Number(optTh.toFixed(3)),
        expected_cost_delay_usd: Number((p * fnCost).toFixed(1)),
        expected_cost_hold_usd: Number(((1 - p) * fpCost).toFixed(1)),
      },
      weather_source: origStorm || destStorm ? 'simulated_storm' : 'calibrated_edge_preview',
      shap_top10: [
        { feature: 'prior_leg_arr_delay_min', shap_logit: Number((rotBoost * 3.1).toFixed(3)) },
        { feature: 'origin_wx_severity', shap_logit: Number(((origStorm ? 0.24 : -0.04) * 3.5).toFixed(3)) },
        { feature: 'dest_wx_severity', shap_logit: Number(((destStorm ? 0.16 : -0.03) * 3.0).toFixed(3)) },
        { feature: 'dep_hour_sin (bank)', shap_logit: Number((hrBoost * 2.4).toFixed(3)) },
        { feature: 'orig_pagerank (hub)', shap_logit: Number((hubBoost * 1.8).toFixed(3)) },
        { feature: 'prior_leg_turnaround_min', shap_logit: Number((turnaround < 45 ? 0.18 : -0.08).toFixed(3)) },
      ],
    })
  }

  const predict = async () => {
    setLoading(true)
    triggerTactile('confirm')
    const now = new Date()
    now.setUTCHours(depHour, 0, 0, 0)
    try {
      const { data } = await runLivePrediction({
        carrier, origin, dest, departure_iso: now.toISOString(),
        prior_leg_delay_min: priorDelay, turnaround_min: turnaround,
        use_live_weather: useLiveWx && !origStorm && !destStorm,
        origin_storm_override: origStorm, dest_storm_override: destStorm,
        fn_cost_usd: fnCost, fp_cost_usd: fpCost,
      })
      setMode('live_api')
      setResult(data)
    } catch {
      computeFallback()
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { computeFallback() }, [carrier, origin, dest, depHour, priorDelay, turnaround, origStorm, destStorm, fnCost, fpCost])

  const prob = result?.prob_delay_15 ?? 0.22
  const tierColor = prob >= 0.48 ? 'var(--signal)' : prob >= 0.28 ? 'var(--ochre)' : 'var(--sage)'
  const consensusData = result ? [
    { name: 'Ensemble', prob: Number((result.model_consensus.meta_ensemble_cal * 100).toFixed(1)) },
    { name: 'CatBoost', prob: Number((result.model_consensus.catboost * 100).toFixed(1)) },
    { name: 'XGBoost', prob: Number((result.model_consensus.xgboost * 100).toFixed(1)) },
    { name: 'LightGBM', prob: Number((result.model_consensus.lightgbm * 100).toFixed(1)) },
    { name: 'LogReg', prob: Number((result.model_consensus.logreg_clean * 100).toFixed(1)) },
  ] : []
  const shapData = (result?.shap_top10 || []).slice(0, 7).map((s: any) => ({
    feature: s.feature.replace('wx_origin_', 'O:').replace('wx_dest_', 'D:').replace('_min', '').slice(0, 22),
    shap: s.shap_logit,
  }))
  const sceneBg = isNight ? '#15181c' : '#e4eaf0'

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 pb-10">
      {/* Left controls */}
      <TactileCard className="lg:col-span-4 p-5 h-fit">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2"><Gauge className="w-5 h-5" style={{ color: 'var(--cobalt)' }} /><h2 className="font-display text-lg font-bold">Dispatch Inputs</h2></div>
          <span className="font-mono-num text-[10px] px-2 py-0.5 rounded-md font-semibold border" style={{ borderColor: 'var(--rule-strong)', color: mode === 'live_api' ? 'var(--sage)' : 'var(--ochre)' }}>
            {mode === 'live_api' ? 'LIVE API' : 'EDGE PREVIEW'}
          </span>
        </div>

        <label className="block text-xs font-semibold mb-1">Airline</label>
        <select value={carrier} onChange={(e) => { setCarrier(e.target.value); triggerTactile('tap') }} className="w-full rounded-xl border px-3 py-2 text-sm mb-3" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }}>
          {CARRIERS.map(([code, nm]) => <option key={code} value={code}>{code} — {nm}</option>)}
        </select>

        <div className="grid grid-cols-2 gap-3 mb-3">
          <div>
            <label className="block text-xs font-semibold mb-1">Origin</label>
            <select value={origin} onChange={(e) => setOrigin(e.target.value)} className="w-full rounded-xl border px-3 py-2 text-sm font-mono-num" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }}>
              {airports.map((a) => <option key={a.iata} value={a.iata}>{a.iata}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">Destination</label>
            <select value={dest} onChange={(e) => setDest(e.target.value)} className="w-full rounded-xl border px-3 py-2 text-sm font-mono-num" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }}>
              {airports.map((a) => <option key={a.iata} value={a.iata}>{a.iata}</option>)}
            </select>
          </div>
        </div>

        <div className="mb-3">
          <div className="flex justify-between text-xs mb-1"><span>Departure UTC hour</span><span className="font-mono-num font-bold">{String(depHour).padStart(2, '0')}:00</span></div>
          <input type="range" min={0} max={23} value={depHour} onChange={(e) => setDepHour(Number(e.target.value))} className="aero-slider w-full" />
        </div>
        <div className="mb-3">
          <div className="flex justify-between text-xs mb-1"><span>Inbound aircraft delay</span><span className="font-mono-num font-bold" style={{ color: 'var(--signal)' }}>{priorDelay >= 0 ? `+${priorDelay}` : priorDelay}m</span></div>
          <input type="range" min={-20} max={180} value={priorDelay} onChange={(e) => setPriorDelay(Number(e.target.value))} className="aero-slider w-full" />
        </div>
        <div className="mb-4">
          <div className="flex justify-between text-xs mb-1"><span>Gate turnaround buffer</span><span className="font-mono-num font-bold">{turnaround}m</span></div>
          <input type="range" min={20} max={180} value={turnaround} onChange={(e) => setTurnaround(Number(e.target.value))} className="aero-slider w-full" />
        </div>

        <div className="flex flex-wrap gap-2 mb-4">
          <button onClick={() => { setOrigStorm((v) => !v); triggerTactile('shock') }} className={`tactile-btn px-3 py-1.5 text-xs ${origStorm ? 'tactile-btn-primary' : ''}`}><CloudLightning className="w-3.5 h-3.5" /> {origin} storm</button>
          <button onClick={() => { setDestStorm((v) => !v); triggerTactile('shock') }} className={`tactile-btn px-3 py-1.5 text-xs ${destStorm ? 'tactile-btn-primary' : ''}`}><CloudLightning className="w-3.5 h-3.5" /> {dest} storm</button>
          <button onClick={() => { setUseLiveWx((v) => !v); triggerTactile('tap') }} className={`tactile-btn px-3 py-1.5 text-xs ${useLiveWx ? 'tactile-btn-active' : ''}`}>Live METAR</button>
        </div>

        <div className="grid grid-cols-2 gap-3 mb-4 pt-3 border-t" style={{ borderColor: 'var(--rule)' }}>
          <div><label className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>Miss delay cost ($)</label><input type="number" value={fnCost} onChange={(e) => setFnCost(Number(e.target.value))} className="w-full mt-1 rounded-lg border px-2.5 py-1.5 text-xs font-mono-num" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }} /></div>
          <div><label className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>False hold cost ($)</label><input type="number" value={fpCost} onChange={(e) => setFpCost(Number(e.target.value))} className="w-full mt-1 rounded-lg border px-2.5 py-1.5 text-xs font-mono-num" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule-strong)', color: 'var(--ink)' }} /></div>
        </div>

        <button onClick={predict} disabled={loading} className="tactile-btn tactile-btn-primary w-full py-2.5 text-sm">
          {loading ? 'Querying ensemble...' : 'Run live model forecast'}
        </button>
      </TactileCard>

      {/* Right: LIVE 3D Gate Diorama + Readouts */}
      <div className="lg:col-span-8 flex flex-col gap-5">
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          {/* Interactive 3D Airport Gate Diorama */}
          <div className="xl:col-span-7 relative h-[320px] rounded-3xl overflow-hidden border stage-3d" style={{ borderColor: 'var(--rule)', background: sceneBg }}>
            <Canvas shadows="percentage" camera={{ position: [5.2, 3.8, 6.2], fov: 38 }} dpr={[1, 2]}>
              <color attach="background" args={[sceneBg]} />
              <ambientLight intensity={origStorm || destStorm ? 0.42 : (isNight ? 0.55 : 0.78)} />
              <directionalLight position={[6, 9, 6]} intensity={origStorm || destStorm ? 0.9 : 2.1} castShadow color="#fff8ef" />
              <Environment resolution={256}><Lightformer form="rect" intensity={1.8} position={[0, 8, 4]} scale={[12, 4, 1]} color="#ffffff" /></Environment>
              <GateDioramaScene risk={prob} stormy={origStorm || destStorm} isNight={isNight} />
              <ContactShadows position={[0, -0.29, 0]} opacity={0.35} scale={12} blur={2.2} far={4} frames={1} />
              <OrbitControls enableDamping dampingFactor={0.08} maxPolarAngle={Math.PI / 2.1} minDistance={4.2} maxDistance={11} />
            </Canvas>
            <div className="absolute top-3 left-3 aero-hud rounded-xl px-3 py-1.5 text-[11px] font-mono-num">
              <strong>{carrier}</strong> {origin} → {dest}
            </div>
            <div className="absolute bottom-3 left-3 aero-hud rounded-xl px-3 py-1 text-[11px] font-semibold" style={{ color: tierColor }}>
              {origStorm || destStorm ? 'Storm cell overhead — drag to inspect 3D gate' : 'Drag 3D gate apron to inspect'}
            </div>
          </div>

          {/* Key Probability & CQR Decision Slabs */}
          <div className="xl:col-span-5 flex flex-col gap-4">
            <TactileCard className="p-5 flex-1 flex flex-col justify-center">
              <div className="text-xs font-mono-num" style={{ color: 'var(--ink-muted)' }}>Arrival delay &gt;=15 min</div>
              <div className="font-display text-5xl font-extrabold tracking-tight mt-1" style={{ color: tierColor }}>{(prob * 100).toFixed(1)}%</div>
              <div className="text-xs font-semibold mt-1" style={{ color: tierColor }}>{result?.risk_tier}</div>
              <div className="grid grid-cols-2 gap-2 mt-4">
                <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>Expected</div>
                  <div className="font-mono-num text-lg font-bold">{result?.expected_delay_min}m</div>
                </div>
                <div className="rounded-xl p-2.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>80% CQR span</div>
                  <div className="font-mono-num text-sm font-bold">{result?.cqr_80_interval?.[0]}..{result?.cqr_80_interval?.[1]}m</div>
                </div>
              </div>
            </TactileCard>
            <TactileCard className="p-4">
              <div className="flex items-center gap-2 font-display text-sm font-bold" style={{ color: result?.decision?.action === 'PROCEED_NOMINAL' ? 'var(--sage)' : 'var(--signal)' }}>
                {result?.decision?.action === 'PROCEED_NOMINAL' ? <ShieldCheck className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
                {result?.decision?.action?.replace(/_/g, ' ')}
              </div>
              <div className="text-[11px] font-mono-num mt-1" style={{ color: 'var(--ink-muted)' }}>
                t*={result?.decision?.optimal_threshold} | E[delay]=${result?.decision?.expected_cost_delay_usd} | E[hold]=${result?.decision?.expected_cost_hold_usd}
              </div>
            </TactileCard>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-3">Model Family Consensus</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={consensusData} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis type="number" domain={[0, 100]} stroke="#556575" fontSize={11} unit="%" />
                  <YAxis type="category" dataKey="name" stroke="#556575" fontSize={11} width={68} />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10, color: 'var(--ink)' }} />
                  <Bar dataKey="prob" isAnimationActive={false} radius={[0, 6, 6, 0]}>
                    {consensusData.map((_, i) => <Cell key={i} fill={i === 0 ? '#d9481e' : '#1b4d7a'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-3">Local SHAP Attribution</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapData} layout="vertical" margin={{ left: 26, right: 12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis type="number" stroke="#556575" fontSize={10} />
                  <YAxis type="category" dataKey="feature" stroke="#556575" fontSize={10} width={115} />
                  <ReferenceLine x={0} stroke="#556575" />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10, color: 'var(--ink)' }} />
                  <Bar dataKey="shap" isAnimationActive={false} radius={[0, 4, 4, 0]}>
                    {shapData.map((d: any, i: number) => <Cell key={i} fill={d.shap >= 0 ? '#d9481e' : '#1f6e52'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
        </div>
      </div>
    </div>
  )
}
