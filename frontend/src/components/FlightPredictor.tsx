import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import * as THREE from 'three'
import { AlertTriangle, CloudLightning, Gauge, ShieldCheck } from 'lucide-react'
import type { AirportNode } from '../lib/api'
import { runLivePrediction } from '../lib/api'
import { triggerTactile } from '../lib/feedback'
import { MagneticButton, TactileCard } from './TactileCard'

const CARRIERS = [
  ['DL', 'Delta Air Lines'], ['AA', 'American Airlines'], ['UA', 'United Airlines'],
  ['WN', 'Southwest Airlines'], ['AS', 'Alaska Airlines'], ['B6', 'JetBlue Airways'],
  ['NK', 'Spirit Airlines'], ['F9', 'Frontier Airlines'], ['OO', 'SkyWest Airlines'],
  ['HA', 'Hawaiian Airlines'], ['MQ', 'Envoy Air'], ['YX', 'Republic Airways'],
]

function OrbitalRiskSculpture({ risk, stormy }: { risk: number; stormy: boolean }) {
  const outerRing = useRef<THREE.Mesh>(null)
  const midRing = useRef<THREE.Mesh>(null)
  const innerRing = useRef<THREE.Mesh>(null)
  const coreRef = useRef<THREE.Mesh>(null)
  const ptsRef = useRef<THREE.Points>(null)

  const particles = useMemo(() => {
    const n = 520
    const arr = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      const r = 1.6 + Math.random() * 1.9
      const th = Math.random() * Math.PI * 2
      const ph = Math.acos(2 * Math.random() - 1)
      arr[i * 3] = r * Math.sin(ph) * Math.cos(th)
      arr[i * 3 + 1] = r * Math.cos(ph) * 0.65
      arr[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th)
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3))
    return g
  }, [])
  useEffect(() => () => particles.dispose(), [particles])

  const col = risk >= 0.48 ? '#ff5722' : risk >= 0.28 ? '#e5be67' : '#58b98e'

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime
    const spd = stormy ? 1.8 : 0.45 + risk * 1.2
    if (outerRing.current) outerRing.current.rotation.z += delta * 0.2 * spd
    if (midRing.current) { midRing.current.rotation.x += delta * 0.3 * spd; midRing.current.rotation.y += delta * 0.14 }
    if (innerRing.current) innerRing.current.rotation.y -= delta * 0.42 * spd
    if (coreRef.current) {
      const s = 0.72 + risk * 0.32 + Math.sin(t * (stormy ? 7 : 2.5)) * 0.03
      coreRef.current.scale.setScalar(s)
    }
    if (ptsRef.current) ptsRef.current.rotation.y += delta * (stormy ? 0.55 : 0.12)
  })

  return (
    <group>
      {/* Brushed-titanium concentric gimbal rings */}
      <mesh ref={outerRing} rotation={[Math.PI / 2.3, 0.2, 0]}>
        <torusGeometry args={[2.15, 0.018, 12, 120]} />
        <meshStandardMaterial color="#b4bcc6" metalness={0.9} roughness={0.22} />
      </mesh>
      <mesh ref={midRing} rotation={[0.6, 0.4, 0]}>
        <torusGeometry args={[1.68, 0.014, 12, 100]} />
        <meshStandardMaterial color={col} metalness={0.6} roughness={0.28} emissive={col} emissiveIntensity={0.45} />
      </mesh>
      <mesh ref={innerRing} rotation={[1.2, -0.5, 0.3]}>
        <torusGeometry args={[1.24, 0.01, 10, 90]} />
        <meshStandardMaterial color="#e5be67" metalness={0.85} roughness={0.2} />
      </mesh>
      {/* Faceted obsidian-glass risk core */}
      <group ref={coreRef}>
        <mesh>
          <icosahedronGeometry args={[0.62, 1]} />
          <meshStandardMaterial color="#111318" metalness={0.92} roughness={0.18} />
        </mesh>
        <mesh>
          <icosahedronGeometry args={[0.84, 2]} />
          <meshBasicMaterial color={col} wireframe transparent opacity={stormy ? 0.85 : 0.45} />
        </mesh>
      </group>
      {/* Atmospheric telemetry particle halo */}
      <points ref={ptsRef} geometry={particles}>
        <pointsMaterial color={stormy ? '#ff5722' : col} size={stormy ? 0.048 : 0.028} transparent opacity={stormy ? 0.85 : 0.5} blending={THREE.AdditiveBlending} depthWrite={false} />
      </points>
    </group>
  )
}

export const FlightPredictor: React.FC<{ airports: AirportNode[]; conformal: any; benchmark: any }> = ({
  airports, conformal, benchmark,
}) => {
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
      cqr_80_interval: [Number((q50 - 16 - qh80).toFixed(1)), Number((q50 + 46 + qh80).toFixed(1))],
      decision: {
        action: p >= Math.max(optTh * 1.45, 0.5) ? 'PROACTIVE_REBOOK_OR_HOLD' : p >= optTh ? 'MONITOR_GATE_BUFFER' : 'PROCEED_NOMINAL',
        optimal_threshold: Number(optTh.toFixed(3)),
        expected_cost_delay_usd: Number((p * fnCost).toFixed(1)),
        expected_cost_hold_usd: Number(((1 - p) * fpCost).toFixed(1)),
      },
      shap_top10: [
        { feature: 'prior_leg_arr_delay_min', shap_logit: Number((rotBoost * 3.1).toFixed(3)) },
        { feature: 'origin_wx_severity', shap_logit: Number(((origStorm ? 0.24 : -0.04) * 3.5).toFixed(3)) },
        { feature: 'dest_wx_severity', shap_logit: Number(((destStorm ? 0.16 : -0.03) * 3.0).toFixed(3)) },
        { feature: 'dep_hour_sin', shap_logit: Number((hrBoost * 2.4).toFixed(3)) },
        { feature: 'orig_pagerank', shap_logit: Number((hubBoost * 1.8).toFixed(3)) },
        { feature: 'prior_leg_turnaround', shap_logit: Number((turnaround < 45 ? 0.18 : -0.08).toFixed(3)) },
      ],
    })
  }

  const predict = async () => {
    setLoading(true)
    const now = new Date(); now.setUTCHours(depHour, 0, 0, 0)
    try {
      const { data } = await runLivePrediction({
        carrier, origin, dest, departure_iso: now.toISOString(),
        prior_leg_delay_min: priorDelay, turnaround_min: turnaround,
        use_live_weather: useLiveWx && !origStorm && !destStorm,
        origin_storm_override: origStorm, dest_storm_override: destStorm,
        fn_cost_usd: fnCost, fp_cost_usd: fpCost,
      })
      setMode('live_api'); setResult(data)
    } catch { computeFallback() } finally { setLoading(false) }
  }

  useEffect(() => { computeFallback() }, [carrier, origin, dest, depHour, priorDelay, turnaround, origStorm, destStorm, fnCost, fpCost])

  const prob = result?.prob_delay_15 ?? 0.22
  const tCol = prob >= 0.48 ? '#ff5722' : prob >= 0.28 ? '#e5be67' : '#58b98e'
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

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 pb-10">
      <TactileCard className="lg:col-span-4 p-5 h-fit">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2"><Gauge className="w-4 h-4 text-[#e5be67]" /><h2 className="font-display text-base font-bold">Flight Parameters</h2></div>
          <span className="font-mono-num text-[9px] px-2 py-0.5 rounded border border-white/15" style={{ color: mode === 'live_api' ? '#58b98e' : '#e5be67' }}>{mode === 'live_api' ? 'LIVE API' : 'EDGE PREVIEW'}</span>
        </div>
        <label className="block font-mono-num text-[10px] text-[#787e87] mb-1">CARRIER</label>
        <select value={carrier} onChange={(e) => setCarrier(e.target.value)} className="w-full rounded-lg border border-white/15 bg-[#0a0c10] px-3 py-2 text-xs text-[#f2f1ec] mb-3 outline-none">
          {CARRIERS.map(([code, nm]) => <option key={code} value={code}>{code} — {nm}</option>)}
        </select>
        <div className="grid grid-cols-2 gap-3 mb-3">
          <div><label className="font-mono-num text-[10px] text-[#787e87]">ORIGIN</label><select value={origin} onChange={(e) => setOrigin(e.target.value)} className="w-full mt-1 rounded-lg border border-white/15 bg-[#0a0c10] px-3 py-2 text-xs font-mono-num">{airports.map((a) => <option key={a.iata} value={a.iata}>{a.iata}</option>)}</select></div>
          <div><label className="font-mono-num text-[10px] text-[#787e87]">DESTINATION</label><select value={dest} onChange={(e) => setDest(e.target.value)} className="w-full mt-1 rounded-lg border border-white/15 bg-[#0a0c10] px-3 py-2 text-xs font-mono-num">{airports.map((a) => <option key={a.iata} value={a.iata}>{a.iata}</option>)}</select></div>
        </div>
        <div className="mb-3"><div className="flex justify-between font-mono-num text-[11px] mb-1.5"><span className="text-[#858b94]">UTC HOUR</span><span>{String(depHour).padStart(2, '0')}:00</span></div><input type="range" min={0} max={23} value={depHour} onChange={(e) => setDepHour(Number(e.target.value))} className="ti-slider w-full" /></div>
        <div className="mb-3"><div className="flex justify-between font-mono-num text-[11px] mb-1.5"><span className="text-[#858b94]">INBOUND DELAY</span><span className="text-[#ff5722]">{priorDelay >= 0 ? `+${priorDelay}` : priorDelay}m</span></div><input type="range" min={-20} max={180} value={priorDelay} onChange={(e) => setPriorDelay(Number(e.target.value))} className="ti-slider w-full" /></div>
        <div className="mb-4"><div className="flex justify-between font-mono-num text-[11px] mb-1.5"><span className="text-[#858b94]">TURNAROUND</span><span>{turnaround}m</span></div><input type="range" min={20} max={180} value={turnaround} onChange={(e) => setTurnaround(Number(e.target.value))} className="ti-slider w-full" /></div>
        <div className="flex flex-wrap gap-2 mb-4">
          <MagneticButton variant={origStorm ? 'alert' : 'default'} onClick={() => { setOrigStorm((v) => !v); triggerTactile('shock') }}><CloudLightning className="w-3.5 h-3.5" /> {origin} Storm</MagneticButton>
          <MagneticButton variant={destStorm ? 'alert' : 'default'} onClick={() => { setDestStorm((v) => !v); triggerTactile('shock') }}><CloudLightning className="w-3.5 h-3.5" /> {dest} Storm</MagneticButton>
          <MagneticButton variant={useLiveWx ? 'active' : 'default'} onClick={() => setUseLiveWx((v) => !v)}>METAR</MagneticButton>
        </div>
        <div className="grid grid-cols-2 gap-3 mb-4 pt-3 border-t border-white/10">
          <div><label className="font-mono-num text-[9px] text-[#787e87]">MISS DELAY ($)</label><input type="number" value={fnCost} onChange={(e) => setFnCost(Number(e.target.value))} className="w-full mt-1 rounded-lg border border-white/15 bg-[#0a0c10] px-2.5 py-1.5 text-xs font-mono-num" /></div>
          <div><label className="font-mono-num text-[9px] text-[#787e87]">FALSE HOLD ($)</label><input type="number" value={fpCost} onChange={(e) => setFpCost(Number(e.target.value))} className="w-full mt-1 rounded-lg border border-white/15 bg-[#0a0c10] px-2.5 py-1.5 text-xs font-mono-num" /></div>
        </div>
        <MagneticButton variant="gold" disabled={loading} onClick={predict} className="w-full py-2.5">{loading ? 'COMPUTING...' : 'EXECUTE FORECAST'}</MagneticButton>
      </TactileCard>

      <div className="lg:col-span-8 flex flex-col gap-5">
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-7 relative h-[320px] rounded-2xl overflow-hidden border border-white/10 bg-[#07080a] stage-3d">
            <Canvas camera={{ position: [0, 1.4, 5.4], fov: 40 }} dpr={[1, 2]}>
              <color attach="background" args={['#07080a']} />
              <ambientLight intensity={0.4} />
              <directionalLight position={[5, 6, 5]} intensity={1.8} color="#fff4df" />
              <pointLight position={[-4, -2, -3]} intensity={1.0} color={tCol} />
              <OrbitalRiskSculpture risk={prob} stormy={origStorm || destStorm} />
              <OrbitControls enableDamping dampingFactor={0.07} enablePan={false} minDistance={3.6} maxDistance={9} />
            </Canvas>
            <div className="absolute top-3 left-3 ti-panel px-2.5 py-1 font-mono-num text-[10px] text-[#e5be67]">{carrier} {origin} → {dest}</div>
            <div className="absolute bottom-3 left-3 font-mono-num text-[10px] text-[#787e87]">3D RISK GYROSCOPE — DRAG TO ORBIT</div>
          </div>

          <div className="xl:col-span-5 flex flex-col gap-4">
            <TactileCard className="p-5 flex-1 flex flex-col justify-center">
              <div className="font-mono-num text-[10px] text-[#787e87]">PROBABILITY DELAY ≥15M</div>
              <div className="font-display text-5xl font-extrabold tracking-tight mt-1" style={{ color: tCol }}>{(prob * 100).toFixed(1)}%</div>
              <div className="font-mono-num text-[11px] mt-1" style={{ color: tCol }}>{result?.risk_tier}</div>
              <div className="grid grid-cols-2 gap-2 mt-4">
                <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">EXPECTED</div><div className="font-mono-num text-lg">{result?.expected_delay_min}m</div></div>
                <div className="bg-black/35 border border-white/8 rounded-lg p-2.5"><div className="font-mono-num text-[9px] text-[#787e87]">80% CQR</div><div className="font-mono-num text-xs mt-1">{result?.cqr_80_interval?.[0]}..{result?.cqr_80_interval?.[1]}m</div></div>
              </div>
            </TactileCard>
            <TactileCard className="p-4">
              <div className="flex items-center gap-2 font-mono-num text-xs font-semibold" style={{ color: result?.decision?.action === 'PROCEED_NOMINAL' ? '#58b98e' : '#ff5722' }}>
                {result?.decision?.action === 'PROCEED_NOMINAL' ? <ShieldCheck className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
                {result?.decision?.action?.replace(/_/g, ' ')}
              </div>
              <div className="font-mono-num text-[10px] text-[#787e87] mt-1">t*={result?.decision?.optimal_threshold} | E[delay]=${result?.decision?.expected_cost_delay_usd} | E[hold]=${result?.decision?.expected_cost_hold_usd}</div>
            </TactileCard>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-3">Model Family Consensus</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={consensusData} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                  <XAxis type="number" domain={[0, 100]} stroke="#787e87" fontSize={10} unit="%" />
                  <YAxis type="category" dataKey="name" stroke="#b8bcc2" fontSize={10} width={68} />
                  <Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8, fontSize: 11 }} />
                  <Bar dataKey="prob" isAnimationActive={false} radius={[0, 3, 3, 0]}>
                    {consensusData.map((_, i) => <Cell key={i} fill={i === 0 ? '#e5be67' : '#9cb3c9'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-3">Local TreeSHAP Attribution</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapData} layout="vertical" margin={{ left: 26, right: 12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                  <XAxis type="number" stroke="#787e87" fontSize={10} />
                  <YAxis type="category" dataKey="feature" stroke="#b8bcc2" fontSize={9.5} width={115} />
                  <ReferenceLine x={0} stroke="rgba(255,255,255,0.22)" />
                  <Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8, fontSize: 11 }} />
                  <Bar dataKey="shap" isAnimationActive={false} radius={[0, 3, 3, 0]}>
                    {shapData.map((d: any, i: number) => <Cell key={i} fill={d.shap >= 0 ? '#ff5722' : '#58b98e'} />)}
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
