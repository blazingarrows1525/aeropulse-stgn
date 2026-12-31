import React, { useMemo, useRef, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { Html, OrbitControls } from '@react-three/drei'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend,
  Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { AlertOctagon, Award, BrainCircuit, Database, ShieldAlert } from 'lucide-react'
import { triggerTactile } from '../lib/feedback'
import { MagneticButton, TactileCard } from './TactileCard'

function ModelArena3D({ leaderboard }: { leaderboard: any[] }) {
  const [active, setActive] = useState<any>(leaderboard[0] || null)
  const overlayRef = useRef<HTMLDivElement>(null)
  const bars = useMemo(() => leaderboard.filter((r) => r.id !== 'task_b_depdelay').slice(0, 14), [leaderboard])

  return (
    <div className="relative h-[340px] rounded-2xl overflow-hidden border border-white/10 bg-[#07080a] stage-3d">
      <Canvas camera={{ position: [0, 4.6, 13.0], fov: 36 }} dpr={[1, 2]}>
        <color attach="background" args={['#07080a']} />
        <ambientLight intensity={0.45} />
        <directionalLight position={[8, 12, 8]} intensity={1.8} color="#fff3dc" />
        <pointLight position={[-6, 4, 4]} intensity={0.9} color="#e5be67" />
        <gridHelper args={[18, 24, '#2b303a', '#171a20']} position={[0, 0, 0]} />
        {bars.map((b, i) => {
          const x = (i - (bars.length - 1) / 2) * 0.9
          const auc = b.roc_auc ?? 0.5
          const h = Math.max(0.25, (auc - 0.45) * 6.2)
          const isInvalid = b.horizon === 'INVALID'
          const isHero = i === 0
          const isSel = active?.id === b.id
          const col = isInvalid ? '#525866' : isHero ? '#e5be67' : isSel ? '#ff5722' : b.family?.includes('Deep') ? '#58b98e' : '#9cb3c9'
          return (
            <group key={b.id} position={[x, 0, 0]}>
              <mesh position={[0, h / 2, 0]} onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer' }} onPointerOut={() => { document.body.style.cursor = 'auto' }} onClick={(e) => { e.stopPropagation(); setActive(b); triggerTactile('tap') }}>
                <boxGeometry args={[0.56, h, 0.56]} />
                <meshStandardMaterial color={col} roughness={0.22} metalness={0.78} wireframe={isInvalid} transparent opacity={isInvalid ? 0.5 : 0.92} emissive={isHero || isSel ? col : '#000'} emissiveIntensity={isHero ? 0.25 : 0.12} />
              </mesh>
              {isSel && (
                <Html portal={overlayRef} position={[0, h + 0.42, 0]} center>
                  <div className="ti-panel px-2.5 py-1 font-mono-num text-[10px] text-[#e5be67] whitespace-nowrap">{b.name.split('(')[0].trim()} · {auc.toFixed(4)}</div>
                </Html>
              )}
            </group>
          )
        })}
        <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.1} minDistance={5} maxDistance={18} />
      </Canvas>
      <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
      <div className="absolute top-3 left-3 ti-panel px-3 py-1 font-mono-num text-[10px] text-[#b8bcc2]">3D MODEL MONOLITHS · GOLD = ENSEMBLE · WIREFRAME = INVALID LEAK</div>
      {active && <div className="absolute bottom-3 left-3 ti-panel px-3 py-1.5 font-mono-num text-[11px]"><span className="text-[#f2f1ec]">{active.name}</span><span className="ml-2 text-[#e5be67]">AUC {active.roc_auc?.toFixed(4)}</span>{active.pr_auc && <span className="ml-2 text-[#58b98e]">PR {active.pr_auc?.toFixed(4)}</span>}</div>}
    </div>
  )
}

function AdjacencyCity3D({ nodes, matrix }: { nodes: string[]; matrix: number[][] }) {
  const [cell, setCell] = useState<{ s: string; t: string; v: number } | null>(null)
  const dim = Math.min(16, nodes.length, matrix.length)
  return (
    <div className="relative h-[360px] rounded-2xl overflow-hidden border border-white/10 bg-[#07080a] stage-3d">
      <Canvas camera={{ position: [6.5, 6.2, 7.6], fov: 36 }} dpr={[1, 2]}>
        <color attach="background" args={['#07080a']} />
        <ambientLight intensity={0.45} /><directionalLight position={[8, 12, 6]} intensity={1.8} color="#fff4dc" />
        <gridHelper args={[dim * 0.44 + 0.6, dim, '#2b303a', '#16191f']} position={[0, 0, 0]} />
        {Array.from({ length: dim }).map((_, r) => Array.from({ length: dim }).map((_, c) => {
          const v = matrix[r]?.[c] || 0; const h = Math.max(0.04, Math.min(2.6, v * 28))
          const isSel = cell?.s === nodes[r] && cell?.t === nodes[c]
          const col = isSel ? '#ffffff' : v > 0.04 ? '#ff5722' : v > 0.022 ? '#e5be67' : '#3d4c5c'
          return (
            <mesh key={`${r}-${c}`} position={[(c - dim / 2 + 0.5) * 0.4, h / 2, (r - dim / 2 + 0.5) * 0.4]} onClick={(e) => { e.stopPropagation(); setCell({ s: nodes[r], t: nodes[c], v }); triggerTactile('tap') }}>
              <boxGeometry args={[0.32, h, 0.32]} /><meshStandardMaterial color={col} roughness={0.28} metalness={0.72} />
            </mesh>
          )
        }))}
        <OrbitControls enableDamping dampingFactor={0.07} maxPolarAngle={Math.PI / 2.08} minDistance={4.5} maxDistance={16} />
      </Canvas>
      <div className="absolute top-3 left-3 ti-panel px-3 py-1 font-mono-num text-[10px] text-[#b8bcc2]">LEARNED A_ADP MATRIX (16x16)</div>
      {cell && <div className="absolute bottom-3 left-3 ti-panel px-3 py-1 font-mono-num text-xs">{cell.s} → {cell.t}: <span className="text-[#e5be67]">{cell.v.toFixed(4)}</span></div>}
    </div>
  )
}

export const ResearchLab: React.FC<{
  overview: any; audit: any; benchmark: any; stgnn: any; conformal: any; shapGlobal: any; ftAttn: any; learnedAdj: any
}> = ({ overview, audit, benchmark, stgnn, conformal, shapGlobal, ftAttn, learnedAdj }) => {
  const [section, setSection] = useState<'models' | 'audit' | 'stgnn' | 'slices' | 'data'>('models')
  const rocSeries = (benchmark?.roc_curves?.ensemble || []).map((pt: number[], i: number) => ({ fpr: pt[0], ensemble: pt[1], catboost: benchmark?.roc_curves?.catboost?.[i]?.[1], ft_transformer: benchmark?.roc_curves?.ft_transformer?.[i]?.[1], logreg: benchmark?.roc_curves?.logreg?.[i]?.[1] }))
  const calSeries = (benchmark?.calibration?.calibrated_bins || []).map((b: any, i: number) => ({ bin: b.bin_mean, calibrated: b.obs_rate, raw: benchmark?.calibration?.raw_bins?.[i]?.obs_rate, ideal: b.bin_mean }))
  const shapTop = (shapGlobal || []).slice(0, 12).map((s: any) => ({ feature: s.feature.replace('wx_origin_', 'O:').replace('wx_dest_', 'D:').replace('_ordinal', ''), val: s.mean_abs_shap }))
  const ftCls = (ftAttn?.tokens || []).slice(1).map((tok: string, i: number) => ({ token: tok, attn: Number(((ftAttn?.cls_attention?.[i + 1] || 0) * 100).toFixed(2)) })).sort((a: any, b: any) => b.attn - a.attn)

  return (
    <div className="flex flex-col gap-5 pb-12">
      <div className="flex flex-wrap gap-2">
        {[['models', 'Model Arena', Award], ['audit', 'Legacy Audit', ShieldAlert], ['stgnn', 'ST-GNN Matrix', BrainCircuit], ['slices', 'CQR & Slices', AlertOctagon], ['data', 'Global Lakehouse', Database]].map(([id, label, Icon]: any) => (
          <MagneticButton key={id} variant={section === id ? 'active' : 'default'} onClick={() => setSection(id)}><Icon className="w-3.5 h-3.5" /> {label}</MagneticButton>
        ))}
      </div>

      {section === 'models' && (
        <div className="flex flex-col gap-5">
          <ModelArena3D leaderboard={benchmark?.leaderboard || []} />
          <TactileCard className="p-5 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div><h2 className="font-display text-lg font-bold">Untouched 2025 Test Leaderboard ({(benchmark?.test_n || 0).toLocaleString()} flights)</h2><p className="text-xs text-[#858b94]">Train 2019–2024-06 → Val/CQR 2024-07..12 → Test 2025-01..07 · Base rate {((benchmark?.test_base_rate || 0) * 100).toFixed(2)}%</p></div>
              {benchmark?.stgnn_lift_auc !== undefined && <span className="font-mono-num text-[11px] px-3 py-1 rounded border border-[#58b98e]/45 text-[#58b98e]">ST-GNN lift +{benchmark.stgnn_lift_auc.toFixed(5)} AUC</span>}
            </div>
            <table className="w-full text-xs text-left border-collapse">
              <thead><tr className="border-b border-white/15 font-mono-num text-[10px] text-[#787e87]"><th className="py-2 pr-3">MODEL</th><th className="py-2 px-2">FAMILY</th><th className="py-2 px-2">HORIZON</th><th className="py-2 px-2 text-right">ROC-AUC</th><th className="py-2 px-2 text-right">PR-AUC</th><th className="py-2 px-2 text-right">LOGLOSS</th><th className="py-2 px-2 text-right">BRIER</th><th className="py-2 px-2 text-right">ECE</th><th className="py-2 pl-2 text-right">F1*</th></tr></thead>
              <tbody>{(benchmark?.leaderboard || []).map((row: any, i: number) => (
                <tr key={row.id} className="border-b border-white/5" style={{ background: i === 0 ? 'rgba(229,190,103,0.08)' : row.horizon === 'INVALID' ? 'rgba(255,87,34,0.06)' : 'transparent' }}>
                  <td className="py-2 pr-3 font-medium text-[#f2f1ec]">{row.name}</td><td className="py-2 px-2 text-[#858b94]">{row.family}</td><td className="py-2 px-2 font-mono-num">{row.horizon}</td>
                  <td className="py-2 px-2 text-right font-mono-num text-[#e5be67] font-semibold">{row.roc_auc?.toFixed?.(4) ?? '-'}</td><td className="py-2 px-2 text-right font-mono-num text-[#58b98e]">{row.pr_auc?.toFixed?.(4) ?? '-'}</td>
                  <td className="py-2 px-2 text-right font-mono-num">{row.log_loss?.toFixed?.(4) ?? '-'}</td><td className="py-2 px-2 text-right font-mono-num">{row.brier?.toFixed?.(4) ?? '-'}</td>
                  <td className="py-2 px-2 text-right font-mono-num">{row.ece?.toFixed?.(4) ?? '-'}</td><td className="py-2 pl-2 text-right font-mono-num">{row.f1_opt?.toFixed?.(3) ?? '-'}</td>
                </tr>
              ))}</tbody>
            </table>
          </TactileCard>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <TactileCard className="p-5"><h3 className="font-display text-sm font-bold mb-3">ROC Curves (2025 Test)</h3><div className="h-60"><ResponsiveContainer width="100%" height="100%"><LineChart data={rocSeries}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis dataKey="fpr" stroke="#787e87" fontSize={10} /><YAxis domain={[0, 1]} stroke="#787e87" fontSize={10} /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><Legend wrapperStyle={{ fontSize: 10 }} /><Line type="monotone" dataKey="ensemble" name="Ensemble" stroke="#e5be67" strokeWidth={2.4} dot={false} /><Line type="monotone" dataKey="catboost" name="CatBoost GPU" stroke="#9cb3c9" strokeWidth={1.6} dot={false} /><Line type="monotone" dataKey="ft_transformer" name="FT-Transformer" stroke="#58b98e" strokeWidth={1.6} dot={false} /><Line type="monotone" dataKey="logreg" name="LogReg Clean" stroke="#ff5722" strokeDasharray="4 4" strokeWidth={1.4} dot={false} /></LineChart></ResponsiveContainer></div></TactileCard>
            <TactileCard className="p-5"><h3 className="font-display text-sm font-bold mb-3">Global TreeSHAP (25k Test Flights)</h3><div className="h-60"><ResponsiveContainer width="100%" height="100%"><BarChart data={shapTop} layout="vertical" margin={{ left: 26, right: 12 }}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis type="number" stroke="#787e87" fontSize={10} /><YAxis type="category" dataKey="feature" stroke="#b8bcc2" fontSize={9.5} width={125} /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><Bar dataKey="val" fill="#e5be67" isAnimationActive={false} radius={[0, 3, 3, 0]} /></BarChart></ResponsiveContainer></div></TactileCard>
          </div>
        </div>
      )}

      {section === 'audit' && (
        <div className="flex flex-col gap-5">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <TactileCard className="p-5"><div className="font-mono-num text-[10px] text-[#ff5722]">LEGACY NOTEBOOK — INVALID</div><div className="font-display text-4xl font-extrabold text-[#ff5722] mt-1">AUC {audit?.reproduced_benchmarks?.legacy_leaked_logreg?.roc_auc}</div><p className="text-xs text-[#858b94] mt-2">Post-departure leakage, fit_transform on X_test, and 105,071 cancelled/diverted flights imputed to -5.0m.</p></TactileCard>
            <TactileCard className="p-5"><div className="font-mono-num text-[10px] text-[#58b98e]">HONEST RE-AUDIT → AEROPULSE</div><div className="font-display text-4xl font-extrabold text-[#58b98e] mt-1">{audit?.reproduced_benchmarks?.honest_leakfree_logreg_2015?.roc_auc} → {benchmark?.best_roc_auc?.toFixed(4)}</div><p className="text-xs text-[#858b94] mt-2">Honest 2015 LogReg collapsed to 0.5870 AUC. AeroPulse climbs to {benchmark?.best_roc_auc?.toFixed(4)} on untouched 2025 flights.</p></TactileCard>
          </div>
          <TactileCard className="p-5"><h3 className="font-display text-base font-bold mb-4">10 Verified Audit Findings</h3><div className="grid grid-cols-1 md:grid-cols-2 gap-3">{(audit?.findings || []).map((f: any) => (
            <div key={f.id} className="bg-black/35 border border-white/8 rounded-lg p-3.5"><div className="flex justify-between font-mono-num text-[10px] mb-1"><span className="text-[#787e87]">{f.id}</span><span style={{ color: f.severity === 'CRITICAL' ? '#ff5722' : '#e5be67' }}>{f.severity}</span></div><div className="text-sm font-semibold mb-1">{f.title}</div><div className="text-xs text-[#858b94] leading-relaxed">{f.detail}</div></div>
          ))}</div></TactileCard>
        </div>
      )}

      {section === 'stgnn' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <TactileCard className="p-5"><h3 className="font-display text-base font-bold mb-3">Graph WaveNet Multi-Horizon Test</h3><div className="grid grid-cols-3 gap-2 mb-4">{['h+1h', 'h+3h', 'h+6h'].map((hz) => (<div key={hz} className="bg-black/35 border border-white/8 rounded-lg p-3"><div className="font-mono-num text-[10px] text-[#e5be67]">{hz}</div><div className="font-mono-num text-lg font-bold">R² {stgnn?.test_2025_metrics?.[hz]?.del15_rate_r2}</div><div className="text-[10px] text-[#787e87]">MAE {stgnn?.test_2025_metrics?.[hz]?.delay_min_mae}m</div></div>))}</div><h4 className="font-display text-sm font-bold mb-2">FT-Transformer CLS Attention</h4><div className="h-56"><ResponsiveContainer width="100%" height="100%"><BarChart data={ftCls} layout="vertical" margin={{ left: 16, right: 12 }}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis type="number" stroke="#787e87" fontSize={10} /><YAxis type="category" dataKey="token" stroke="#b8bcc2" fontSize={10} width={110} /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><Bar dataKey="attn" fill="#ff5722" isAnimationActive={false} radius={[0, 3, 3, 0]} /></BarChart></ResponsiveContainer></div></TactileCard>
          <TactileCard className="p-5"><AdjacencyCity3D nodes={learnedAdj?.top30_nodes || []} matrix={learnedAdj?.matrix || []} /><div className="mt-3 flex flex-wrap gap-1.5">{(learnedAdj?.long_range_latent || []).slice(0, 8).map((c: any, i: number) => (<span key={i} className="font-mono-num text-[10px] px-2 py-0.5 rounded bg-black/35 border border-white/10 text-[#b8bcc2]">{c.source}→{c.target} ({c.weight})</span>))}</div></TactileCard>
        </div>
      )}

      {section === 'slices' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <TactileCard className="p-5"><h3 className="font-display text-sm font-bold mb-1">Reliability Curve</h3><p className="text-xs text-[#858b94] mb-3">Raw stack ECE {benchmark?.calibration?.ensemble_raw_ece?.toFixed(4)} | Isotonic {benchmark?.calibration?.ensemble_cal_ece?.toFixed(4)}</p><div className="h-60"><ResponsiveContainer width="100%" height="100%"><LineChart data={calSeries}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis dataKey="bin" stroke="#787e87" fontSize={10} /><YAxis domain={[0, 1]} stroke="#787e87" fontSize={10} /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><Legend wrapperStyle={{ fontSize: 10 }} /><Line dataKey="ideal" name="Ideal" stroke="#525866" strokeDasharray="4 4" dot={false} /><Line dataKey="raw" name="Raw Stack" stroke="#e5be67" strokeWidth={1.8} /><Line dataKey="calibrated" name="Isotonic" stroke="#58b98e" strokeWidth={2.2} /></LineChart></ResponsiveContainer></div></TactileCard>
          <TactileCard className="p-5"><h3 className="font-display text-sm font-bold mb-1">Conformal CQR by Weather Regime</h3><p className="text-xs text-[#858b94] mb-3">Target 80%: raw {((conformal?.cqr_80?.raw_coverage || 0) * 100).toFixed(1)}% → CQR {((conformal?.cqr_80?.cqr_coverage || 0) * 100).toFixed(1)}%</p><div className="grid grid-cols-2 gap-3 mt-4">{Object.entries(conformal?.by_weather || {}).map(([cat, v]: [string, any]) => (<div key={cat} className="bg-black/35 border border-white/8 rounded-lg p-3"><div className="font-mono-num text-xs text-[#e5be67]">{cat} <span className="text-[#787e87]">n={v.n.toLocaleString()}</span></div><div className="font-display text-2xl font-bold mt-1">{(v.coverage_80 * 100).toFixed(1)}%</div><div className="font-mono-num text-[10px] text-[#787e87]">Width {v.avg_width_min}m · MAE {v.mae_q50_min}m</div></div>))}</div></TactileCard>
          <TactileCard className="p-5 lg:col-span-2"><h3 className="font-display text-sm font-bold mb-3">2025 Out-of-Time AUC by Carrier</h3><div className="h-56"><ResponsiveContainer width="100%" height="100%"><BarChart data={benchmark?.slices?.by_carrier || []}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis dataKey="slice" stroke="#b8bcc2" fontSize={10} /><YAxis domain={[0.5, 0.92]} stroke="#787e87" fontSize={10} /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><ReferenceLine y={benchmark?.best_roc_auc} stroke="#e5be67" strokeDasharray="4 4" /><Bar dataKey="roc_auc" name="ROC-AUC" fill="#9cb3c9" isAnimationActive={false} radius={[3, 3, 0, 0]} /></BarChart></ResponsiveContainer></div></TactileCard>
        </div>
      )}

      {section === 'data' && (
        <div className="flex flex-col gap-5">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <TactileCard className="p-4"><div className="font-mono-num text-[10px] text-[#787e87]">TOTAL RECORDS</div><div className="font-display text-3xl font-bold mt-1 text-[#e5be67]">115.7M</div><div className="text-[11px] text-[#58b98e]">US + Europe Corpus</div></TactileCard>
            <TactileCard className="p-4"><div className="font-mono-num text-[10px] text-[#787e87]">CSV EQUIV.</div><div className="font-display text-3xl font-bold mt-1">71.5+ GB</div><div className="text-[11px] text-[#787e87]">~7.0 GB ZSTD Parquet</div></TactileCard>
            <TactileCard className="p-4"><div className="font-mono-num text-[10px] text-[#787e87]">NOAA WEATHER</div><div className="font-display text-3xl font-bold mt-1">22.3M</div><div className="text-[11px] text-[#787e87]">386 US airports (UTC)</div></TactileCard>
            <TactileCard className="p-4"><div className="font-mono-num text-[10px] text-[#787e87]">EU EXTENSION</div><div className="font-display text-3xl font-bold mt-1 text-[#9cb3c9]">15.3M</div><div className="text-[11px] text-[#787e87]">Europe 2023–2025</div></TactileCard>
          </div>
          <TactileCard className="p-5"><h3 className="font-display text-sm font-bold mb-3">Monthly Delay Rate Across 42.84M Primary US Flights (2019–2025)</h3><div className="h-64"><ResponsiveContainer width="100%" height="100%"><AreaChart data={(overview?.monthly || []).map((m: any) => ({ ym: m.ym, del15: Number((m.del15_rate * 100).toFixed(1)), cancel: Number((m.cancel_rate * 100).toFixed(1)) }))}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" /><XAxis dataKey="ym" stroke="#787e87" fontSize={10} minTickGap={30} /><YAxis stroke="#787e87" fontSize={10} unit="%" /><Tooltip contentStyle={{ background: '#0e1014', border: '1px solid rgba(229,190,103,0.4)', borderRadius: 8 }} /><Area type="monotone" dataKey="del15" name="Delay ≥15m %" stroke="#e5be67" fill="rgba(229,190,103,0.16)" strokeWidth={2} /><Line type="monotone" dataKey="cancel" name="Cancel %" stroke="#ff5722" strokeWidth={1.5} dot={false} /></AreaChart></ResponsiveContainer></div></TactileCard>
        </div>
      )}
    </div>
  )
}
