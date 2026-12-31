import React, { useMemo, useRef, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Html, Lightformer, OrbitControls } from '@react-three/drei'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend,
  Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { AlertOctagon, Award, BrainCircuit, Database, ShieldAlert } from 'lucide-react'
import { triggerTactile } from '../lib/feedback'
import { TactileCard } from './TactileCard'

interface Props {
  overview: any; audit: any; benchmark: any; stgnn: any
  conformal: any; shapGlobal: any; ftAttn: any; learnedAdj: any
  isNight?: boolean
}

function ModelArena3D({ leaderboard, isNight }: { leaderboard: any[]; isNight: boolean }) {
  const [active, setActive] = useState<any>(leaderboard[0] || null)
  const overlayRef = useRef<HTMLDivElement>(null)
  const bars = useMemo(() => leaderboard.filter((r) => r.id !== 'task_b_depdelay').slice(0, 12), [leaderboard])
  const bg = isNight ? '#15181c' : '#e4eaf0'

  return (
    <div className="relative h-[340px] rounded-3xl overflow-hidden border stage-3d" style={{ borderColor: 'var(--rule)', background: bg }}>
      <Canvas shadows="percentage" camera={{ position: [0, 4.8, 12.6], fov: 37 }} dpr={[1, 2]}>
        <color attach="background" args={[bg]} />
        <ambientLight intensity={isNight ? 0.58 : 0.78} />
        <directionalLight position={[8, 12, 8]} intensity={2.0} castShadow color="#fff8ef" />
        <Environment resolution={256}><Lightformer form="rect" intensity={2} position={[0, 8, 4]} scale={[14, 4, 1]} color="#ffffff" /></Environment>
        <mesh position={[0, -0.1, 0]} receiveShadow>
          <boxGeometry args={[12.8, 0.2, 4.2]} />
          <meshStandardMaterial color={isNight ? '#21262d' : '#d6dee7'} roughness={0.8} />
        </mesh>
        {bars.map((b, i) => {
          const x = (i - (bars.length - 1) / 2) * 0.96
          const auc = b.roc_auc ?? 0.5
          const h = Math.max(0.2, (auc - 0.45) * 5.8)
          const isInvalid = b.horizon === 'INVALID'
          const isHero = i === 0
          const isSel = active?.id === b.id
          const col = isInvalid ? '#9aa5b1' : isHero ? '#d9481e' : isSel ? '#b87d14' : b.family?.includes('Deep') ? '#1f6e52' : '#1b4d7a'
          return (
            <group key={b.id} position={[x, 0, 0]}>
              <mesh
                position={[0, h / 2, 0]}
                castShadow
                onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer' }}
                onPointerOut={() => { document.body.style.cursor = 'auto' }}
                onClick={(e) => { e.stopPropagation(); setActive(b); triggerTactile('tap') }}
              >
                <boxGeometry args={[0.62, h, 0.62]} />
                <meshStandardMaterial color={col} roughness={isInvalid ? 0.8 : 0.3} metalness={0.25} wireframe={isInvalid} transparent={isInvalid} opacity={isInvalid ? 0.72 : 1} />
              </mesh>
              {isSel && (
                <Html portal={overlayRef} position={[0, h + 0.35, 0]} center>
                  <div className="aero-hud rounded-lg px-2.5 py-1 text-[10px] font-mono-num whitespace-nowrap" style={{ color: 'var(--ink)' }}>
                    <strong>{b.name.split('(')[0].trim()}</strong>: {auc.toFixed(4)}
                  </div>
                </Html>
              )}
            </group>
          )
        })}
        <ContactShadows position={[0, -0.21, 0]} opacity={0.32} scale={16} blur={2.4} far={4} frames={1} />
        <OrbitControls enableDamping dampingFactor={0.08} maxPolarAngle={Math.PI / 2.1} minDistance={5} maxDistance={16} />
      </Canvas>
      <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
      <div className="absolute top-3 left-3 aero-hud rounded-xl px-3 py-1.5 text-[11px] font-mono-num">
        3D Model Arena — Tap any pedestal (wireframe = INVALID leak)
      </div>
      {active && (
        <div className="absolute bottom-3 left-3 aero-hud rounded-xl px-3 py-1.5 text-xs">
          <strong className="font-display">{active.name}</strong>
          <span className="ml-2 font-mono-num" style={{ color: 'var(--signal)' }}>AUC {active.roc_auc?.toFixed(4)}</span>
          {active.pr_auc && <span className="ml-2 font-mono-num" style={{ color: 'var(--cobalt)' }}>PR {active.pr_auc?.toFixed(4)}</span>}
        </div>
      )}
    </div>
  )
}

function AdjacencyCity3D({ nodes, matrix, isNight }: { nodes: string[]; matrix: number[][]; isNight: boolean }) {
  const [cell, setCell] = useState<{ s: string; t: string; v: number } | null>(null)
  const dim = Math.min(16, nodes.length, matrix.length)
  const bg = isNight ? '#15181c' : '#e4eaf0'

  return (
    <div className="relative h-[360px] rounded-2xl overflow-hidden border stage-3d" style={{ borderColor: 'var(--rule)', background: bg }}>
      <Canvas shadows="percentage" camera={{ position: [6.5, 6.2, 7.6], fov: 36 }} dpr={[1, 2]}>
        <color attach="background" args={[bg]} />
        <ambientLight intensity={isNight ? 0.58 : 0.78} />
        <directionalLight position={[8, 12, 6]} intensity={1.9} castShadow />
        <mesh position={[0, -0.1, 0]} receiveShadow>
          <boxGeometry args={[dim * 0.42 + 0.6, 0.2, dim * 0.42 + 0.6]} />
          <meshStandardMaterial color={isNight ? '#21262d' : '#d6dee7'} roughness={0.85} />
        </mesh>
        {Array.from({ length: dim }).map((_, r) =>
          Array.from({ length: dim }).map((_, c) => {
            const v = matrix[r]?.[c] || 0
            const h = Math.max(0.04, Math.min(2.6, v * 28))
            const isSel = cell?.s === nodes[r] && cell?.t === nodes[c]
            const col = isSel ? '#d9481e' : v > 0.04 ? '#d9481e' : v > 0.022 ? '#b87d14' : '#1b4d7a'
            return (
              <mesh
                key={`${r}-${c}`}
                position={[(c - dim / 2 + 0.5) * 0.4, h / 2, (r - dim / 2 + 0.5) * 0.4]}
                castShadow
                onClick={(e) => { e.stopPropagation(); setCell({ s: nodes[r], t: nodes[c], v }); triggerTactile('tap') }}
              >
                <boxGeometry args={[0.34, h, 0.34]} />
                <meshStandardMaterial color={col} roughness={0.35} metalness={0.22} />
              </mesh>
            )
          })
        )}
        <OrbitControls enableDamping dampingFactor={0.08} maxPolarAngle={Math.PI / 2.08} minDistance={4.5} maxDistance={16} />
      </Canvas>
      <div className="absolute top-3 left-3 aero-hud rounded-xl px-3 py-1 text-[11px] font-mono-num">
        3D Adaptive Adjacency A_adp (16x16 top hubs)
      </div>
      {cell && (
        <div className="absolute bottom-3 left-3 aero-hud rounded-xl px-3 py-1 text-xs font-mono-num">
          {cell.s} -&gt; {cell.t}: <strong style={{ color: 'var(--signal)' }}>{cell.v.toFixed(4)}</strong>
        </div>
      )}
    </div>
  )
}

export const ResearchLab: React.FC<Props> = ({
  overview, audit, benchmark, stgnn, conformal, shapGlobal, ftAttn, learnedAdj, isNight = false,
}) => {
  const [section, setSection] = useState<'models' | 'audit' | 'stgnn' | 'slices' | 'data'>('models')

  const rocSeries = (benchmark?.roc_curves?.ensemble || []).map((pt: number[], i: number) => ({
    fpr: pt[0], ensemble: pt[1], catboost: benchmark?.roc_curves?.catboost?.[i]?.[1],
    ft_transformer: benchmark?.roc_curves?.ft_transformer?.[i]?.[1], logreg: benchmark?.roc_curves?.logreg?.[i]?.[1],
  }))
  const calSeries = (benchmark?.calibration?.calibrated_bins || []).map((b: any, i: number) => ({
    bin: b.bin_mean, calibrated: b.obs_rate, raw: benchmark?.calibration?.raw_bins?.[i]?.obs_rate, ideal: b.bin_mean,
  }))
  const shapTop = (shapGlobal || []).slice(0, 12).map((s: any) => ({
    feature: s.feature.replace('wx_origin_', 'O:').replace('wx_dest_', 'D:').replace('_ordinal', ''),
    val: s.mean_abs_shap,
  }))
  const ftCls = (ftAttn?.tokens || []).slice(1).map((tok: string, i: number) => ({
    token: tok, attn: Number(((ftAttn?.cls_attention?.[i + 1] || 0) * 100).toFixed(2)),
  })).sort((a: any, b: any) => b.attn - a.attn)

  return (
    <div className="flex flex-col gap-5 pb-12">
      <div className="flex flex-wrap gap-2">
        {[
          ['models', 'Model Arena', Award],
          ['audit', 'Legacy Audit', ShieldAlert],
          ['stgnn', 'ST-GNN City', BrainCircuit],
          ['slices', 'CQR & Slices', AlertOctagon],
          ['data', '54.5M Lakehouse', Database],
        ].map(([id, label, Icon]: any) => (
          <button key={id} onClick={() => { setSection(id); triggerTactile('switch') }}
            className={`tactile-btn px-4 py-2 text-xs ${section === id ? 'tactile-btn-active' : ''}`}>
            <Icon className="w-3.5 h-3.5" /> {label}
          </button>
        ))}
      </div>

      {section === 'models' && (
        <div className="flex flex-col gap-5">
          <ModelArena3D leaderboard={benchmark?.leaderboard || []} isNight={isNight} />
          <TactileCard className="p-5 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="font-display text-lg font-bold">Untouched 2025 Test Leaderboard ({(benchmark?.test_n || 0).toLocaleString()} flights)</h2>
                <p className="text-xs" style={{ color: 'var(--ink-muted)' }}>Strict temporal holdout: Train 2019-2024-06, Val/CQR 2024-07..12, Test 2025-01..07 (base rate {((benchmark?.test_base_rate || 0) * 100).toFixed(2)}%)</p>
              </div>
              {benchmark?.stgnn_lift_auc !== undefined && (
                <span className="font-mono-num text-xs px-3 py-1 rounded-lg font-semibold border" style={{ borderColor: 'var(--sage)', color: 'var(--sage)' }}>
                  ST-GNN lift: +{benchmark.stgnn_lift_auc.toFixed(5)} AUC
                </span>
              )}
            </div>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b" style={{ borderColor: 'var(--rule-strong)', color: 'var(--ink-muted)' }}>
                  <th className="py-2 pr-3">Model</th><th className="py-2 px-2">Family</th><th className="py-2 px-2">Horizon</th>
                  <th className="py-2 px-2 text-right">ROC-AUC</th><th className="py-2 px-2 text-right">PR-AUC</th>
                  <th className="py-2 px-2 text-right">LogLoss</th><th className="py-2 px-2 text-right">Brier</th>
                  <th className="py-2 px-2 text-right">ECE</th><th className="py-2 pl-2 text-right">F1*</th>
                </tr>
              </thead>
              <tbody>
                {(benchmark?.leaderboard || []).map((row: any, i: number) => (
                  <tr key={row.id} className="border-b" style={{ borderColor: 'var(--rule)', background: i === 0 ? 'rgba(217,72,30,0.08)' : row.horizon === 'INVALID' ? 'rgba(154,165,177,0.14)' : 'transparent' }}>
                    <td className="py-2 pr-3 font-semibold">{row.name}</td>
                    <td className="py-2 px-2" style={{ color: 'var(--ink-muted)' }}>{row.family}</td>
                    <td className="py-2 px-2 font-mono-num">{row.horizon}</td>
                    <td className="py-2 px-2 text-right font-mono-num font-bold" style={{ color: row.horizon === 'INVALID' ? 'var(--ink-muted)' : 'var(--signal)' }}>{row.roc_auc?.toFixed?.(4) ?? '-'}</td>
                    <td className="py-2 px-2 text-right font-mono-num" style={{ color: 'var(--cobalt)' }}>{row.pr_auc?.toFixed?.(4) ?? '-'}</td>
                    <td className="py-2 px-2 text-right font-mono-num">{row.log_loss?.toFixed?.(4) ?? '-'}</td>
                    <td className="py-2 px-2 text-right font-mono-num">{row.brier?.toFixed?.(4) ?? '-'}</td>
                    <td className="py-2 px-2 text-right font-mono-num">{row.ece?.toFixed?.(4) ?? '-'}</td>
                    <td className="py-2 pl-2 text-right font-mono-num">{row.f1_opt?.toFixed?.(3) ?? '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TactileCard>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <TactileCard className="p-5">
              <h3 className="font-display text-sm font-bold mb-3">ROC Curves (2025 Test)</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rocSeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                    <XAxis dataKey="fpr" stroke="#556575" fontSize={11} /><YAxis domain={[0, 1]} stroke="#556575" fontSize={11} />
                    <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="ensemble" name="Ensemble" stroke="#d9481e" strokeWidth={2.5} dot={false} />
                    <Line type="monotone" dataKey="catboost" name="CatBoost GPU" stroke="#1b4d7a" strokeWidth={1.7} dot={false} />
                    <Line type="monotone" dataKey="ft_transformer" name="FT-Transformer" stroke="#1f6e52" strokeWidth={1.7} dot={false} />
                    <Line type="monotone" dataKey="logreg" name="LogReg Clean" stroke="#b87d14" strokeDasharray="4 4" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </TactileCard>
            <TactileCard className="p-5">
              <h3 className="font-display text-sm font-bold mb-3">Global TreeSHAP Attribution (25k Test Flights)</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={shapTop} layout="vertical" margin={{ left: 26, right: 12 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                    <XAxis type="number" stroke="#556575" fontSize={10} /><YAxis type="category" dataKey="feature" stroke="#556575" fontSize={9.5} width={125} />
                    <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                    <Bar dataKey="val" fill="#1b4d7a" radius={[0, 5, 5, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TactileCard>
          </div>
        </div>
      )}

      {section === 'audit' && (
        <div className="flex flex-col gap-5">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <TactileCard className="p-5">
              <div className="text-xs font-mono-num" style={{ color: 'var(--signal)' }}>Legacy notebook — INVALID benchmark</div>
              <div className="font-display text-4xl font-extrabold mt-1" style={{ color: 'var(--signal)' }}>AUC {audit?.reproduced_benchmarks?.legacy_leaked_logreg?.roc_auc}</div>
              <p className="text-xs mt-2 leading-relaxed" style={{ color: 'var(--ink-muted)' }}>
                Accuracy {(audit?.reproduced_benchmarks?.legacy_leaked_logreg?.accuracy * 100).toFixed(1)}% came from post-departure leakage, fit_transform on X_test, and cancelled flights imputed to -5.0m.
              </p>
            </TactileCard>
            <TactileCard className="p-5">
              <div className="text-xs font-mono-num" style={{ color: 'var(--sage)' }}>Honest re-audit to AeroPulse ST-GNN</div>
              <div className="font-display text-4xl font-extrabold mt-1" style={{ color: 'var(--sage)' }}>{audit?.reproduced_benchmarks?.honest_leakfree_logreg_2015?.roc_auc} -&gt; {benchmark?.best_roc_auc?.toFixed(4)}</div>
              <p className="text-xs mt-2 leading-relaxed" style={{ color: 'var(--ink-muted)' }}>
                Leak-free 2015 LogReg collapsed to 0.5870 AUC (0.00 F1). Zero-leakage AeroPulse climbs to {benchmark?.best_roc_auc?.toFixed(4)} AUC on untouched 2025 flights.
              </p>
            </TactileCard>
          </div>
          <TactileCard className="p-5">
            <h3 className="font-display text-base font-bold mb-4">10 Verified Audit Findings</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {(audit?.findings || []).map((f: any) => (
                <div key={f.id} className="rounded-xl p-3.5 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="flex justify-between mb-1"><span className="font-mono-num text-xs" style={{ color: 'var(--ink-muted)' }}>{f.id}</span><span className="text-[10px] font-mono-num font-bold" style={{ color: f.severity === 'CRITICAL' ? 'var(--signal)' : 'var(--ochre)' }}>{f.severity}</span></div>
                  <div className="text-sm font-bold mb-1">{f.title}</div>
                  <div className="text-xs leading-relaxed" style={{ color: 'var(--ink-muted)' }}>{f.detail}</div>
                </div>
              ))}
            </div>
          </TactileCard>
        </div>
      )}

      {section === 'stgnn' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <TactileCard className="p-5">
            <h3 className="font-display text-base font-bold mb-2">Graph WaveNet Multi-Horizon Test (2025)</h3>
            <div className="grid grid-cols-3 gap-2 mb-4">
              {['h+1h', 'h+3h', 'h+6h'].map((hz) => (
                <div key={hz} className="rounded-xl p-3 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="font-mono-num text-xs font-semibold" style={{ color: 'var(--cobalt)' }}>{hz}</div>
                  <div className="font-mono-num text-lg font-bold">R2 {stgnn?.test_2025_metrics?.[hz]?.del15_rate_r2}</div>
                  <div className="text-[10px]" style={{ color: 'var(--ink-muted)' }}>MAE {stgnn?.test_2025_metrics?.[hz]?.delay_min_mae}m</div>
                </div>
              ))}
            </div>
            <h4 className="font-display text-sm font-bold mb-2">FT-Transformer CLS Attention</h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ftCls} layout="vertical" margin={{ left: 16, right: 12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis type="number" stroke="#556575" fontSize={10} /><YAxis type="category" dataKey="token" stroke="#556575" fontSize={10} width={110} />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                  <Bar dataKey="attn" fill="#d9481e" radius={[0, 5, 5, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
          <TactileCard className="p-5">
            <AdjacencyCity3D nodes={learnedAdj?.top30_nodes || []} matrix={learnedAdj?.matrix || []} isNight={isNight} />
            <div className="mt-3 flex flex-wrap gap-1.5">
              {(learnedAdj?.long_range_latent || []).slice(0, 8).map((c: any, i: number) => (
                <span key={i} className="font-mono-num text-[10px] px-2 py-0.5 rounded-md border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  {c.source}-&gt;{c.target} ({c.weight})
                </span>
              ))}
            </div>
          </TactileCard>
        </div>
      )}

      {section === 'slices' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-1">Probability Calibration (Reliability Curve)</h3>
            <p className="text-xs mb-3" style={{ color: 'var(--ink-muted)' }}>Raw stack ECE {benchmark?.calibration?.ensemble_raw_ece?.toFixed(4)} | Isotonic ECE {benchmark?.calibration?.ensemble_cal_ece?.toFixed(4)}</p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={calSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis dataKey="bin" stroke="#556575" fontSize={11} /><YAxis domain={[0, 1]} stroke="#556575" fontSize={11} />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line dataKey="ideal" name="Ideal" stroke="#9aa5b1" strokeDasharray="4 4" dot={false} />
                  <Line dataKey="raw" name="Raw Stack" stroke="#b87d14" strokeWidth={1.8} />
                  <Line dataKey="calibrated" name="Isotonic" stroke="#1f6e52" strokeWidth={2.4} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-1">Conformal CQR by Weather Regime</h3>
            <p className="text-xs mb-3" style={{ color: 'var(--ink-muted)' }}>80% target: {((conformal?.cqr_80?.raw_coverage || 0) * 100).toFixed(1)}% raw -&gt; {((conformal?.cqr_80?.cqr_coverage || 0) * 100).toFixed(1)}% CQR (q50 MAE {conformal?.q50_mae_min}m)</p>
            <div className="grid grid-cols-2 gap-3 mt-4">
              {Object.entries(conformal?.by_weather || {}).map(([cat, v]: [string, any]) => (
                <div key={cat} className="rounded-xl p-3 border" style={{ background: 'var(--surface-sunk)', borderColor: 'var(--rule)' }}>
                  <div className="font-mono-num text-xs font-bold" style={{ color: 'var(--cobalt)' }}>{cat} <span style={{ color: 'var(--ink-muted)' }}>n={v.n.toLocaleString()}</span></div>
                  <div className="font-display text-2xl font-extrabold mt-1">{(v.coverage_80 * 100).toFixed(1)}%</div>
                  <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>Width {v.avg_width_min}m | MAE {v.mae_q50_min}m</div>
                </div>
              ))}
            </div>
          </TactileCard>
          <TactileCard className="p-5 lg:col-span-2">
            <h3 className="font-display text-sm font-bold mb-3">2025 Out-of-Time AUC by Carrier</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={benchmark?.slices?.by_carrier || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis dataKey="slice" stroke="#556575" fontSize={11} /><YAxis domain={[0.5, 0.92]} stroke="#556575" fontSize={11} />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                  <ReferenceLine y={benchmark?.best_roc_auc} stroke="#d9481e" strokeDasharray="4 4" />
                  <Bar dataKey="roc_auc" name="ROC-AUC" fill="#1b4d7a" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
        </div>
      )}

      {section === 'data' && (
        <div className="flex flex-col gap-5">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <TactileCard className="p-4"><div className="text-xs" style={{ color: 'var(--ink-muted)' }}>Total Flights</div><div className="font-display text-3xl font-extrabold mt-1">{((overview?.grand_total_flights || 0) / 1e6).toFixed(1)}M</div><div className="text-[11px]" style={{ color: 'var(--sage)' }}>2015 + 2019-2026</div></TactileCard>
            <TactileCard className="p-4"><div className="text-xs" style={{ color: 'var(--ink-muted)' }}>CSV Equiv.</div><div className="font-display text-3xl font-extrabold mt-1" style={{ color: 'var(--cobalt)' }}>{overview?.estimated_uncompressed_csv_gb} GB</div><div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>{overview?.parquet_flights_gb} GB Parquet</div></TactileCard>
            <TactileCard className="p-4"><div className="text-xs" style={{ color: 'var(--ink-muted)' }}>NOAA Weather Obs</div><div className="font-display text-3xl font-extrabold mt-1" style={{ color: 'var(--signal)' }}>{((overview?.weather_observations || 0) / 1e6).toFixed(1)}M</div><div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>386 airports (UTC)</div></TactileCard>
            <TactileCard className="p-4"><div className="text-xs" style={{ color: 'var(--ink-muted)' }}>Weather-Joined Cols</div><div className="font-display text-3xl font-extrabold mt-1">{overview?.num_columns}</div><div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>oracle_* quarantined</div></TactileCard>
          </div>
          <TactileCard className="p-5">
            <h3 className="font-display text-sm font-bold mb-3">Monthly Delay Rate Across 42.84M Primary Flights (2019-2025)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={(overview?.monthly || []).map((m: any) => ({ ym: m.ym, del15: Number((m.del15_rate * 100).toFixed(1)), cancel: Number((m.cancel_rate * 100).toFixed(1)) }))}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(85,101,117,0.16)" />
                  <XAxis dataKey="ym" stroke="#556575" fontSize={10} minTickGap={30} /><YAxis stroke="#556575" fontSize={11} unit="%" />
                  <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--rule-strong)', borderRadius: 10 }} />
                  <Area type="monotone" dataKey="del15" name="Delay >=15m %" stroke="#1b4d7a" fill="rgba(27,77,122,0.18)" strokeWidth={2} />
                  <Line type="monotone" dataKey="cancel" name="Cancel %" stroke="#d9481e" strokeWidth={1.6} dot={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </TactileCard>
        </div>
      )}
    </div>
  )
}
