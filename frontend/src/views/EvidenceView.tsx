import { useMemo, useState } from 'react'
import type { Core } from '../lib/api'
import { press } from '../lib/feedback'
import type { Mark } from '../world/RunwayScene'

type EvTab = 'runway' | 'calibration' | 'drift' | 'audit'

export function evidenceMarks(c: Core): Mark[] {
  const s = c.scores, g = c.gpuZoo
  const marks: Mark[] = [
    { id: 'honest15', label: '2015 notebook, corrected', auc: c.legacy.honest, tone: 'base' },
    { id: 't2h', label: 'Two hours ahead', auc: s.t2h.roc_auc, tone: 'ours' },
    { id: 'live', label: 'Live forecast', auc: s.serve.roc_auc, tone: 'ours' },
  ]
  if (g?.catboost_full) marks.push({ id: 'catboost12', label: 'CatBoost GPU (4.8M)', auc: g.catboost_full.roc_auc, tone: 'ours' })
  if (g?.tabm_full) marks.push({ id: 'tabm12', label: 'TabM ICLR25 (12M)', auc: g.tabm_full.roc_auc, tone: 'ours' })
  if (g?.ft_transformer_full) marks.push({ id: 'ft12', label: 'FT-Transformer (12M)', auc: g.ft_transformer_full.roc_auc, tone: 'ours' })
  if (g?.dcnv2_moe_full) marks.push({ id: 'dcn12', label: 'DCNv2-MoE PLR (12M)', auc: g.dcnv2_moe_full.roc_auc, tone: 'ours' })
  if (g?.xgb_lossguide_full) marks.push({ id: 'xgblg12', label: 'XGB Lossguide (12M)', auc: g.xgb_lossguide_full.roc_auc, tone: 'ours' })
  marks.push({ id: 'stack', label: 'Full stack v4 (12M)', auc: s.stack_full.roc_auc, tone: 'ours' })
  if (g?.stack_v5 && g.stack_v5.roc_auc >= s.stack_full.roc_auc) {
    marks.push({ id: 'stack5', label: 'GPU Zoo Stack v5', auc: g.stack_v5.roc_auc, tone: 'ours' })
  }
  marks.push({ id: 'leaked', label: '2015 notebook, as published', auc: c.legacy.leaked, tone: 'void' })
  return marks.sort((a, b) => a.auc - b.auc)
}

function ReliabilitySvg({ raw, cal }: { raw: any[]; cal: any[] }) {
  if (!raw?.length) return null
  const W = 380, H = 165, pad = 28
  const x = (v: number) => pad + v * (W - pad * 2)
  const y = (v: number) => H - pad - v * (H - pad * 2)
  const path = (pts: any[]) => pts.filter((p) => p.n > 0).map((p, i) => `${i ? 'L' : 'M'}${x(p.pred_mean ?? p.mean_pred ?? 0).toFixed(1)},${y(p.obs_rate ?? p.true_rate ?? 0).toFixed(1)}`).join(' ')
  return <svg viewBox={`0 0 ${W} ${H}`} className="svgchart" role="img" aria-label="Reliability calibration diagram">
    <line x1={pad} y1={H - pad} x2={W - pad} y2={pad} stroke="#4e6879" strokeDasharray="4 4" strokeWidth="1" />
    <path d={path(raw)} fill="none" stroke="#ff6a4d" strokeWidth="2" />
    <path d={path(cal)} fill="none" stroke="#5fd39a" strokeWidth="2.5" />
    <text x={pad} y={14} fill="#8fabbd" fontSize="10" fontFamily="B612 Mono">Calibration (green = calibrated, red = raw)</text>
    <text x={pad} y={H - 8} fill="#8fabbd" fontSize="9.5" fontFamily="B612 Mono">0%</text>
    <text x={W - pad - 24} y={H - 8} fill="#8fabbd" fontSize="9.5" fontFamily="B612 Mono">100%</text>
  </svg>
}

function DriftSvg({ rows }: { rows: any[] }) {
  if (!rows?.length) return null
  const W = 380, H = 158, pad = 28, bw = (W - pad * 2) / rows.length
  const yRate = (v: number) => H - pad - Math.min(1, v / 0.32) * (H - pad * 2)
  const yAuc = (v: number) => H - pad - Math.max(0, Math.min(1, (v - 0.55) / 0.20)) * (H - pad * 2)
  const aucPath = rows.map((r, i) => `${i ? 'L' : 'M'}${(pad + (i + 0.5) * bw).toFixed(1)},${yAuc(r.roc_auc).toFixed(1)}`).join(' ')
  return <svg viewBox={`0 0 ${W} ${H}`} className="svgchart" role="img" aria-label="2025-2026 monthly delay rate and AUC drift">
    {rows.map((r, i) => <g key={r.ym}>
      <rect x={pad + i * bw + 3} y={yRate(r.base_rate)} width={bw - 6} height={H - pad - yRate(r.base_rate)} fill="#1b3d55" rx="2" />
      <text x={pad + (i + 0.5) * bw} y={H - 9} textAnchor="middle" fill="#8fabbd" fontSize="8.5" fontFamily="B612 Mono">{r.ym.slice(5)}</text>
    </g>)}
    <path d={aucPath} fill="none" stroke="#ffc400" strokeWidth="2.4" />
    {rows.map((r, i) => <circle key={r.ym} cx={pad + (i + 0.5) * bw} cy={yAuc(r.roc_auc)} r="2.8" fill="#ffc400" />)}
    <text x={pad} y={14} fill="#8fabbd" fontSize="9.5" fontFamily="B612 Mono">Bars: actual late % · Line: schedule-only AUC (0.55-0.75)</text>
  </svg>
}

export function EvidenceView({ core, focus, onFocus }: { core: Core; focus: string; onFocus: (id: string) => void }) {
  const [tab, setTab] = useState<EvTab>('runway')
  const marks = useMemo(() => evidenceMarks(core), [core])
  const m = marks.find((x) => x.id === focus) ?? marks[marks.length - 2] ?? marks[0]
  const d = core.scores.data, s = core.scores, g = core.gpuZoo
  const landedMap: Record<string, any> = {
    t2h: s.t2h, live: s.serve, stack: s.stack_full,
    catboost12: g?.catboost_full, tabm12: g?.tabm_full, ft12: g?.ft_transformer_full, dcn12: g?.dcnv2_moe_full, xgblg12: g?.xgb_lossguide_full, stack5: g?.stack_v5,
  }
  const landed = landedMap[m.id]?.roc_auc_inbound_landed

  const tableRows = useMemo(() => {
    const out: { name: string; auc: number; pr: number; landed?: number; rows: string; cls?: string }[] = []
    if (g?.stack_v5) out.push({ name: 'GPU Zoo Stack v5', auc: g.stack_v5.roc_auc, pr: g.stack_v5.pr_auc, landed: g.stack_v5.roc_auc_inbound_landed, rows: '12M', cls: 'hi' })
    out.push({ name: 'Full Stack v4', auc: s.stack_full.roc_auc, pr: s.stack_full.pr_auc, landed: s.stack_full.roc_auc_inbound_landed, rows: '12M', cls: g?.stack_v5 ? '' : 'hi' })
    if (g?.xgb_lossguide_full) out.push({ name: 'XGB Lossguide', auc: g.xgb_lossguide_full.roc_auc, pr: g.xgb_lossguide_full.pr_auc, landed: g.xgb_lossguide_full.roc_auc_inbound_landed, rows: '12M' })
    out.push({ name: 'XGBoost Deep', auc: s.xgb_deep.roc_auc, pr: s.xgb_deep.pr_auc, landed: s.xgb_deep.roc_auc_inbound_landed, rows: '12M' })
    out.push({ name: 'ResNet-PLR (5.2M)', auc: s.resnet_full.roc_auc, pr: s.resnet_full.pr_auc, landed: s.resnet_full.roc_auc_inbound_landed, rows: '12M' })
    if (g?.ft_transformer_full) out.push({ name: 'FT-Transformer', auc: g.ft_transformer_full.roc_auc, pr: g.ft_transformer_full.pr_auc, landed: g.ft_transformer_full.roc_auc_inbound_landed, rows: '12M' })
    if (g?.tabm_full) out.push({ name: 'TabM ICLR25 k=32', auc: g.tabm_full.roc_auc, pr: g.tabm_full.pr_auc, landed: g.tabm_full.roc_auc_inbound_landed, rows: '12M' })
    if (g?.dcnv2_moe_full) out.push({ name: 'DCNv2-MoE PLR', auc: g.dcnv2_moe_full.roc_auc, pr: g.dcnv2_moe_full.pr_auc, landed: g.dcnv2_moe_full.roc_auc_inbound_landed, rows: '12M' })
    if (g?.catboost_full) out.push({ name: 'CatBoost GPU', auc: g.catboost_full.roc_auc, pr: g.catboost_full.pr_auc, landed: g.catboost_full.roc_auc_inbound_landed, rows: `${(g.catboost_full.train_rows / 1e6).toFixed(1)}M` })
    out.push({ name: 'Live Forecast (serve)', auc: s.serve.roc_auc, pr: s.serve.pr_auc, landed: s.serve.roc_auc_inbound_landed, rows: '12M' })
    out.push({ name: 'Two hours ahead', auc: s.t2h.roc_auc, pr: s.t2h.pr_auc, landed: s.t2h.roc_auc_inbound_landed, rows: '12M' })
    out.push({ name: '2015 LogReg (honest)', auc: core.legacy.honest, pr: 0.2177, rows: '0.3M' })
    out.push({ name: '2015 LogReg (LEAKED)', auc: core.legacy.leaked, pr: 0.8646, rows: 'INVALID', cls: 'bad' })
    return out.sort((a, b) => (a.cls === 'bad' ? 1 : b.cls === 'bad' ? -1 : b.auc - a.auc))
  }, [core, s, g])

  const cal = core.benchmark?.calibration
  const cqr = core.conformal
  const rw = core.extensions?.rwcitek_drift_2025_2026
  const eu = core.extensions?.europe_2023_2025
  const tl = core.extensions?.us_timeline_2018_2026

  return <main className="view proof">
    <section className="deck">
      <h1>How good is it?</h1>
      <div className="subtabs" role="tablist" aria-label="Evidence section" style={{ marginTop: 12 }}>
        {([['runway', 'Runway'], ['calibration', 'Calibration'], ['drift', 'Drift & EU'], ['audit', 'Audit']] as [EvTab, string][]).map(([id, label]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className="subtab" onClick={() => { press(); setTab(id) }}>{label}</button>
        ))}
      </div>

      {tab === 'runway' && <>
        <p style={{ marginTop: 10, fontSize: 13.5 }}>Every score tested once on {d.test_rows.toLocaleString()} untouched 2025 flights. Tap a mark to fly the camera along the runway.</p>
        <div className="keys" role="group" aria-label="Go to a result" style={{ marginTop: 10, flexDirection: 'column', gap: 6 }}>
          {marks.map((x) => <button key={x.id} type="button" className="key small" aria-pressed={x.id === m.id} style={{ justifyContent: 'space-between', minHeight: 38, fontSize: 13 }} onPointerDown={() => press()} onClick={() => onFocus(x.id)}><span>{x.label}</span><span>{x.auc.toFixed(3)}</span></button>)}
        </div>
        {landed && <p className="finding" style={{ fontSize: 13.5 }}><b>The harder 93% (inbound landed)</b>{Math.round(d.inbound_not_landed_share * 100)}% of flights are easy calls (aircraft not arrived yet; {Math.round(d.late_rate_inbound_not_landed * 100)}% late). Without them, {m.label} scores <b>{landed.toFixed(3)}</b>.</p>}
        <div className="tblwrap"><table className="dtbl"><thead><tr><th>Model</th><th>AUC</th><th>PR</th><th>Landed</th><th>Rows</th></tr></thead>
          <tbody>{tableRows.map((r) => <tr key={r.name} className={r.cls}><td>{r.name}</td><td>{r.auc.toFixed(4)}</td><td>{r.pr.toFixed(3)}</td><td>{r.landed ? r.landed.toFixed(3) : '—'}</td><td>{r.rows}</td></tr>)}</tbody>
        </table></div>
      </>}

      {tab === 'calibration' && <div style={{ marginTop: 10 }}>
        <p style={{ fontSize: 13.5 }}>Probability calibration and Conformalized Quantile Regression (CQR) 80% coverage across 2025 weather regimes.</p>
        {cal && <ReliabilitySvg raw={cal.raw_bins} cal={cal.calibrated_bins} />}
        {cal && <dl className="facts" style={{ marginTop: 10 }}>
          <div><dt>Expected calibration error (raw → cal)</dt><dd>{cal.ensemble_raw_ece?.toFixed?.(4)} → {cal.ensemble_cal_ece?.toFixed?.(4)}</dd></div>
          <div><dt>Brier score (calibrated)</dt><dd>{cal.ensemble_cal_brier?.toFixed?.(4)}</dd></div>
        </dl>}
        {cqr?.by_weather && <div className="tblwrap"><table className="dtbl"><thead><tr><th>Weather</th><th>n</th><th>80% Cov</th><th>Width</th><th>MAE q50</th></tr></thead>
          <tbody>{Object.entries<any>(cqr.by_weather).map(([k, v]) => <tr key={k}><td><span className={`cat ${k}`}>{k}</span></td><td>{v.n.toLocaleString()}</td><td>{(v.coverage_80 * 100).toFixed(1)}%</td><td>{v.avg_width_min.toFixed(1)}m</td><td>{v.mae_q50_min.toFixed(1)}m</td></tr>)}</tbody>
        </table></div>}
      </div>}

      {tab === 'drift' && <div style={{ marginTop: 10 }}>
        {rw ? <>
          <p style={{ fontSize: 13.5 }}><b>2025–2026 forward drift</b> ({rw.operated_rows.toLocaleString()} unseen US BTS flights, Aug 2025–May 2026). Schedule-only probe AUC: <b>{rw.overall_drift_roc_auc_weighted.toFixed(3)}</b> vs {rw.ref_2025_test.roc_auc.toFixed(3)} in Jan–Jul 2025.</p>
          <DriftSvg rows={rw.monthly_drift} />
          <div className="tblwrap" style={{ maxHeight: 150 }}><table className="dtbl"><thead><tr><th>Month</th><th>Late %</th><th>Pred %</th><th>AUC</th><th>Wx %</th></tr></thead>
            <tbody>{rw.monthly_drift.map((r: any, i: number) => <tr key={r.ym}><td>{r.ym}</td><td>{(r.base_rate * 100).toFixed(1)}%</td><td>{(r.mean_pred * 100).toFixed(1)}%</td><td>{r.roc_auc.toFixed(3)}</td><td>{((rw.monthly_ops[i]?.weather_share ?? 0) * 100).toFixed(0)}%</td></tr>)}</tbody>
          </table></div>
        </> : <p className="status">Run src.evaluate_extensions to populate drift data.</p>}
        {eu && <div className="dossier" style={{ marginTop: 10 }}>
          <strong><span>Europe OpenSky 2023–2025</span><span style={{ color: 'var(--sign)' }}>{eu.model_2025_test.roc_auc.toFixed(3)} AUC</span></strong>
          <span className="meta">{(eu.total_rows / 1e6).toFixed(1)}M flights · Enroute duration excess ≥15m (NOT BTS gate arrival delay). 2025 base {(eu.model_2025_test.test_base_rate * 100).toFixed(1)}% · Train {(eu.model_2025_test.train_rows / 1e6).toFixed(2)}M → Test {(eu.model_2025_test.test_rows / 1e3).toFixed(0)}k.</span>
        </div>}
        {tl && <p className="meta" style={{ marginTop: 8, font: '400 11.5px var(--data)', color: 'var(--mist)' }}>9-year US unique timeline (2018–2026): {(tl.unique_us_2018_2026_flights / 1e6).toFixed(1)}M flights across Zenodo 2018, Arimancy 2019–25 & rwcitek 2025–26.</p>}
      </div>}

      {tab === 'audit' && <div style={{ marginTop: 10 }}>
        <p style={{ fontSize: 13.5 }}>Four critical bugs caught and fixed with automated regression tests in <code>tests/</code>, plus {core.legacy.findings.length} legacy audit findings.</p>
        <div className="auditlist">
          <div className="auditrow"><b>FIX-01</b>Original 2015 notebook scored 0.894 by leaking actual departure delay. Clean: 0.587.</div>
          <div className="auditrow"><b>FIX-02</b>Early T-2h model leaked inbound-landed state (0.798 → honest 0.700).</div>
          <div className="auditrow"><b>FIX-03</b>Live API converted UTC departure to airport local time + stopped matching METAR <code>TSNO</code> as thunderstorm.</div>
          <div className="auditrow"><b>FIX-04</b>Missing readings filled before clipping across 17 columns (stopped encoding no-snow as 100 cm).</div>
          {core.legacy.findings.slice(0, 6).map((f, i) => <div key={f.id ?? i} className="auditrow" style={{ borderLeftColor: 'var(--mist)' }}><b>{f.id ?? `A${i + 1}`}</b>{f.title ?? f.description ?? f.detail}</div>)}
        </div>
      </div>}
    </section>
  </main>
}
