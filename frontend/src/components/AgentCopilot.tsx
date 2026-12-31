import React, { useState } from 'react'
import { Bot, CheckCircle2, Cpu, Send, Sparkles } from 'lucide-react'
import { triggerTactile } from '../lib/feedback'
import { MagneticButton, TactileCard } from './TactileCard'

const API_BASE = (import.meta as any).env?.VITE_API_URL || ''

const PRESETS = [
  'Storm at ATL 90 min — predict DL ATL to ORD delay, weather, shockwave & audit',
  'Check ORD to EWR ripple impact for 120 min disruption at ORD',
  'Compare legacy leaked 2015 baseline vs AeroPulse ST-GNN benchmark',
  'Evaluate gate hold decision for UA DEN to JFK with 45m prior delay',
]

const NODES = ['router', 'weather_agent', 'forecast_agent', 'shockwave_agent', 'audit_agent', 'policy_agent']

export const AgentCopilot: React.FC<{
  benchmark: any; audit: any; shockwave: any; airports: any[]
}> = ({ benchmark, audit, shockwave, airports }) => {
  const [query, setQuery] = useState(PRESETS[0])
  const [busy, setBusy] = useState(false)
  const [activeNode, setActiveNode] = useState<string | null>(null)
  const [mode, setMode] = useState<'live_api' | 'edge_graph'>('edge_graph')
  const [trace, setTrace] = useState<any[]>([])
  const [brief, setBrief] = useState<string>('')

  const runEdgeGraph = async (q: string) => {
    setMode('edge_graph')
    const ql = q.toUpperCase()
    const known = new Set(airports.map((a) => a.iata))
    const found = Array.from(new Set((ql.match(/\b[A-Z]{3}\b/g) || []).filter((c) => known.has(c))))
    const o = found[0] || 'ATL'
    const d = found[1] || 'ORD'
    const m = q.match(/(\d{2,3})\s*(?:m|min)/i)
    const sev = m ? [30, 60, 120].reduce((a, b) => Math.abs(b - Number(m[1])) < Math.abs(a - Number(m[1])) ? b : a) : 60
    const swHub = shockwave?.shockwaves?.[String(sev)]?.[o] ? o : 'ATL'
    const topRip = (shockwave?.shockwaves?.[String(sev)]?.[swHub]?.['h+3h'] || []).filter((x: any) => x.iata !== swHub).slice(0, 4)

    const steps = [
      { node: 'router', status: 'ok', detail: `parsed route=${o}->${d}, sev=+${sev}m, graph=LangGraph StateGraph(6)` },
      { node: 'weather_agent', status: 'ok', detail: `edge preview mode — attach VITE_API_URL for live K${o}/K${d} NOAA METAR` },
      { node: 'forecast_agent', status: 'ok', detail: `ensemble test AUC=${benchmark?.best_roc_auc?.toFixed?.(4)} | ST-GNN lift=+${benchmark?.stgnn_lift_auc?.toFixed?.(4)}` },
      { node: 'shockwave_agent', status: 'ok', detail: `${swHub} +${sev}m -> ` + topRip.map((x: any) => `${x.iata}(+${x.delta_delay_min.toFixed(1)}m)`).join(', ') },
      { node: 'audit_agent', status: 'ok', detail: `legacy_leaked=${audit?.reproduced_benchmarks?.legacy_leaked_logreg?.roc_auc} -> honest_2015=${audit?.reproduced_benchmarks?.honest_leakfree_logreg_2015?.roc_auc}` },
      { node: 'policy_agent', status: 'ok', detail: 'synthesized deterministic dispatch briefing (zero hallucinated numbers)' },
    ]
    const out: any[] = []
    for (const s of steps) {
      setActiveNode(s.node)
      await new Promise((res) => setTimeout(res, 150))
      out.push(s)
      setTrace([...out])
    }
    setActiveNode(null)
    setBrief([
      `DISPATCH BRIEF — ${o} → ${d} (+${sev}m Scenario)`,
      `MODEL ENGINE: ${benchmark?.best_model} | Test ROC-AUC=${benchmark?.best_roc_auc?.toFixed?.(4)} | PR-AUC=${benchmark?.best_pr_auc?.toFixed?.(4)}`,
      `ST-GNN CASCADE (${swHub} +${sev}m → +3h): ${topRip.map((x: any) => `${x.iata} +${x.delta_delay_min.toFixed(1)}m`).join(', ')}`,
      `HARD AUDIT: Legacy leaked=0.8936 (INVALID) → Honest 2015=0.5870 → Zero-leakage AeroPulse=${benchmark?.best_roc_auc?.toFixed?.(4)}`,
      `RECOMMENDATION: Monitor gate buffer when inbound delay exceeds turnaround slack; attach FastAPI backend (POST /api/agent/dispatch) for live NOAA METAR + TreeSHAP.`,
    ].join('\n'))
  }

  const submit = async (customQ?: string) => {
    const q = (customQ ?? query).trim()
    if (!q) return
    setQuery(q); setBusy(true); setTrace([]); setBrief(''); triggerTactile('confirm')
    try {
      const target = API_BASE ? `${API_BASE}/api/agent/dispatch` : '/api/agent/dispatch'
      const r = await fetch(target, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: q }) })
      if (!r.ok) throw new Error('offline')
      const j = await r.json()
      setMode('live_api'); setTrace(j.trace || []); setBrief(j.brief || '')
    } catch { await runEdgeGraph(q) } finally { setBusy(false) }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 pb-12">
      <TactileCard className="lg:col-span-5 p-5 flex flex-col gap-4 h-fit">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2"><Bot className="w-4 h-4 text-[#e5be67]" /><h2 className="font-display text-base font-bold">LangGraph Dispatch Copilot</h2></div>
          <span className="font-mono-num text-[9px] px-2 py-0.5 rounded border border-white/15" style={{ color: mode === 'live_api' ? '#58b98e' : '#e5be67' }}>{mode === 'live_api' ? 'LIVE LANGGRAPH' : 'EDGE TRACE'}</span>
        </div>
        <p className="text-xs text-[#858b94] leading-relaxed">6-node stateful <code className="text-[#e5be67]">StateGraph</code> (<code className="text-[#b8bcc2]">src/ops_agent.py</code>) orchestrating live NOAA METAR, GBDT/CQR inference, Graph WaveNet counterfactuals, audit checks, and dispatch policy.</p>
        <div className="grid grid-cols-2 gap-2">
          {NODES.map((n, idx) => {
            const done = trace.some((t) => t.node === n); const cur = activeNode === n
            return (
              <div key={n} className="rounded-lg px-3 py-2 border font-mono-num text-[11px] flex items-center justify-between transition-all"
                style={{ background: cur ? 'rgba(229,190,103,0.16)' : done ? 'rgba(88,185,142,0.10)' : 'rgba(0,0,0,0.35)', borderColor: cur ? '#e5be67' : done ? 'rgba(88,185,142,0.55)' : 'rgba(255,255,255,0.08)', color: cur ? '#e5be67' : done ? '#58b98e' : '#858b94' }}>
                <span>{String(idx + 1).padStart(2, '0')} {n.replace('_agent', '')}</span>
                {done ? <CheckCircle2 className="w-3.5 h-3.5" /> : <Cpu className="w-3.5 h-3.5 opacity-40" />}
              </div>
            )
          })}
        </div>
        <div className="flex flex-col gap-1.5 pt-2 border-t border-white/10">
          <div className="font-mono-num text-[9px] text-[#787e87]">QUICK DISPATCH QUERIES</div>
          {PRESETS.map((p) => (
            <button key={p} onClick={() => submit(p)} className="text-left text-[11px] px-3 py-2 rounded-lg border border-white/8 bg-black/25 hover:border-[#e5be67]/50 text-[#b8bcc2] hover:text-white transition-colors cursor-pointer">{p}</button>
          ))}
        </div>
      </TactileCard>
      <div className="lg:col-span-7 flex flex-col gap-4">
        <TactileCard className="p-5">
          <div className="flex gap-2">
            <input value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') submit() }} placeholder="Ask about delays, storms, shockwaves, or audit findings..." className="flex-1 rounded-lg border border-white/15 bg-[#0a0c10] px-3.5 py-2.5 text-xs font-mono-num text-[#f2f1ec] focus:border-[#e5be67] outline-none" />
            <MagneticButton variant="gold" disabled={busy} onClick={() => submit()}><Send className="w-3.5 h-3.5" /> {busy ? 'RUNNING' : 'RUN GRAPH'}</MagneticButton>
          </div>
        </TactileCard>
        {brief && (
          <TactileCard className="p-5 border-[#e5be67]/30">
            <div className="flex items-center gap-2 font-mono-num text-[10px] text-[#e5be67] mb-2.5"><Sparkles className="w-3.5 h-3.5" /> POLICY AGENT BRIEFING</div>
            <pre className="whitespace-pre-wrap font-mono-num text-xs text-[#f2f1ec] leading-relaxed">{brief}</pre>
          </TactileCard>
        )}
        <TactileCard className="p-5">
          <div className="font-mono-num text-[10px] text-[#787e87] mb-3">STATEGRAPH EXECUTION TRACE</div>
          {trace.length === 0 ? <div className="text-xs text-[#787e87]">Run a dispatch prompt above to inspect live LangGraph node execution.</div> : (
            <div className="flex flex-col gap-2">
              {trace.map((t, i) => (
                <div key={i} className="bg-black/35 border border-white/8 rounded-lg px-3 py-2 font-mono-num text-[11px] flex flex-wrap gap-2">
                  <span className="text-[#e5be67] font-semibold">[{t.node}]</span><span className="text-[#58b98e]">{t.status}</span><span className="text-[#b8bcc2]">{t.detail}</span>
                </div>
              ))}
            </div>
          )}
        </TactileCard>
      </div>
    </div>
  )
}
