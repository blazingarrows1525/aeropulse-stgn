import { useState } from 'react'
import { requestDispatch, type Dispatch } from '../lib/api'
import { press } from '../lib/feedback'
import { Key } from '../ui/controls'

const ASK = [
  'Storm at ATL for 90 min. What happens to DL ATL to ORD?',
  'What is the best hour to fly DL ATL to ORD?',
  'Compare airline risk on DEN to LAX',
  'How is the model holding up in 2026 drift and Europe?',
  'How accurate is this?',
]
const NAME: Record<string, string> = {
  router: 'Question', weather: 'Weather', forecast: 'Forecast', best_hour: '24h window',
  compare: 'Airlines', ripple: 'Ripple', drift: 'Drift & EU', evidence: 'Evidence', brief: 'Brief',
}

interface Turn { q: string; res: Dispatch }

export function DispatchView({ onOpenForecast, onOpenNetwork }: {
  onOpenForecast: (r: { carrier?: string; origin?: string; dest?: string }) => void
  onOpenNetwork: (hub: string) => void
}) {
  const [q, setQ] = useState(ASK[0]), [busy, setBusy] = useState(false), [cur, setCur] = useState<Turn | null>(null)
  const [history, setHistory] = useState<Turn[]>([]), [err, setErr] = useState<string | null>(null), [copied, setCopied] = useState(false)

  const run = async (text: string) => {
    if (!text.trim() || busy) return
    setQ(text); setBusy(true); setErr(null)
    try {
      const res = await requestDispatch(text)
      const turn = { q: text, res }
      if (cur) setHistory((h) => [cur, ...h].slice(0, 6))
      setCur(turn); press('land')
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  const copyCur = () => {
    if (!cur) return
    navigator.clipboard?.writeText(`Q: ${cur.q}\n\n${cur.res.lines.join('\n')}`)
    setCopied(true); setTimeout(() => setCopied(false), 1600); press()
  }
  const dlCur = () => {
    if (!cur) return
    const md = `# AeroPulse Dispatch Brief\n\n**Query:** ${cur.q}\n\n` + cur.res.lines.map((l) => `- ${l}`).join('\n') + `\n\n## Trace\n` + cur.res.trace.map((t) => `- **${t.node}**: ${t.detail}`).join('\n')
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }))
    a.download = `aeropulse-dispatch-${cur.res.route.origin}-${cur.res.route.dest}.md`; a.click(); URL.revokeObjectURL(a.href); press()
  }

  return <main className="view ops">
    <section className="deck">
      <h1>Ask dispatch</h1>
      <p style={{ marginTop: 10 }}>Stateful LangGraph agent visiting only the tools your question needs: live METAR, forecast, 24h window, carrier ranking, ripple, 2026 drift, or audit evidence.</p>
      <form className="ask" onSubmit={(e) => { e.preventDefault(); run(q) }}>
        <input type="text" aria-label="Your question" value={q} maxLength={300} onChange={(e) => setQ(e.target.value)} style={{ fontFamily: 'var(--text)', fontWeight: 400 }} />
        <Key tone="go" type="submit" disabled={busy}>{busy ? 'Working…' : 'Ask'}</Key>
      </form>
      <div className="keys" style={{ marginTop: 12 }}>{ASK.map((t) => <Key key={t} small disabled={busy} onClick={() => run(t)}>{t}</Key>)}</div>
      <div aria-live="polite">
        {err && <p className="status bad" role="alert" style={{ marginTop: 16 }}>{err}</p>}
        {cur && <>
          <div className="brief">{cur.res.lines.map((l) => <p key={l} style={{ color: '#fff' }}>{l}</p>)}</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 12 }}>
            <button type="button" className="linkbtn" onClick={() => { press(); onOpenForecast(cur.res.route) }}>Open {cur.res.route.origin}→{cur.res.route.dest} in Forecast</button>
            <button type="button" className="linkbtn" onClick={() => { press(); onOpenNetwork(cur.res.route.origin) }}>See {cur.res.route.origin} ripple</button>
            <button type="button" className="linkbtn" onClick={copyCur}>{copied ? 'Copied' : 'Copy brief'}</button>
            <button type="button" className="linkbtn" onClick={dlCur}>Download .md</button>
          </div>
          <ol className="trace" aria-label="Steps taken">{cur.res.trace.map((t, i) => <li key={`${t.node}-${i}`} style={{ animationDelay: `${i * 75}ms` }}><b>{NAME[t.node] ?? t.node}</b><span>{t.detail}</span></li>)}</ol>
        </>}
        {history.length > 0 && <div className="hist" aria-label="Previous questions">
          {history.map((h, i) => <div key={i} className="item">
            <q>{h.q}</q>
            <p>{h.res.lines[0]}</p>
          </div>)}
        </div>}
      </div>
    </section>
  </main>
}
