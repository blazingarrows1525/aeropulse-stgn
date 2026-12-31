import { useState } from 'react'
import { requestDispatch, type Dispatch } from '../lib/api'
import { press } from '../lib/feedback'
import { Key } from '../ui/controls'

const ASK = ['Storm at ATL for 90 min. What happens to DL ATL to ORD?', 'Should I hold UA DEN to JFK with 45 min inbound delay?', 'How far does a 120 min delay at ORD spread?', 'How accurate is this?']
const NAME: Record<string, string> = { router: 'Question', weather: 'Weather', forecast: 'Forecast', ripple: 'Ripple', evidence: 'Evidence', brief: 'Brief' }

export function DispatchView() {
  const [q, setQ] = useState(ASK[0]), [busy, setBusy] = useState(false), [res, setRes] = useState<Dispatch | null>(null), [err, setErr] = useState<string | null>(null)
  const run = async (text: string) => {
    if (!text.trim() || busy) return
    setQ(text); setBusy(true); setErr(null); setRes(null)
    try { setRes(await requestDispatch(text)); press('land') } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  return <main className="view ops">
    <section className="deck">
      <h1>Ask dispatch</h1>
      <p style={{ marginTop: 10 }}>Ask about a flight, a hub or the model. Each answer is assembled from the live forecast, current airport weather and saved test results.</p>
      <form className="ask" onSubmit={(e) => { e.preventDefault(); run(q) }}>
        <input type="text" aria-label="Your question" value={q} maxLength={300} onChange={(e) => setQ(e.target.value)} style={{ fontFamily: 'var(--text)', fontWeight: 400 }} />
        <Key tone="go" type="submit" disabled={busy}>{busy ? 'Working…' : 'Ask'}</Key>
      </form>
      <div className="keys" style={{ marginTop: 12 }}>{ASK.map((t) => <Key key={t} small disabled={busy} onClick={() => run(t)}>{t}</Key>)}</div>
      <div aria-live="polite">
        {err && <p className="status bad" role="alert" style={{ marginTop: 16 }}>{err}</p>}
        {res && <><div className="brief">{res.lines.map((l) => <p key={l} style={{ color: '#fff' }}>{l}</p>)}</div>
          <ol className="trace" aria-label="Steps taken">{res.trace.map((t, i) => <li key={t.node} style={{ animationDelay: `${i * 90}ms` }}><b>{NAME[t.node] ?? t.node}</b><span>{t.detail}</span></li>)}</ol></>}
      </div>
    </section>
  </main>
}
