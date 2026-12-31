import type { Core } from '../lib/api'
import { press } from '../lib/feedback'
import type { Mark } from '../world/RunwayScene'

export function evidenceMarks(c: Core): Mark[] {
  const s = c.scores
  return [
    { id: 'honest15', label: '2015 notebook, corrected', auc: c.legacy.honest, tone: 'base' },
    { id: 't2h', label: 'Two hours ahead', auc: s.t2h.roc_auc, tone: 'ours' },
    { id: 'live', label: 'Live forecast', auc: s.serve.roc_auc, tone: 'ours' },
    { id: 'stack', label: 'Full research stack', auc: s.stack_full.roc_auc, tone: 'ours' },
    { id: 'leaked', label: '2015 notebook, as published', auc: c.legacy.leaked, tone: 'void' },
  ]
}

const TEXT: Record<string, (c: Core) => string> = {
  honest15: () => 'The notebook this project began from, with the information it could not have had removed. A coin toss scores 0.500.',
  t2h: () => 'Only the timetable, past performance and weather from three hours before departure. An earlier version scored higher here because it could see whether the inbound aircraft had landed; that is fixed.',
  live: (c) => `What answers on the Forecast page. It leaves out network signals that have no live feed, so it scores below the research stack. Its 8-in-10 range held for ${(c.scores.serve_intervals.coverage_80 * 100).toFixed(0)}% of 2025 flights.`,
  stack: (c) => `Gradient-boosted trees and neural networks combined, with a graph network's view of 100 airports. The largest members trained on ${(c.scores.data.train_rows / 1e6).toFixed(0)} million flights.`,
  leaked: () => 'Closed runway. This score used the actual departure delay, which is only known after the aircraft has left. It is shown so nobody mistakes it for a result.',
}

export function EvidenceView({ core, focus, onFocus }: { core: Core; focus: string; onFocus: (id: string) => void }) {
  const marks = evidenceMarks(core), m = marks.find((x) => x.id === focus)!, d = core.scores.data
  const landed = { t2h: core.scores.t2h, live: core.scores.serve, stack: core.scores.stack_full }[focus]?.roc_auc_inbound_landed
  return <main className="view proof">
    <section className="deck">
      <h1>How good is it?</h1>
      <p style={{ marginTop: 10 }}>The runway is the scale: further along is a better score, tested on {d.test_rows.toLocaleString()} flights from 2025.</p>
      <div className="keys" role="group" aria-label="Go to a result" style={{ marginTop: 14, flexDirection: 'column' }}>
        {marks.map((x) => <button key={x.id} type="button" className="key small" aria-pressed={x.id === focus} style={{ justifyContent: 'space-between' }} onPointerDown={() => press()} onClick={() => onFocus(x.id)}><span>{x.label}</span><span>{x.auc.toFixed(3)}</span></button>)}
      </div>
      <div aria-live="polite"><p className="finding"><b>{m.label}</b>{TEXT[focus](core)}</p>
        {landed && <p className="finding"><b>The harder question</b>{Math.round(d.inbound_not_landed_share * 100)}% of flights are easy calls, because the aircraft is not there at departure time. Without them the score is {landed.toFixed(3)}.</p>}</div>
    </section>
  </main>
}
