import { useEffect } from 'react'
import type { Scores } from '../lib/api'
import type { Shot } from '../world/CruiseScene'
import { fairSky, skyTarget, stage } from '../world/Stage'
import { Key } from '../ui/controls'
import type { View } from '../App'

export const HOME_SHOTS: Shot[] = [
  { at: 0.00, pos: [44, 1.6, 36], look: [-7.5, 8.6, 3.5], fov: 37 },
  { at: 0.256, pos: [31, -2.2, 27], look: [8.4, -0.6, 1.5], fov: 34, copy: 1 },
  { at: 0.494, pos: [-52, 9, 40], look: [-1, 0.5, 0], fov: 36, copy: -1 },
  { at: 0.732, pos: [6, 88, 30], look: [-1, 0, 0], fov: 34, copy: 1 },
  { at: 0.969, pos: [-58, 3.5, -26], look: [-1, 2.2, 0], fov: 35, copy: -1 },
  { at: 1.00, pos: [-58, 3.5, -26], look: [-1, 2.2, 0], fov: 35, copy: -1 },
]

const pct = (v: number) => `${Math.round(v * 100)}%`
function Compare({ rows }: { rows: [string, number, string, string][] }) {
  return <dl className="compare">{rows.map(([t, v, s, c]) => <div key={t}><dt>{t}</dt><dd>{s}</dd><div className="rule"><i style={{ width: `${v * 100}%`, '--fill': c } as React.CSSProperties} /></div></div>)}</dl>
}

export function Home({ scores, gpuZoo, extensions, go }: { scores: Scores; gpuZoo?: any; extensions?: any; go: (v: View) => void }) {
  useEffect(() => {
    const on = () => { const h = document.documentElement.scrollHeight - innerHeight; stage.scroll = h > 0 ? scrollY / h : 0
      const w = Math.max(0, 1 - Math.abs(stage.scroll - 0.494) / 0.15)
      skyTarget.current = fairSky({ cover: 0.6 + w * 0.3, storm: w * 0.5, haze: w * 0.3, top: -120 + w * 55 }) }
    on(); addEventListener('scroll', on, { passive: true }); addEventListener('resize', on)
    return () => { removeEventListener('scroll', on); removeEventListener('resize', on); stage.scroll = 0 }
  }, [])
  const d = scores.data
  const best = gpuZoo?.stack_v5 && gpuZoo.stack_v5.roc_auc > scores.stack_full.roc_auc ? gpuZoo.stack_v5 : scores.stack_full
  const live = scores.serve
  const rwRows = extensions?.rwcitek_drift_2025_2026?.operated_rows
  const euRows = extensions?.europe_2023_2025?.total_rows
  const extraLine = rwRows && euRows ? ` Stress-tested on ${(rwRows / 1e6).toFixed(1)}M more US flights through May 2026 and benchmarked across ${(euRows / 1e6).toFixed(1)}M European flights.` : ''
  return <main>
    <section className="leg first"><div>
      <h1>Know it's late before it leaves</h1>
      <p>AeroPulse forecasts US flight delays before departure, from the aircraft flying in, the weather at both ends and how that route usually runs.</p>
      <div className="keys"><Key tone="go" onClick={() => go('forecast')}>Forecast a flight</Key><Key onClick={() => go('network')}>See the network</Key></div>
    </div></section>
    <section className="leg right"><div className="deck">
      <h2>Most delays arrive with the aircraft</h2>
      <p>The plane you are waiting for is usually finishing another flight. Whether it has landed by your departure time tells you more than anything else.</p>
      <Compare rows={[['Late when the inbound had not landed', d.late_rate_inbound_not_landed, pct(d.late_rate_inbound_not_landed), 'var(--late)'], ['Late when it had', d.late_rate_inbound_landed, pct(d.late_rate_inbound_landed), 'var(--sign)']]} />
    </div></section>
    <section className="leg"><div className="deck">
      <h2>Low cloud makes delays half again as likely</h2>
      <p>Across 42.8 million flights, the late rate climbs from 18% to 28% as cloud and visibility come down. The forecast reads the current report from both airports.</p>
      <Compare rows={[['Late in clear conditions', 0.183, '18%', 'var(--vfr)'], ['Late in marginal conditions', 0.204, '20%', 'var(--mvfr)'], ['Late on instruments', 0.267, '27%', 'var(--ifr)'], ['Late in very low cloud or fog', 0.278, '28%', 'var(--lifr)']]} />
    </div></section>
    <section className="leg right"><div className="deck">
      <h2>One bad hour in Atlanta reaches the coast</h2>
      <p>A graph neural network trained on 100 airports estimates how a hold at one hub spreads over six hours. Inspect ripples, 2025 storms, learned corridors and live NOAA weather across 40 US hubs.</p>
      <div className="keys"><Key onClick={() => go('network')}>Open the network</Key></div>
    </div></section>
    <section className="leg"><div className="deck">
      <h2>Tested on flights it had never seen</h2>
      <p>Trained on {(d.train_rows / 1e6).toFixed(0)} million flights up to June 2024, scored on {d.test_rows.toLocaleString()} from 2025. The research stack reaches {(best.roc_auc * 100).toFixed(1)}% ROC-AUC ({(best.roc_auc_inbound_landed * 100).toFixed(1)}% once inbound has landed); the live forecast manages {pct(live.roc_auc)}.{extraLine}</p>
      <div className="keys"><Key tone="go" onClick={() => go('forecast')}>Forecast a flight</Key><Key onClick={() => go('evidence')}>Check the evidence</Key></div>
    </div></section>
  </main>
}
