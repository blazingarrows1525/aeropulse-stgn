import { useEffect, useMemo, useState } from 'react'
import type { Core } from '../lib/api'
import { press } from '../lib/feedback'
import { Field, Key, Lever, Selector } from '../ui/controls'
import type { Pins } from '../world/NetworkScene'
import { isLower48 } from '../world/geo'

export function NetworkView({ core, onPins, picked }: { core: Core; onPins: (p: Pins) => void; picked: { iata: string; n: number } | null }) {
  const [mode, setMode] = useState<'ripple' | 'replay'>('ripple'), [hub, setHub] = useState('ATL'), [sev, setSev] = useState(120), [hz, setHz] = useState('h+3h'), [pulse, setPulse] = useState(1)
  const [day, setDay] = useState(0), [hour, setHour] = useState(20), [play, setPlay] = useState(false), [note, setNote] = useState('')
  const hubs = core.ripples.hubs, frames = core.replays[day].frames, frame = frames[hour], onMap = useMemo(() => new Set(core.airports.filter(isLower48).map((a) => a.iata)), [core])
  useEffect(() => { if (!picked) return
    if (mode === 'ripple') { if (hubs.includes(picked.iata)) { setHub(picked.iata); setPulse((p) => p + 1); setNote('') } else setNote(`${picked.iata} is not one of the 25 hubs in this study.`); press() } }, [picked]) // eslint-disable-line
  useEffect(() => { if (!play) return; const id = setInterval(() => setHour((h) => (h + 1) % frames.length), 650); return () => clearInterval(id) }, [play, frames.length])

  const spread = useMemo(() => core.ripples.shockwaves[String(sev)][hub][hz].filter((x) => x.iata !== hub && onMap.has(x.iata)).sort((a, b) => b.delta_delay_min - a.delta_delay_min), [core, sev, hub, hz, onMap])
  const now = useMemo(() => core.airports.map((a, i) => ({ iata: a.iata, v: frame.del15[i] * 100, cat: frame.fcat[i], rank: a.pagerank })).filter((x) => onMap.has(x.iata)), [core, frame, onMap])
  const top = spread[0]?.delta_delay_min ?? 1
  useEffect(() => {
    if (mode === 'ripple') onPins({ value: { ...Object.fromEntries(spread.map((x) => [x.iata, x.delta_delay_min])), [hub]: top }, max: Math.max(top, 0.1), labels: spread.slice(0, 5).map((x) => x.iata), hub, pulse, unit: ' min' })
    else onPins({ value: Object.fromEntries(now.map((x) => [x.iata, x.v])), max: 100, category: Object.fromEntries(now.map((x) => [x.iata, x.cat])), labels: [...now].filter((x) => x.rank > 0.012).sort((a, b) => b.v - a.v).slice(0, 5).map((x) => x.iata), pulse, unit: '%' })
  }, [mode, spread, now, hub, top, pulse, onPins])

  const at = new Date(frame.ts), worst = [...now].filter((x) => x.rank > 0.012).sort((a, b) => b.v - a.v).slice(0, 5)
  return <main className="view net">
    <section className="deck">
      <h1>{mode === 'ripple' ? 'Delay a hub' : 'Replay a bad day'}</h1>
      <Selector label="Show" value={mode} options={[{ value: 'ripple', text: 'How delay spreads' }, { value: 'replay', text: 'Real 2025 storms' }]} onChange={(v) => { setMode(v); setPlay(false) }} />
      {mode === 'ripple' ? <>
        <Field label="Hub, or tap a pin on the map"><select value={hub} onChange={(e) => { press(); setHub(e.target.value); setPulse((p) => p + 1); setNote('') }}>{hubs.filter((h) => onMap.has(h)).map((h) => <option key={h}>{h}</option>)}</select></Field>
        <Selector label="Hold every departure for" value={sev} options={[30, 60, 120].map((v) => ({ value: v, text: `${v} min` }))} onChange={(v) => { setSev(v); setPulse((p) => p + 1) }} />
        <Selector label="Look ahead" value={hz} options={[['h+1h', '1 hour'], ['h+3h', '3 hours'], ['h+6h', '6 hours']].map(([value, text]) => ({ value, text }))} onChange={(v) => { setHz(v); setPulse((p) => p + 1) }} />
        <div><p>Extra delay elsewhere, from the graph model:</p>
          <ol className="rank" style={{ marginTop: 10 }}>{spread.slice(0, 4).map((x) => <li key={x.iata}><b>{x.iata}</b><span className="track"><i style={{ width: `${(x.delta_delay_min / top) * 100}%` }} /></span><span>{x.delta_delay_min.toFixed(1)} min</span></li>)}</ol></div>
        <p className="status">{note || `${hub} itself is at ${core.ripples.shockwaves[String(sev)][hub][hz].find((x) => x.iata === hub)!.delta_delay_min.toFixed(0)} min, off this scale.`}</p>
      </> : <>
        <Selector label="Day" value={day} options={core.replays.map((r, i) => ({ value: i, text: new Date(`${r.date}T12:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' }) }))} onChange={(v) => { setDay(v); setHour(0); setPlay(true) }} />
        <Lever label="Time" value={hour} min={0} max={frames.length - 1} show={`${at.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })} ${at.toISOString().slice(11, 16)} UTC`} onChange={(v) => { setPlay(false); setHour(v) }} />
        <div className="keys"><Key small aria-pressed={play} onClick={() => setPlay((v) => !v)}>{play ? 'Pause' : 'Play 48 hours'}</Key></div>
        <div><p>{Math.round(frame.nas_del15 * 100)}% of departures nationwide this hour went on to arrive late. Worst large hubs:</p>
          <ol className="rank" style={{ marginTop: 10 }}>{worst.map((x) => <li key={x.iata}><b>{x.iata}</b><span className="track"><i style={{ width: `${x.v}%` }} /></span><span>{x.v.toFixed(0)}% late</span></li>)}</ol></div>
        <p className="status">Pin bases show conditions: <span className="cat VFR">VFR</span> <span className="cat MVFR">MVFR</span> <span className="cat IFR">IFR</span> <span className="cat LIFR">LIFR</span></p>
      </>}
      <div className="scale"><div className="ramp" /><div className="ends"><span>{mode === 'ripple' ? 'No change' : '0% late'}</span><span>{mode === 'ripple' ? `${top.toFixed(1)} min added` : '100% late'}</span></div></div>
    </section>
  </main>
}
