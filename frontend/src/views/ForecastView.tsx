import { useEffect, useMemo, useRef, useState } from 'react'
import { nextDeparture, requestForecast, type AirportNode, type Forecast } from '../lib/api'
import { press } from '../lib/feedback'
import { AIRLINES, reasons, signed } from '../lib/words'
import { Field, FlapRow, Key, Lever, Selector } from '../ui/controls'
import type { ApronWeather } from '../world/ApronScene'
import { fairSky, skyTarget } from '../world/Stage'
import { sunAtHour } from '../world/sky'

type Mode = 'live' | 'origin' | 'dest'
const VERDICT: Record<string, string> = { PROACTIVE_REBOOK_OR_HOLD: 'Plan for a late arrival', MONITOR_GATE_BUFFER: 'Watch it', PROCEED_NOMINAL: 'No action needed' }

export function ForecastView({ airports, onWeather }: { airports: AirportNode[]; onWeather: (w: ApronWeather) => void }) {
  const [carrier, setCarrier] = useState('DL'), [origin, setOrigin] = useState('ATL'), [dest, setDest] = useState('ORD'), [hour, setHour] = useState(17)
  const [landed, setLanded] = useState(true), [late, setLate] = useState(28), [turn, setTurn] = useState(55), [mode, setMode] = useState<Mode>('live')
  const [res, setRes] = useState<Forecast | null>(null), [err, setErr] = useState<string | null>(null), [busy, setBusy] = useState(true), [slow, setSlow] = useState(false), [tries, setTries] = useState(0)
  const first = useRef(true), tz = airports.find((a) => a.iata === origin)!.tz
  const list = useMemo(() => [...airports].sort((a, b) => a.iata.localeCompare(b.iata)), [airports])

  // Every change asks the model again. Nothing is estimated in the browser.
  useEffect(() => {
    const ctl = new AbortController(); setBusy(true); setErr(null)
    const wake = setTimeout(() => setSlow(true), 2500)
    const id = setTimeout(() => {
      requestForecast({
        carrier, origin, dest, departure_iso: nextDeparture(hour, tz), inbound_landed: landed, prior_leg_delay_min: late, turnaround_min: turn,
        use_live_weather: true, origin_storm_override: mode === 'origin', dest_storm_override: mode === 'dest',
      }, ctl.signal).then((r) => { setRes(r); setBusy(false); setSlow(false); press('land') })
        .catch((e) => { if (e.name !== 'AbortError') { setRes(null); setErr(e.message); setBusy(false); setSlow(false) } })
    }, first.current ? 0 : 320)
    first.current = false
    return () => { ctl.abort(); clearTimeout(id); clearTimeout(wake) }
  }, [carrier, origin, dest, hour, tz, landed, late, turn, mode, tries])

  // The gate shows the weather the model was given.
  useEffect(() => {
    const w = res?.origin_weather, ts = w?.thunderstorm ? 1 : 0, low = w ? Math.min(1, Math.max(0, 1 - w.visibility_m / 7000)) : 0
    skyTarget.current = fairSky({
      sun: sunAtHour(hour), cover: w ? [0.12, 0.62, 0.9][w.sky_cover_oktas <= 1 ? 0 : w.sky_cover_oktas <= 5 ? 1 : 2] * (w.sky_cover_oktas <= 5 ? 0.85 : 1) : 0.5,
      storm: ts, base: 620, top: ts ? 2300 : 1050, scale: ts ? 2100 : 1500, haze: ts ? 0.12 : low * 0.85,
    })
    skyTarget.fog = 0.0016; skyTarget.drift = 0.004
    onWeather({ hour, rain: ts ? 1 : w?.rain ? 0.5 : 0, snow: w?.snow ? 0.7 : 0, wind: w?.wind_speed_ms ?? 3 })
  }, [res, hour, onWeather])
  useEffect(() => () => { skyTarget.fog = 0; skyTarget.drift = 0.012 }, [])

  const p = res?.prob_delay_15 ?? 0, tone = !res ? '' : p >= 0.48 ? 'warn' : p >= 0.28 ? 'note' : 'good', why = res ? reasons(res) : [], top = Math.max(0.01, ...why.map(([, v]) => Math.abs(v)))
  const hh = `${String(Math.floor(hour)).padStart(2, '0')}:${hour % 1 ? '30' : '00'}`, dash = busy ? '' : '--'
  const pick = (which: 'o' | 'd') => (e: React.ChangeEvent<HTMLSelectElement>) => { press(); const v = e.target.value; if (which === 'o') { if (v === dest) setDest(origin); setOrigin(v) } else { if (v === origin) setOrigin(dest); setDest(v) } }
  return <main className="view gate">
    <form className="deck" onSubmit={(e) => e.preventDefault()}>
      <h1>Forecast a flight</h1>
      <Field label="Airline"><select value={carrier} onChange={(e) => { press(); setCarrier(e.target.value) }}>{AIRLINES.map(([c, n]) => <option key={c} value={c}>{c} {n}</option>)}</select></Field>
      <div className="pair">
        <Field label="From"><select value={origin} onChange={pick('o')}>{list.map((a) => <option key={a.iata} value={a.iata}>{a.iata} {a.city.split(',')[0]}</option>)}</select></Field>
        <Field label="To"><select value={dest} onChange={pick('d')}>{list.map((a) => <option key={a.iata} value={a.iata}>{a.iata} {a.city.split(',')[0]}</option>)}</select></Field>
      </div>
      <Lever label={`Departs, ${origin} time`} value={hour} min={0} max={23.5} step={0.5} show={hh} onChange={setHour} />
      <Selector label="Inbound aircraft" value={landed ? 1 : 0} options={[{ value: 1, text: 'On the ground' }, { value: 0, text: 'Not landed yet' }]} onChange={(v) => setLanded(v === 1)} />
      <Lever label="Inbound arrived late by" value={late} min={0} max={180} show={`${late} min`} onChange={setLate} disabled={!landed} />
      <Lever label="Scheduled ground time" value={turn} min={25} max={180} step={5} show={`${turn} min`} onChange={setTurn} disabled={!landed} />
      <Selector<Mode> label="Weather" value={mode} options={[{ value: 'live', text: 'Live now' }, { value: 'origin', text: `Storm ${origin}` }, { value: 'dest', text: `Storm ${dest}` }]} onChange={setMode} />
    </form>
    <section className="out" aria-live="polite" aria-busy={busy}>
      <div className="board">
        <FlapRow label="Flight" text={`${carrier} ${origin} ${dest}`} width={10} />
        <FlapRow label="Departs" text={hh} width={10} tone="note" />
        <FlapRow label="Chance late" text={res ? `${Math.round(p * 100)}%` : dash} width={4} tone={tone} size={46} />
        <FlapRow label="Arrival" text={res ? `${signed(res.expected_delay_min)} MIN` : dash} width={10} />
        <FlapRow label="Likely range" text={res ? `${signed(res.cqr_80_interval[0])} ${signed(res.cqr_80_interval[1])}` : dash} width={10} />
      </div>
      <div className="deck">
        {err ? <><p className="status bad" role="alert">{err}</p><div className="keys"><Key small onClick={() => setTries((n) => n + 1)}>Try again</Key></div></> : <>
          <h2>{res ? VERDICT[res.decision.action] : 'Asking the model'}</h2>
          <p className="status">{busy ? (slow ? 'Waking the forecast server. The first request can take a few seconds.' : 'Updating…') : 'Late means 15 or more minutes after schedule. 8 in 10 arrivals fall in the likely range.'}</p>
          <ul className="why" aria-label="What moved this forecast">{why.map(([n, v]) => <li key={n}><span>{n}</span><span className="bar" title={v > 0 ? 'Raises the chance' : 'Lowers the chance'}><i className={v < 0 ? 'neg' : ''} style={v < 0 ? { right: '50%', width: `${(-v / top) * 50}%` } : { left: '50%', width: `${(v / top) * 50}%` }} /></span></li>)}</ul>
          {res && <p className="metar" style={{ marginTop: 14 }}><span className={`cat ${res.origin_weather.flight_category}`}>{res.origin_weather.flight_category}</span> {res.weather_sources.origin === 'simulated_storm' ? `Simulated thunderstorm at ${origin}` : res.weather_sources.origin === 'live_noaa_metar' ? res.origin_weather.raw_metar.replace(/^METAR /, '').split(' RMK')[0] : `No current report from ${origin}; calm weather assumed`}</p>}
        </>}
      </div>
    </section>
  </main>
}
