import { useEffect, useMemo, useRef, useState } from 'react'
import { nextDeparture, requestCompareCarriers, requestDayCurve, requestForecast, type AirportNode, type CarrierComparison, type DayCurve, type Forecast } from '../lib/api'
import { press } from '../lib/feedback'
import { AIRLINES, reasons, signed } from '../lib/words'
import { Field, FlapRow, Key, Lever, Selector } from '../ui/controls'
import type { ApronWeather } from '../world/ApronScene'
import { fairSky, skyTarget } from '../world/Stage'
import { sunAtHour } from '../world/sky'

type Mode = 'live' | 'origin' | 'dest'
type Panel = 'why' | 'window' | 'airlines' | 'cost'
const VERDICT: Record<string, string> = { PROACTIVE_REBOOK_OR_HOLD: 'Plan for a late arrival', MONITOR_GATE_BUFFER: 'Watch it', PROCEED_NOMINAL: 'No action needed' }

export interface ForecastPreset { carrier?: string; origin?: string; dest?: string; n: number }

export function ForecastView({ airports, onWeather, preset }: { airports: AirportNode[]; onWeather: (w: ApronWeather) => void; preset?: ForecastPreset | null }) {
  const [carrier, setCarrier] = useState('DL'), [origin, setOrigin] = useState('ATL'), [dest, setDest] = useState('ORD'), [hour, setHour] = useState(17)
  const [landed, setLanded] = useState(true), [late, setLate] = useState(28), [turn, setTurn] = useState(55), [mode, setMode] = useState<Mode>('live')
  const [gateEnd, setGateEnd] = useState<'origin' | 'dest'>('origin'), [panel, setPanel] = useState<Panel>('why')
  const [fnCost, setFnCost] = useState(250), [fpCost, setFpCost] = useState(40)
  const [res, setRes] = useState<Forecast | null>(null), [curve, setCurve] = useState<DayCurve | null>(null), [comps, setComps] = useState<CarrierComparison | null>(null)
  const [err, setErr] = useState<string | null>(null), [busy, setBusy] = useState(true), [slow, setSlow] = useState(false), [ms, setMs] = useState<number | null>(null), [tries, setTries] = useState(0)
  const [copied, setCopied] = useState(false)
  const first = useRef(true), tz = (airports.find((a) => a.iata === origin) ?? airports[0]).tz
  const list = useMemo(() => [...airports].sort((a, b) => a.iata.localeCompare(b.iata)), [airports])

  useEffect(() => {
    if (!preset) return
    if (preset.carrier) setCarrier(preset.carrier)
    if (preset.origin) setOrigin((cur) => { const o = preset.origin!; if (o === (preset.dest ?? dest)) setDest(cur === o ? (o === 'ATL' ? 'ORD' : 'ATL') : cur); return o })
    if (preset.dest) setDest(preset.dest)
  }, [preset?.n]) // eslint-disable-line

  const baseBody = useMemo(() => ({
    carrier, origin, dest, departure_iso: nextDeparture(hour, tz), inbound_landed: landed, prior_leg_delay_min: late, turnaround_min: turn,
    use_live_weather: true, origin_storm_override: mode === 'origin', dest_storm_override: mode === 'dest', fn_cost_usd: fnCost, fp_cost_usd: fpCost,
  }), [carrier, origin, dest, hour, tz, landed, late, turn, mode, fnCost, fpCost])

  // Every change asks the model again. Nothing is estimated in the browser.
  useEffect(() => {
    const ctl = new AbortController(); setBusy(true); setErr(null)
    const wake = setTimeout(() => setSlow(true), 2500)
    const id = setTimeout(() => {
      const t0 = performance.now()
      requestForecast(baseBody, ctl.signal)
        .then((r) => { setRes(r); setMs(Math.round(performance.now() - t0)); setBusy(false); setSlow(false); press('land') })
        .catch((e) => { if (e.name !== 'AbortError') { setRes(null); setErr(e.message); setBusy(false); setSlow(false) } })
    }, first.current ? 0 : 280)
    first.current = false
    return () => { ctl.abort(); clearTimeout(id); clearTimeout(wake) }
  }, [baseBody, tries])

  // Lazy-fetch real 24h departure curve or carrier comparison only when that tab is opened.
  useEffect(() => {
    if (panel !== 'window') return
    const ctl = new AbortController()
    requestDayCurve(baseBody, ctl.signal).then(setCurve).catch(() => setCurve(null))
    return () => ctl.abort()
  }, [panel, baseBody])
  useEffect(() => {
    if (panel !== 'airlines') return
    const ctl = new AbortController()
    requestCompareCarriers(baseBody, ctl.signal).then(setComps).catch(() => setComps(null))
    return () => ctl.abort()
  }, [panel, baseBody])

  // The gate shows the weather the model was given — toggle between origin & destination.
  useEffect(() => {
    const w = gateEnd === 'dest' ? res?.dest_weather : res?.origin_weather
    const ts = w?.thunderstorm ? 1 : 0, low = w ? Math.min(1, Math.max(0, 1 - w.visibility_m / 7000)) : 0
    skyTarget.current = fairSky({
      sun: sunAtHour(hour), cover: w ? [0.12, 0.62, 0.9][w.sky_cover_oktas <= 1 ? 0 : w.sky_cover_oktas <= 5 ? 1 : 2] * (w.sky_cover_oktas <= 5 ? 0.85 : 1) : 0.5,
      storm: ts, base: 620, top: ts ? 2300 : 1050, scale: ts ? 2100 : 1500, haze: ts ? 0.12 : low * 0.85,
    })
    skyTarget.fog = 0.0016; skyTarget.drift = 0.004
    onWeather({ hour, rain: ts ? 1 : w?.rain ? 0.5 : 0, snow: w?.snow ? 0.7 : 0, wind: w?.wind_speed_ms ?? 3 })
  }, [res, hour, gateEnd, onWeather])
  useEffect(() => () => { skyTarget.fog = 0; skyTarget.drift = 0.012 }, [])

  const p = res?.prob_delay_15 ?? 0, tone = !res ? '' : p >= 0.48 ? 'warn' : p >= 0.28 ? 'note' : 'good'
  const why = res ? reasons(res) : [], top = Math.max(0.01, ...why.map(([, v]) => Math.abs(v)))
  const hh = `${String(Math.floor(hour)).padStart(2, '0')}:${hour % 1 ? '30' : '00'}`, dash = busy ? '' : '--'
  const pick = (which: 'o' | 'd') => (e: React.ChangeEvent<HTMLSelectElement>) => { press(); const v = e.target.value; if (which === 'o') { if (v === dest) setDest(origin); setOrigin(v) } else { if (v === origin) setOrigin(dest); setDest(v) } }

  const briefMd = () => res ? [
    `# AeroPulse Flight Forecast — ${carrier} ${origin} → ${dest}`,
    `- Departs: ${hh} ${origin} local | Inbound landed: ${landed ? 'yes' : 'no'} (${late}m late, ${turn}m turn)`,
    `- Delay ≥ 15 min probability: **${(p * 100).toFixed(1)}%** (${VERDICT[res.decision.action]})`,
    `- Typical arrival: **${signed(res.expected_delay_min)} min** | 80% CQR range: **${signed(res.cqr_80_interval[0])} to ${signed(res.cqr_80_interval[1])} min**`,
    `- Decision threshold: t*=${res.decision.optimal_threshold} (FN $${fnCost} / FP $${fpCost})`,
    `- Origin METAR (${origin}): ${res.origin_weather.flight_category} — ${res.origin_weather.raw_metar || res.weather_sources.origin}`,
    `- Dest METAR (${dest}): ${res.dest_weather.flight_category} — ${res.dest_weather.raw_metar || res.weather_sources.dest}`,
    `## Top Factors`,
    ...why.map(([n, v]) => `- ${n}: ${v > 0 ? '+' : ''}${v.toFixed(3)} logit`),
  ].join('\n') : ''

  const copyBrief = () => { navigator.clipboard?.writeText(briefMd()); setCopied(true); setTimeout(() => setCopied(false), 1600); press() }
  const dlBrief = () => {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([briefMd()], { type: 'text/markdown' }))
    a.download = `aeropulse-${carrier}-${origin}-${dest}.md`; a.click(); URL.revokeObjectURL(a.href); press()
  }

  // Quantile fan scale anchored dynamically so q10..q90 + zero line always fit.
  const q = res?.quantiles_min
  const qMin = q ? Math.min(-20, q.q10 - 5) : -20, qMax = q ? Math.max(45, q.q90 + 5) : 60
  const qp = (v: number) => `${Math.max(0, Math.min(100, ((v - qMin) / (qMax - qMin)) * 100))}%`
  const curHr = Math.floor(hour)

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
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 10 }}>
            <h2>{res ? VERDICT[res.decision.action] : 'Asking the model'}</h2>
            {ms != null && <span style={{ font: '400 11px var(--data)', color: 'var(--mist)' }}>{ms} ms</span>}
          </div>
          <p className="status">{busy ? (slow ? 'Waking the forecast server. First call can take a few seconds.' : 'Updating…') : 'Late = 15+ min after schedule. Click either airport below to view its weather at the gate.'}</p>

          <div className="subtabs" role="tablist" aria-label="Forecast detail" style={{ marginTop: 12 }}>
            {([['why', 'Reasons'], ['window', '24h window'], ['airlines', 'Airlines'], ['cost', 'Cost']] as [Panel, string][]).map(([id, label]) => (
              <button key={id} type="button" role="tab" aria-selected={panel === id} className="subtab" onClick={() => { press(); setPanel(id) }}>{label}</button>
            ))}
          </div>

          {panel === 'why' && <>
            {q && <div className="qfan" aria-label="Arrival delay quantiles">
              <div className="bar">
                <i className="outer" style={{ left: qp(q.q10), width: `calc(${qp(q.q90)} - ${qp(q.q10)})` }} />
                <i className="inner" style={{ left: qp(q.q25), width: `calc(${qp(q.q75)} - ${qp(q.q25)})` }} />
                <i className="zero" style={{ left: qp(0) }} title="On time" />
                <i className="med" style={{ left: qp(q.q50) }} title="Median" />
              </div>
              <div className="lbls"><span>q10 {signed(q.q10)}m</span><span>q50 {signed(q.q50)}m</span><span>q90 {signed(q.q90)}m</span></div>
            </div>}
            <ul className="why" aria-label="What moved this forecast">{why.map(([n, v]) => <li key={n}><span>{n}</span><span className="bar" title={v > 0 ? 'Raises the chance' : 'Lowers the chance'}><i className={v < 0 ? 'neg' : ''} style={v < 0 ? { right: '50%', width: `${(-v / top) * 50}%` } : { left: '50%', width: `${(v / top) * 50}%` }} /></span></li>)}</ul>
          </>}

          {panel === 'window' && (curve ? <div style={{ marginTop: 10 }}>
            <p style={{ fontSize: 13 }}>Safest: <b style={{ color: 'var(--ontime)' }}>{curve.best_hour.label} ({Math.round(curve.best_hour.prob_delay_15 * 100)}%)</b> · Worst: <b style={{ color: 'var(--late)' }}>{curve.worst_hour.label} ({Math.round(curve.worst_hour.prob_delay_15 * 100)}%)</b> · Swing {curve.swing_pp} pp</p>
            <div className="hbars" role="group" aria-label="24-hour delay probability">
              {curve.hours.map((h) => {
                const isBest = h.hour === curve.best_hour.hour, isWorst = h.hour === curve.worst_hour.hour, isCur = h.hour === curHr
                const maxP = Math.max(0.1, curve.worst_hour.prob_delay_15)
                return <button key={h.hour} type="button" title={`${h.label} local: ${Math.round(h.prob_delay_15 * 100)}% late (${signed(h.expected_delay_min)}m)`}
                  className={`hbar ${isBest ? 'best' : isWorst ? 'worst' : ''} ${isCur ? 'cur' : ''}`}
                  style={{ height: `${Math.max(8, (h.prob_delay_15 / maxP) * 100)}%` }}
                  onClick={() => { press('detent'); setHour(h.hour) }} />
              })}
            </div>
            <div className="haxis"><span>00:00</span><span>06:00</span><span>12:00</span><span>18:00</span><span>23:00</span></div>
          </div> : <p className="status" style={{ marginTop: 12 }}>Scoring all 24 departure hours on the server…</p>)}

          {panel === 'airlines' && (comps ? <div className="crows" style={{ marginTop: 10 }}>
            {comps.carriers.map((c) => {
              const col = c.prob_delay_15 >= 0.48 ? 'var(--late)' : c.prob_delay_15 >= 0.28 ? 'var(--sign)' : 'var(--ontime)'
              return <button key={c.carrier} type="button" className={`crow ${c.carrier === carrier ? 'cur' : ''}`} onClick={() => { press(); setCarrier(c.carrier) }}>
                <b>{c.carrier}</b>
                <span className="mini"><i style={{ width: `${Math.min(100, c.prob_delay_15 * 100)}%`, background: col }} /></span>
                <span style={{ textAlign: 'right', color: '#fff' }}>{Math.round(c.prob_delay_15 * 100)}%</span>
                <span style={{ textAlign: 'right' }}>{signed(c.expected_delay_min)}m</span>
              </button>
            })}
          </div> : <p className="status" style={{ marginTop: 12 }}>Comparing carriers on the server…</p>)}

          {panel === 'cost' && <div style={{ display: 'grid', gap: 11, marginTop: 12 }}>
            <Lever label="Cost of missing a late flight" value={fnCost} min={50} max={1500} step={25} show={`$${fnCost}`} onChange={setFnCost} />
            <Lever label="Cost of a false hold/rebook" value={fpCost} min={10} max={400} step={10} show={`$${fpCost}`} onChange={setFpCost} />
            {res?.decision && <dl className="facts" style={{ marginTop: 4 }}>
              <div><dt>Optimal action threshold</dt><dd>t* = {((res.decision.optimal_threshold ?? 0.14) * 100).toFixed(1)}%</dd></div>
              <div><dt>Expected cost if no action</dt><dd>${res.decision.expected_cost_delay_usd?.toFixed(0) ?? '—'}</dd></div>
              <div><dt>Expected cost if holding</dt><dd>${res.decision.expected_cost_hold_usd?.toFixed(0) ?? '—'}</dd></div>
            </dl>}
          </div>}

          {res && <div className="wxpair">
            {([['origin', origin, res.origin_weather, res.weather_sources.origin], ['dest', dest, res.dest_weather, res.weather_sources.dest]] as const).map(([side, code, w, src]) => (
              <button key={side} type="button" className="wxchip" aria-pressed={gateEnd === side} onClick={() => { press(); setGateEnd(side) }}>
                <strong><span>{side === 'origin' ? 'DEP' : 'ARR'} {code}</span><span className={`cat ${w.flight_category}`}>{w.flight_category}</span></strong>
                <span>{Math.round(w.wind_speed_ms * 1.944)} kt · {Math.min(10, Math.round(w.visibility_m / 1609))} mi · {Math.round(w.temp_c)}°C</span>
                <span style={{ opacity: 0.72 }}>{src === 'simulated_storm' ? 'Simulated storm' : src === 'live_noaa_metar' ? 'Live NOAA METAR' : 'Calm default'}</span>
              </button>
            ))}
          </div>}

          {res && <div className="metafoot">
            <span>{res.model_info?.served ?? 'serve_xgb'} · {res.model_info?.features ?? 68} live feats</span>
            <span style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="linkbtn" onClick={copyBrief}>{copied ? 'Copied' : 'Copy'}</button>
              <button type="button" className="linkbtn" onClick={dlBrief}>.md</button>
            </span>
          </div>}
        </>}
      </div>
    </section>
  </main>
}
