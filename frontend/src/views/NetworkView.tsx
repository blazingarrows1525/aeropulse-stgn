import { useEffect, useMemo, useState } from 'react'
import { fetchLiveFlights, fetchWeatherBoard, type Core, type LiveAircraft, type WeatherBoard } from '../lib/api'
import { press } from '../lib/feedback'
import { Field, Key, Lever, Selector } from '../ui/controls'
import type { LearnedEdge, Pins } from '../world/NetworkScene'
import { isLower48 } from '../world/geo'

type NetMode = 'ripple' | 'replay' | 'live'

export function NetworkView({
  core, onPins, picked, onLearnedEdges, onLiveAircraft, onForecastFrom, focusHub,
}: {
  core: Core; onPins: (p: Pins) => void; picked: { iata: string; n: number } | null
  onLearnedEdges: (e: LearnedEdge[]) => void; onLiveAircraft: (a: LiveAircraft[]) => void
  onForecastFrom: (iata: string) => void; focusHub?: { hub: string; n: number } | null
}) {
  const [mode, setMode] = useState<NetMode>('ripple'), [hub, setHub] = useState('ATL'), [sev, setSev] = useState(120), [hz, setHz] = useState('h+3h'), [pulse, setPulse] = useState(1)
  const [day, setDay] = useState(0), [hour, setHour] = useState(20), [play, setPlay] = useState(false), [note, setNote] = useState('')
  const [selected, setSelected] = useState<string>('ATL'), [showLearned, setShowLearned] = useState(false), [showLiveAc, setShowLiveAc] = useState(false)
  const [wxBoard, setWxBoard] = useState<WeatherBoard | null>(null), [wxBusy, setWxBusy] = useState(false), [wxErr, setWxErr] = useState('')
  const [acNote, setAcNote] = useState('')
  const hubs = core.ripples.hubs, frames = core.replays[day].frames, frame = frames[hour]
  const onMap = useMemo(() => new Set(core.airports.filter(isLower48).map((a) => a.iata)), [core])
  const apBy = useMemo(() => new Map(core.airports.map((a) => [a.iata, a])), [core])

  useEffect(() => {
    if (!focusHub?.hub || !onMap.has(focusHub.hub)) return
    setMode('ripple'); setSelected(focusHub.hub)
    if (hubs.includes(focusHub.hub)) { setHub(focusHub.hub); setPulse((p) => p + 1) }
  }, [focusHub?.n]) // eslint-disable-line

  useEffect(() => {
    if (!picked) return
    setSelected(picked.iata); press()
    if (mode === 'ripple') {
      if (hubs.includes(picked.iata)) { setHub(picked.iata); setPulse((p) => p + 1); setNote('') }
      else setNote(`${picked.iata} is shown in the dossier below (ripple study covers the 25 busiest hubs).`)
    }
  }, [picked]) // eslint-disable-line

  useEffect(() => { if (!play) return; const id = setInterval(() => setHour((h) => (h + 1) % frames.length), 650); return () => clearInterval(id) }, [play, frames.length])

  // Toggle learned Graph WaveNet adjacency corridors
  useEffect(() => {
    if (!showLearned || !core.learnedAdj?.top_couplings) { onLearnedEdges([]); return }
    onLearnedEdges(core.learnedAdj.top_couplings.map((e: any) => ({ source: e.source, target: e.target, weight: e.weight })).filter((e: LearnedEdge) => onMap.has(e.source) && onMap.has(e.target)))
  }, [showLearned, core.learnedAdj, onLearnedEdges, onMap])

  // Fetch live NOAA METAR board when live mode opens
  useEffect(() => {
    if (mode !== 'live') return
    const ctl = new AbortController(); setWxBusy(true); setWxErr('')
    fetchWeatherBoard(40, ctl.signal)
      .then((b) => { setWxBoard(b); setWxBusy(false) })
      .catch((e) => { if (e.name !== 'AbortError') { setWxErr(e.message); setWxBusy(false) } })
    return () => ctl.abort()
  }, [mode])

  // Optional live OpenSky aircraft toggle
  useEffect(() => {
    if (!showLiveAc || mode !== 'live') { onLiveAircraft([]); setAcNote(''); return }
    let on = true
    fetchLiveFlights().then((rows) => {
      if (!on) return
      onLiveAircraft(rows)
      setAcNote(rows.length ? `${rows.length} live airborne ADS-B tracks` : 'OpenSky returned 0 tracks (anonymous rate limit).')
    })
    return () => { on = false }
  }, [showLiveAc, mode, onLiveAircraft])

  const spread = useMemo(() => core.ripples.shockwaves[String(sev)][hub][hz].filter((x) => x.iata !== hub && onMap.has(x.iata)).sort((a, b) => b.delta_delay_min - a.delta_delay_min), [core, sev, hub, hz, onMap])
  const now = useMemo(() => core.airports.map((a, i) => ({ iata: a.iata, v: frame.del15[i] * 100, cat: frame.fcat[i], rank: a.pagerank })).filter((x) => onMap.has(x.iata)), [core, frame, onMap])
  const top = spread[0]?.delta_delay_min ?? 1

  useEffect(() => {
    if (mode === 'ripple') {
      onPins({ value: { ...Object.fromEntries(spread.map((x) => [x.iata, x.delta_delay_min])), [hub]: top }, max: Math.max(top, 0.1), labels: spread.slice(0, 5).map((x) => x.iata), hub, pulse, unit: ' min', selected })
    } else if (mode === 'replay') {
      onPins({ value: Object.fromEntries(now.map((x) => [x.iata, x.v])), max: 100, category: Object.fromEntries(now.map((x) => [x.iata, x.cat])), labels: [...now].filter((x) => x.rank > 0.012).sort((a, b) => b.v - a.v).slice(0, 5).map((x) => x.iata), pulse, unit: '%', selected })
    } else if (wxBoard) {
      const vals = Object.fromEntries(wxBoard.airports.map((w) => [w.iata, Math.max(w.wind_kt, w.gust_kt || 0) + (w.thunderstorm ? 25 : 0) + w.fcat_ord * 8]))
      const cats = Object.fromEntries(wxBoard.airports.map((w) => [w.iata, w.fcat_ord]))
      const labels = [...wxBoard.airports].sort((a, b) => (vals[b.iata] ?? 0) - (vals[a.iata] ?? 0)).slice(0, 5).map((w) => w.iata)
      onPins({ value: vals, max: Math.max(35, ...Object.values(vals)), category: cats, labels, pulse, unit: ' kt+', selected })
    }
  }, [mode, spread, now, wxBoard, hub, top, pulse, selected, onPins])

  const at = new Date(frame.ts), worst = [...now].filter((x) => x.rank > 0.012).sort((a, b) => b.v - a.v).slice(0, 5)
  const selAp = apBy.get(selected), selWx = wxBoard?.airports.find((w) => w.iata === selected)
  const selRoutes = useMemo(() => core.routes.filter((r) => r.origin === selected).sort((a, b) => b.flights - a.flights).slice(0, 3), [core.routes, selected])

  return <main className="view net">
    <section className="deck">
      <h1>{mode === 'ripple' ? 'Delay a hub' : mode === 'replay' ? 'Replay a bad day' : 'Live US airspace'}</h1>
      <Selector<NetMode> label="Show" value={mode} options={[{ value: 'ripple', text: 'Ripple' }, { value: 'replay', text: '2025 storms' }, { value: 'live', text: 'Live weather' }]} onChange={(v) => { setMode(v); setPlay(false) }} />

      {mode === 'ripple' && <>
        <Field label="Hub, or tap any pin"><select value={hub} onChange={(e) => { press(); setHub(e.target.value); setSelected(e.target.value); setPulse((p) => p + 1); setNote('') }}>{hubs.filter((h) => onMap.has(h)).map((h) => <option key={h}>{h}</option>)}</select></Field>
        <Selector label="Hold every departure for" value={sev} options={[30, 60, 120].map((v) => ({ value: v, text: `${v} min` }))} onChange={(v) => { setSev(v); setPulse((p) => p + 1) }} />
        <Selector label="Look ahead" value={hz} options={[['h+1h', '1 hour'], ['h+3h', '3 hours'], ['h+6h', '6 hours']].map(([value, text]) => ({ value, text }))} onChange={(v) => { setHz(v); setPulse((p) => p + 1) }} />
        <div><p>Extra delay elsewhere, from the graph model:</p>
          <ol className="rank" style={{ marginTop: 8 }}>{spread.slice(0, 4).map((x) => <li key={x.iata}><b>{x.iata}</b><span className="track"><i style={{ width: `${(x.delta_delay_min / top) * 100}%` }} /></span><span>{x.delta_delay_min.toFixed(1)} min</span></li>)}</ol></div>
        <p className="status">{note || `${hub} itself is at ${core.ripples.shockwaves[String(sev)][hub][hz].find((x) => x.iata === hub)!.delta_delay_min.toFixed(0)} min, off this scale.`}</p>
      </>}

      {mode === 'replay' && <>
        <Selector label="Day" value={day} options={core.replays.map((r, i) => ({ value: i, text: new Date(`${r.date}T12:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' }) }))} onChange={(v) => { setDay(v); setHour(0); setPlay(true) }} />
        <Lever label="Time" value={hour} min={0} max={frames.length - 1} show={`${at.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })} ${at.toISOString().slice(11, 16)} UTC`} onChange={(v) => { setPlay(false); setHour(v) }} />
        <div className="keys"><Key small aria-pressed={play} onClick={() => setPlay((v) => !v)}>{play ? 'Pause' : 'Play 48 hours'}</Key></div>
        <div><p>{Math.round(frame.nas_del15 * 100)}% of departures nationwide went on to arrive late. Worst hubs:</p>
          <ol className="rank" style={{ marginTop: 8 }}>{worst.map((x) => <li key={x.iata}><b>{x.iata}</b><span className="track"><i style={{ width: `${x.v}%` }} /></span><span>{x.v.toFixed(0)}% late</span></li>)}</ol></div>
      </>}

      {mode === 'live' && (wxBusy ? <p className="status">Fetching live NOAA METARs across 40 US hubs…</p> : wxErr ? <p className="status bad">{wxErr}</p> : wxBoard && <>
        <div className="catbar">
          {(['VFR', 'MVFR', 'IFR', 'LIFR'] as const).map((c) => <span key={c}><i className={`cat ${c}`}>{c}</i> {wxBoard.by_category[c] ?? 0}</span>)}
        </div>
        <p style={{ fontSize: 13 }}>Pin height reflects wind, gusts, low ceiling and storms across {wxBoard.count} live stations.</p>
        <div className="keys">
          <Key small aria-pressed={showLiveAc} onClick={() => setShowLiveAc((v) => !v)}>{showLiveAc ? 'Hide ADS-B' : 'Live aircraft'}</Key>
        </div>
        {acNote && <p className="status">{acNote}</p>}
      </>)}

      <div className="keys">
        <Key small aria-pressed={showLearned} onClick={() => setShowLearned((v) => !v)}>{showLearned ? 'Hide learned links' : 'Learned corridors'}</Key>
      </div>

      {selAp && <div className="dossier">
        <strong><span>{selAp.iata} · {selAp.city.split(',')[0]}</span><span style={{ font: '400 11.5px var(--data)', color: 'var(--mist)' }}>{selAp.icao}</span></strong>
        <span className="meta">PageRank {(selAp.pagerank * 100).toFixed(2)}% {selAp.total_flights ? `· ${(selAp.total_flights / 1e6).toFixed(2)}M flights` : ''}</span>
        {selWx && <span className="meta"><span className={`cat ${selWx.flight_category}`}>{selWx.flight_category}</span> {selWx.wind_kt} kt · {selWx.visibility_mi} mi · {selWx.ceiling_ft} ft</span>}
        {selRoutes.length > 0 && <span className="meta">Top routes: {selRoutes.map((r) => `${r.dest} (${Math.round(r.del15_rate * 100)}%)`).join(' · ')}</span>}
        <div><button type="button" className="linkbtn" onClick={() => { press(); onForecastFrom(selAp.iata) }}>Forecast from {selAp.iata} →</button></div>
      </div>}

      <div className="scale"><div className="ramp" /><div className="ends"><span>{mode === 'ripple' ? 'No change' : mode === 'replay' ? '0% late' : 'Calm VFR'}</span><span>{mode === 'ripple' ? `${top.toFixed(1)} min added` : mode === 'replay' ? '100% late' : 'Gusty / Storm'}</span></div></div>
    </section>
  </main>
}
