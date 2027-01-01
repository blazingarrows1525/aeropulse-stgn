import { Component, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { loadCore, type Core, type LiveAircraft } from './lib/api'
import { press, setSound, soundOn } from './lib/feedback'
import { ApronScene, type ApronWeather } from './world/ApronScene'
import { CruiseScene, type Shot } from './world/CruiseScene'
import { NetworkScene, type LearnedEdge, type Pins } from './world/NetworkScene'
import { RunwayScene } from './world/RunwayScene'
import { Stage, fairSky, skyTarget, stage } from './world/Stage'
import * as THREE from 'three'
import { DispatchView } from './views/DispatchView'
import { EvidenceView, evidenceMarks } from './views/EvidenceView'
import { ForecastView, type ForecastPreset } from './views/ForecastView'
import { HOME_SHOTS, Home } from './views/Home'
import { NetworkView } from './views/NetworkView'

export type View = 'home' | 'forecast' | 'network' | 'evidence' | 'dispatch'
const NAV: [View, string][] = [['forecast', 'Forecast'], ['network', 'Network'], ['evidence', 'Evidence'], ['dispatch', 'Dispatch']]
const OLD: Record<string, View> = { overview: 'home', airspace: 'network', shockwave: 'network', predict: 'forecast', arena: 'evidence', agent: 'dispatch' }
const read = (): View => { const q = new URLSearchParams(location.search).get('tab') ?? 'home'; return (OLD[q] ?? (['home', ...NAV.map((n) => n[0])].includes(q) ? q : 'home')) as View }
const DISPATCH_SHOT: Shot[] = [{ at: 0, pos: [-46, 9, 60], look: [-1, 0.5, 0], fov: 33 }, { at: 1, pos: [-46, 9, 60], look: [0, 1, 0], fov: 33 }]

const LABEL: Record<View, string> = {
  home: 'An AeroPulse airliner cruising above a cloud layer in morning light', forecast: 'The aircraft parked at its gate, in the weather used for the forecast', network: 'Relief map of the United States with a pin at each airport',
  evidence: 'A runway with signs placed by accuracy score', dispatch: 'The aircraft in cruise seen from behind the wing',
}
const webgl = () => { try { return !!document.createElement('canvas').getContext('webgl2') } catch { return false } }
class Guard extends Component<{ children: ReactNode }, { bad: boolean }> { state = { bad: false }; static getDerivedStateFromError() { return { bad: true } } render() { return this.state.bad ? null : this.props.children } }

export default function App() {
  const [view, setView] = useState<View>(read), [core, setCore] = useState<Core | null>(null), [err, setErr] = useState<string | null>(null), [ready, setReady] = useState(false), [sound, setS] = useState(soundOn)
  const [wx, setWx] = useState<ApronWeather>({ hour: 17, rain: 0, snow: 0, wind: 3 }), [pins, setPins] = useState<Pins | null>(null), [picked, setPicked] = useState<{ iata: string; n: number } | null>(null), [focus, setFocus] = useState('stack5')
  const [learnedEdges, setLearnedEdges] = useState<LearnedEdge[]>([]), [liveAc, setLiveAc] = useState<LiveAircraft[]>([])
  const [fcPreset, setFcPreset] = useState<ForecastPreset | null>(null), [hubFocus, setHubFocus] = useState<{ hub: string; n: number } | null>(null)
  const can3d = useMemo(webgl, []), drag = useRef<{ x: number; y: number; yaw: number; pitch: number; touch: boolean } | null>(null)
  const marks = useMemo(() => (core ? evidenceMarks(core) : []), [core])
  const go = useCallback((v: View) => { if (v === read()) { scrollTo({ top: 0 }); return } history.pushState(null, '', v === 'home' ? '/' : `/?tab=${v}`); setView(v); scrollTo(0, 0) }, [])
  const openForecast = useCallback((r: { carrier?: string; origin?: string; dest?: string }) => { setFcPreset((p) => ({ ...r, n: (p?.n ?? 0) + 1 })); go('forecast') }, [go])
  const openNetwork = useCallback((hub: string) => { setHubFocus((p) => ({ hub, n: (p?.n ?? 0) + 1 })); go('network') }, [go])

  useEffect(() => { loadCore().then(setCore).catch((e) => setErr(e.message)) }, [])
  useEffect(() => { const on = () => setView(read()); addEventListener('popstate', on); return () => removeEventListener('popstate', on) }, [])
  useEffect(() => { if (!core) return; const id = setTimeout(() => setReady(true), 650); return () => clearTimeout(id) }, [core])
  useEffect(() => {
    stage.yawTo = stage.pitchTo = stage.yaw = stage.pitch = stage.left = stage.right = stage.bottom = 0
    if (view === 'home') skyTarget.current = fairSky()
    if (view === 'dispatch') skyTarget.current = fairSky({ sun: new THREE.Vector3(0.62, 0.17, 0.5), cover: 0.68 })
    if (view === 'network') skyTarget.current = fairSky({ sun: new THREE.Vector3(-0.55, 0.62, -0.32), cover: 0, base: 400, top: 700 })
    if (view === 'evidence') skyTarget.current = fairSky({ sun: new THREE.Vector3(0.35, 0.24, 0.72), cover: 0.5, base: 900, top: 1500, scale: 2200 })
    if (view === 'home' || view === 'dispatch') skyTarget.shadow = 26
  }, [view])

  useEffect(() => {
    const fit = () => {
      if ((view as string) === 'home') return
      const narrow = innerWidth <= 760, box = (q: string) => document.querySelector(q)?.getBoundingClientRect(), l = { forecast: '.gate form', network: '.net .deck', evidence: '.proof .deck' }[view as string]
      stage.left = !narrow && l ? box(l)?.right ?? 0 : 0
      stage.right = view === 'dispatch' && !narrow ? innerWidth - (box('.ops .deck')?.left ?? innerWidth) : view === 'forecast' && !narrow ? innerWidth - (box('.gate .out')?.left ?? innerWidth) : 0
      stage.bottom = narrow && view !== 'home' ? innerHeight * 0.44 : 0
    }
    fit(); addEventListener('resize', fit); return () => removeEventListener('resize', fit)
  }, [view, core])

  const down = (e: React.PointerEvent) => { if (view === 'network') return; drag.current = { x: e.clientX, y: e.clientY, yaw: stage.yawTo, pitch: stage.pitchTo, touch: e.pointerType === 'touch' } }
  const move = (e: React.PointerEvent) => { const d = drag.current; if (!d) return; stage.yawTo = Math.max(-1.5, Math.min(1.5, d.yaw - (e.clientX - d.x) * 0.0042)); if (!d.touch) stage.pitchTo = Math.max(-0.45, Math.min(0.6, d.pitch - (e.clientY - d.y) * 0.003)) }
  const up = () => { drag.current = null; if (view === 'home') stage.yawTo = stage.pitchTo = 0 }
  const shots = view === 'dispatch' ? DISPATCH_SHOT : HOME_SHOTS

  return <>
    <div className={`world ${view === 'network' ? 'free' : ''} ${can3d ? '' : 'fallback'}`} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onPointerLeave={up}>
      {core && can3d && <Guard><Stage label={LABEL[view]}>
        {(view === 'home' || view === 'dispatch') && <CruiseScene key={view} shots={shots} story={view === 'home'} />}
        {view === 'forecast' && <ApronScene weather={wx} />}
        {view === 'network' && pins && <NetworkScene airports={core.airports} routes={core.routes} pins={pins} onPick={(iata) => setPicked((p) => ({ iata, n: (p?.n ?? 0) + 1 }))} learnedEdges={learnedEdges} liveAircraft={liveAc} />}
        {view === 'evidence' && <RunwayScene marks={marks} focus={focus} />}
      </Stage></Guard>}
    </div>
    <header className="signs">
      <button type="button" className="brand" onClick={() => { press(); go('home') }}>AeroPulse</button>
      <nav aria-label="Main">{NAV.map(([v, t]) => <button key={v} type="button" className="sign" aria-current={v === view ? 'page' : undefined} onPointerDown={() => press()} onClick={() => go(v)}>{t}</button>)}
        <button type="button" className="sign" aria-pressed={sound} onClick={() => { setSound(!sound); setS(!sound); press() }}>{sound ? 'Sound on' : 'Sound off'}</button></nav>
    </header>
    {core && <>
      {view === 'home' && <Home scores={core.scores} gpuZoo={core.gpuZoo} extensions={core.extensions} go={go} />}
      {view === 'forecast' && <ForecastView airports={core.airports} onWeather={setWx} preset={fcPreset} />}
      {view === 'network' && <NetworkView core={core} onPins={setPins} picked={picked} onLearnedEdges={setLearnedEdges} onLiveAircraft={setLiveAc} onForecastFrom={(iata) => openForecast({ origin: iata })} focusHub={hubFocus} />}
      {view === 'evidence' && <EvidenceView core={core} focus={focus} onFocus={setFocus} />}
      {view === 'dispatch' && <DispatchView onOpenForecast={openForecast} onOpenNetwork={openNetwork} />}
    </>}
    <div className={`boot ${ready ? 'done' : ''}`} role={err ? 'alert' : 'status'} aria-hidden={ready}>{err ? `${err}. Reload to try again.` : 'AeroPulse'}</div>
  </>
}
