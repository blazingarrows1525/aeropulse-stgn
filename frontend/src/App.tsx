import React, { useEffect, useState } from 'react'
import { BarChart3, Bot, Globe, PlaneTakeoff, Radio, Volume2, VolumeX, Zap } from 'lucide-react'
import { loadCoreData } from './lib/api'
import { setSoundEnabled, triggerTactile } from './lib/feedback'
import { HeroOrbScene } from './components/HeroOrbScene'
import { Airspace3DMap } from './components/Airspace3DMap'
import { ShockwaveLab } from './components/ShockwaveLab'
import { FlightPredictor } from './components/FlightPredictor'
import { ResearchLab } from './components/ResearchLab'
import { AgentCopilot } from './components/AgentCopilot'
import { MagneticButton, TactileCard } from './components/TactileCard'

type Tab = 'overview' | 'airspace' | 'shockwave' | 'predict' | 'arena' | 'agent'

export default function App() {
  const [tab, setTab] = useState<Tab>(() => {
    const q = new URLSearchParams(window.location.search).get('tab')
    return (q === 'airspace' || q === 'shockwave' || q === 'predict' || q === 'arena' || q === 'agent') ? q : 'overview'
  })
  const [soundOn, setSoundOn] = useState(false)
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState<string | null>(null)
  const [shockHub, setShockHub] = useState('ATL')
  const [utc, setUtc] = useState(() => new Date().toISOString().slice(11, 19))

  useEffect(() => { loadCoreData().then(setData).catch((e) => setErr(String(e))) }, [])
  useEffect(() => { const id = window.setInterval(() => setUtc(new Date().toISOString().slice(11, 19)), 1000); return () => window.clearInterval(id) }, [])

  const navItems: { id: Tab; label: string; icon: any }[] = [
    { id: 'overview', label: 'ORBIT', icon: Globe },
    { id: 'airspace', label: 'AIRSPACE', icon: Radio },
    { id: 'shockwave', label: 'SHOCKWAVE', icon: Zap },
    { id: 'predict', label: 'PREDICTOR', icon: PlaneTakeoff },
    { id: 'arena', label: 'ARENA', icon: BarChart3 },
    { id: 'agent', label: 'COPILOT', icon: Bot },
  ]
  const isHero = tab === 'overview'

  return (
    <div className="min-h-screen w-full bg-[#07080a] text-[#f2f1ec] flex flex-col relative">
      <header className="sticky top-0 z-50 border-b border-white/8 bg-[#07080a]/82 backdrop-blur-xl">
        <div className="max-w-[1640px] mx-auto px-4 lg:px-6 h-14 flex items-center justify-between gap-3">
          <button onClick={() => { setTab('overview'); triggerTactile('switch') }} className="flex items-center gap-2.5 bg-transparent border-0 p-0 cursor-pointer">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#e5be67] shadow-[0_0_12px_rgba(229,190,103,0.75)]" />
            <span className="font-display text-sm font-bold tracking-[0.14em] text-[#f2f1ec]">AEROPULSE</span>
            <span className="hidden md:inline font-mono-num text-[10px] text-[#787e87] pl-2 border-l border-white/15">ST-GNN · OPS</span>
          </button>
          <nav className="flex items-center gap-1 overflow-x-auto">
            {navItems.map(({ id, label, icon: Icon }) => (
              <MagneticButton key={id} variant={tab === id ? 'active' : 'default'} strength={0.14} className="px-2.5 py-1.5 text-[10px] border-transparent bg-transparent" onClick={() => { setTab(id); triggerTactile('switch') }}>
                <Icon className="w-3.5 h-3.5" /><span className="hidden sm:inline">{label}</span>
              </MagneticButton>
            ))}
          </nav>
          <div className="flex items-center gap-3">
            <div className="hidden xl:flex items-center gap-1.5 font-mono-num text-[10px] text-[#58b98e]"><span className="w-1.5 h-1.5 rounded-full bg-[#58b98e] live-dot" /><span>{utc} UTC</span></div>
            <MagneticButton className="w-8 h-8 p-0" aria-label="Toggle click audio" onClick={() => { const n = !soundOn; setSoundOn(n); setSoundEnabled(n) }}>
              {soundOn ? <Volume2 className="w-3.5 h-3.5 text-[#e5be67]" /> : <VolumeX className="w-3.5 h-3.5 text-[#787e87]" />}
            </MagneticButton>
          </div>
        </div>
      </header>
      <main className={isHero ? 'flex-1 relative' : 'flex-1 max-w-[1640px] w-full mx-auto px-4 lg:px-6 py-4'}>
        {err && <div className="m-6 ti-panel p-6 font-mono-num text-xs text-[#ff5722]">TELEMETRY FAULT: {err}</div>}
        {!data && !err && (
          <div className="h-[calc(100vh-56px)] flex flex-col items-center justify-center gap-3">
            <div className="w-9 h-9 rounded-full border border-white/15 border-t-[#e5be67] animate-spin" />
            <div className="font-mono-num text-[11px] text-[#787e87] tracking-widest">MOUNTING SATELLITE EARTH & TENSOR WEIGHTS</div>
          </div>
        )}
        {data && isHero && (
          <div className="relative h-[calc(100vh-56px)] min-h-[640px] w-full overflow-hidden">
            <HeroOrbScene airports={data.airports} routes={data.routes} onSelectHub={(h) => setShockHub(h.iata)} />
            <div className="pointer-events-none absolute inset-0 cinema-vignette" />
            <div className="pointer-events-none absolute inset-y-0 left-0 flex flex-col justify-center px-6 sm:px-10 lg:px-16 max-w-[600px]" style={{ background: 'linear-gradient(90deg, rgba(7,8,10,0.94) 0%, rgba(7,8,10,0.72) 60%, rgba(7,8,10,0) 100%)' }}>
              <div className="inline-flex w-fit items-center gap-2 font-mono-num text-[10px] tracking-[0.18em] text-[#e5be67] mb-5"><span className="w-6 h-[1px] bg-[#e5be67]" />SPATIO-TEMPORAL AVIATION INTELLIGENCE</div>
              <h1 className="font-display text-5xl lg:text-7xl font-bold tracking-[-0.035em] leading-[0.98] text-[#f2f1ec]">Operational foresight before pushback.</h1>
              <p className="text-sm lg:text-[15px] text-[#b8bcc2] mt-5 leading-relaxed max-w-[460px]">Zero-leakage delay intelligence across US &amp; European aviation corpora (115.7M flight records, ~71.5 GB CSV equiv.), powered by Graph WaveNet ST-GNN, GPU GBDTs, TabM, FT-Transformer, CQR bounds, and a 6-node LangGraph copilot.</p>
              <div className="pointer-events-auto flex flex-wrap gap-3 mt-8">
                <MagneticButton variant="gold" className="px-5 py-2.5" onClick={() => setTab('airspace')}>ENTER AIRSPACE TWIN</MagneticButton>
                <MagneticButton className="px-5 py-2.5" onClick={() => setTab('shockwave')}>GLSL SHOCKWAVE LAB</MagneticButton>
                <MagneticButton className="px-5 py-2.5" onClick={() => setTab('agent')}>LANGGRAPH COPILOT</MagneticButton>
              </div>
            </div>
            <div className="absolute bottom-5 left-6 right-6 lg:left-16 lg:right-12 grid grid-cols-2 lg:grid-cols-4 gap-3">
              <TactileCard className="px-4 py-3"><div className="font-mono-num text-[9px] tracking-[0.14em] text-[#787e87]">2025 TEST ROC-AUC</div><div className="font-display text-2xl font-bold text-[#e5be67] mt-0.5">{data.benchmark.best_roc_auc.toFixed(4)}</div><div className="font-mono-num text-[10px] text-[#58b98e]">vs 0.5870 honest 2015</div></TactileCard>
              <TactileCard className="px-4 py-3"><div className="font-mono-num text-[9px] tracking-[0.14em] text-[#787e87]">FLIGHT CORPUS</div><div className="font-display text-2xl font-bold mt-0.5">115.7M</div><div className="font-mono-num text-[10px] text-[#787e87]">US + EU · 71.5+ GB equiv.</div></TactileCard>
              <TactileCard className="px-4 py-3"><div className="font-mono-num text-[9px] tracking-[0.14em] text-[#787e87]">CQR 80% COVERAGE</div><div className="font-display text-2xl font-bold mt-0.5">{(data.conformal.cqr_80.cqr_coverage * 100).toFixed(1)}%</div><div className="font-mono-num text-[10px] text-[#787e87]">q50 MAE {data.conformal.q50_mae_min} min</div></TactileCard>
              <TactileCard className="px-4 py-3"><div className="font-mono-num text-[9px] tracking-[0.14em] text-[#787e87]">ST-GNN NETWORK R²</div><div className="font-display text-2xl font-bold mt-0.5">{data.stgnn.test_2025_metrics['h+1h'].del15_rate_r2}</div><div className="font-mono-num text-[10px] text-[#787e87]">+{data.benchmark.stgnn_lift_auc.toFixed(4)} fusion lift</div></TactileCard>
            </div>
          </div>
        )}
        {data && tab === 'airspace' && <Airspace3DMap airports={data.airports} routes={data.routes} replays={data.replays} onSelectHubForShock={(iata) => { setShockHub(iata); setTab('shockwave') }} />}
        {data && tab === 'shockwave' && <ShockwaveLab airports={data.airports} shockwaveData={data.shockwave} initialHub={shockHub} />}
        {data && tab === 'predict' && <FlightPredictor airports={data.airports} conformal={data.conformal} benchmark={data.benchmark} />}
        {data && tab === 'arena' && <ResearchLab overview={data.overview} audit={data.audit} benchmark={data.benchmark} stgnn={data.stgnn} conformal={data.conformal} shapGlobal={data.shapGlobal} ftAttn={data.ftAttn} learnedAdj={data.learnedAdj} />}
        {data && tab === 'agent' && <AgentCopilot benchmark={data.benchmark} audit={data.audit} shockwave={data.shockwave} airports={data.airports} />}
      </main>
    </div>
  )
}
