import React, { useEffect, useState } from 'react'
import { BarChart3, Compass, Globe, Moon, PlaneTakeoff, Radio, Sun, Volume2, VolumeX, Zap } from 'lucide-react'
import { loadCoreData } from './lib/api'
import { setSoundEnabled, triggerTactile } from './lib/feedback'
import { HeroOrbScene } from './components/HeroOrbScene'
import { Airspace3DMap } from './components/Airspace3DMap'
import { ShockwaveLab } from './components/ShockwaveLab'
import { FlightPredictor } from './components/FlightPredictor'
import { ResearchLab } from './components/ResearchLab'
import { TactileCard } from './components/TactileCard'

type Tab = 'overview' | 'airspace' | 'shockwave' | 'predict' | 'lab'

export default function App() {
  const [tab, setTab] = useState<Tab>(() => {
    const q = new URLSearchParams(window.location.search).get('tab')
    return (q === 'airspace' || q === 'shockwave' || q === 'predict' || q === 'lab') ? q : 'overview'
  })
  const [theme, setTheme] = useState<'day' | 'night'>(() =>
    new URLSearchParams(window.location.search).get('theme') === 'night' ? 'night' : 'day'
  )
  const [soundOn, setSoundOn] = useState(false)
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState<string | null>(null)
  const [shockHub, setShockHub] = useState('ATL')

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  useEffect(() => {
    loadCoreData().then(setData).catch((e) => setErr(String(e)))
  }, [])

  const isNight = theme === 'night'
  const navItems: { id: Tab; label: string; icon: any }[] = [
    { id: 'overview', label: '3D Globe', icon: Globe },
    { id: 'airspace', label: 'Airspace Table', icon: Radio },
    { id: 'shockwave', label: 'Shockwave', icon: Zap },
    { id: 'predict', label: 'Gate Predictor', icon: PlaneTakeoff },
    { id: 'lab', label: 'Model Arena', icon: BarChart3 },
  ]

  const switchTab = (next: Tab) => {
    setTab(next)
    triggerTactile('switch')
  }

  return (
    <div className="min-h-screen w-full studio-drafting-bg flex flex-col">
      <header className="sticky top-0 z-50 px-4 pt-3 pb-2">
        <div className="max-w-[1600px] mx-auto aero-hud rounded-2xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <button
            onClick={() => switchTab('overview')}
            className="flex items-center gap-2.5 text-left cursor-pointer bg-transparent border-0 p-0"
          >
            <div className="w-9 h-9 rounded-xl flex items-center justify-center shadow-sm" style={{ background: 'var(--signal)' }}>
              <Compass className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-display text-sm font-extrabold tracking-tight leading-none" style={{ color: 'var(--ink)' }}>AeroPulse</div>
              <div className="text-[11px] font-mono-num mt-0.5" style={{ color: 'var(--ink-muted)' }}>ST-GNN Dispatch Studio</div>
            </div>
          </button>

          <nav className="flex flex-wrap items-center gap-1.5" aria-label="Primary views">
            {navItems.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => switchTab(id)}
                className={`tactile-btn px-3.5 py-1.5 text-xs ${tab === id ? 'tactile-btn-active' : ''}`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                const next = !soundOn
                setSoundOn(next)
                setSoundEnabled(next)
                if (next) triggerTactile('confirm')
              }}
              className="tactile-btn w-9 h-9 p-0"
              aria-label={soundOn ? 'Mute switch sound' : 'Enable switch sound'}
              title={soundOn ? 'Cockpit click audio ON' : 'Cockpit click audio OFF'}
            >
              {soundOn ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            </button>
            <button
              onClick={() => {
                setTheme(isNight ? 'day' : 'night')
                triggerTactile('switch')
              }}
              className="tactile-btn px-3 h-9 text-xs"
              aria-label="Toggle studio lighting"
            >
              {isNight ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{isNight ? 'Day Studio' : 'Night Deck'}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-3">
        {err && (
          <TactileCard className="p-6" style={{ borderColor: 'var(--signal)' }}>
            <div className="font-display font-bold" style={{ color: 'var(--signal)' }}>Telemetry bundle failed to load</div>
            <div className="text-xs font-mono-num mt-1" style={{ color: 'var(--ink-muted)' }}>{err}</div>
          </TactileCard>
        )}

        {!data && !err && (
          <div className="h-[72vh] flex flex-col items-center justify-center gap-3">
            <div className="w-10 h-10 rounded-full border-2 animate-spin" style={{ borderColor: 'var(--rule)', borderTopColor: 'var(--signal)' }} />
            <div className="font-mono-num text-xs" style={{ color: 'var(--ink-muted)' }}>Loading 3D airspace geometry and models...</div>
          </div>
        )}

        {data && tab === 'overview' && (
          <div className="relative h-[calc(100vh-104px)] min-h-[620px] rounded-3xl overflow-hidden border shadow-lg" style={{ borderColor: 'var(--rule)', background: isNight ? '#15181c' : '#e4eaf0' }}>
            <HeroOrbScene airports={data.airports} routes={data.routes} isNight={isNight} onSelectHub={(h) => setShockHub(h.iata)} />

            <div className="pointer-events-none absolute inset-y-0 left-0 flex flex-col justify-center p-8 lg:p-12 max-w-[560px]"
              style={{
                background: isNight
                  ? 'linear-gradient(90deg, rgba(21,24,28,0.96) 0%, rgba(21,24,28,0.84) 68%, rgba(21,24,28,0) 100%)'
                  : 'linear-gradient(90deg, rgba(228,234,240,0.96) 0%, rgba(228,234,240,0.84) 68%, rgba(228,234,240,0) 100%)',
              }}
            >
              <div className="inline-flex w-fit items-center gap-2 rounded-lg border px-2.5 py-1 text-[11px] font-mono-num font-semibold mb-4"
                style={{ borderColor: 'var(--rule-strong)', background: 'var(--surface)', color: 'var(--cobalt)' }}>
                <span className="w-2 h-2 rounded-full live-beacon" style={{ background: 'var(--sage)' }} />
                Zero-leakage T-0 aviation twin
              </div>
              <h1 className="font-display text-4xl lg:text-6xl font-extrabold tracking-tight leading-[1.02]" style={{ color: 'var(--ink)' }}>
                Predict delays before pushback.
              </h1>
              <p className="text-sm lg:text-base mt-4 leading-relaxed" style={{ color: 'var(--ink-soft)' }}>
                Built from a {(data.overview.grand_total_flights / 1e6).toFixed(1)}M-flight weather-joined corpus
                ({data.overview.estimated_uncompressed_csv_gb} GB uncompressed equiv.), combining a Graph WaveNet
                spatio-temporal GNN with GPU gradient boosting, FT-Transformer, and conformal uncertainty bounds.
              </p>
              <div className="pointer-events-auto flex flex-wrap gap-3 mt-6">
                <button onClick={() => switchTab('airspace')} className="tactile-btn tactile-btn-primary px-5 py-2.5 text-sm">
                  Open 3D Relief Table
                </button>
                <button onClick={() => switchTab('shockwave')} className="tactile-btn px-5 py-2.5 text-sm">
                  Trigger Shockwave
                </button>
                <button onClick={() => switchTab('predict')} className="tactile-btn px-5 py-2.5 text-sm">
                  Run Gate Predictor
                </button>
              </div>
              <div className="mt-4 text-[11px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                Drag to orbit, scroll to zoom, tap any hub tower for ripple telemetry.
              </div>
            </div>

            <div className="absolute bottom-5 left-6 right-6 grid grid-cols-2 lg:grid-cols-4 gap-3">
              <TactileCard className="px-4 py-3">
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>2025 test ROC-AUC</div>
                <div className="font-display text-2xl font-extrabold" style={{ color: 'var(--signal)' }}>{data.benchmark.best_roc_auc.toFixed(4)}</div>
                <div className="text-[11px]" style={{ color: 'var(--sage)' }}>vs {data.audit.reproduced_benchmarks.honest_leakfree_logreg_2015.roc_auc} honest 2015</div>
              </TactileCard>
              <TactileCard className="px-4 py-3">
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>Flights indexed</div>
                <div className="font-display text-2xl font-extrabold">{(data.overview.grand_total_flights / 1e6).toFixed(1)}M</div>
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>{data.overview.estimated_uncompressed_csv_gb} GB CSV equiv.</div>
              </TactileCard>
              <TactileCard className="px-4 py-3">
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>CQR 80% coverage</div>
                <div className="font-display text-2xl font-extrabold" style={{ color: 'var(--cobalt)' }}>{(data.conformal.cqr_80.cqr_coverage * 100).toFixed(1)}%</div>
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>q50 MAE {data.conformal.q50_mae_min} min</div>
              </TactileCard>
              <TactileCard className="px-4 py-3">
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>ST-GNN network R2 (+1h)</div>
                <div className="font-display text-2xl font-extrabold" style={{ color: 'var(--ink)' }}>{data.stgnn.test_2025_metrics['h+1h'].del15_rate_r2}</div>
                <div className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>{data.stgnn.num_params.toLocaleString()} params</div>
              </TactileCard>
            </div>
          </div>
        )}

        {data && tab === 'airspace' && (
          <Airspace3DMap airports={data.airports} routes={data.routes} replays={data.replays} isNight={isNight}
            onSelectHubForShock={(iata) => { setShockHub(iata); switchTab('shockwave') }} />
        )}
        {data && tab === 'shockwave' && (
          <ShockwaveLab airports={data.airports} shockwaveData={data.shockwave} initialHub={shockHub} isNight={isNight} />
        )}
        {data && tab === 'predict' && (
          <FlightPredictor airports={data.airports} conformal={data.conformal} benchmark={data.benchmark} isNight={isNight} />
        )}
        {data && tab === 'lab' && (
          <ResearchLab overview={data.overview} audit={data.audit} benchmark={data.benchmark} stgnn={data.stgnn}
            conformal={data.conformal} shapGlobal={data.shapGlobal} ftAttn={data.ftAttn} learnedAdj={data.learnedAdj} isNight={isNight} />
        )}
      </main>
    </div>
  )
}
