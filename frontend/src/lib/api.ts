// Typed client. Reference data ships with the page; forecasts always come from the
// API, and when it cannot answer the caller is told so rather than given an estimate.
const BASE: string = (import.meta as any).env?.VITE_API_URL || ''

export interface AirportNode { iata: string; icao: string; name: string; city: string; lat: number; lon: number; tz: string; pagerank: number; betweenness?: number; total_flights?: number }
export interface RouteEdge { origin: string; dest: string; flights: number; del15_rate: number; mean_arr_delay?: number }
export interface ReplayFrame { ts: string; nas_del15: number; del15: number[]; delay_min: number[]; fcat: number[] }
export interface Replay { date: string; frames: ReplayFrame[] }
export interface Score { roc_auc: number; pr_auc: number; brier?: number; log_loss?: number; ece?: number; f1_val_threshold?: number; roc_auc_inbound_landed?: number; train_rows?: number; num_params?: number; family?: string; weights?: Record<string, number> }
export interface Scores {
  data: { train_rows: number; test_rows: number; inbound_not_landed_share: number; late_rate_inbound_not_landed: number; late_rate_inbound_landed: number }
  serve_intervals: { coverage_80: number; width_80_min: number; median_mae_min: number; coverage_50?: number; width_50_min?: number }
  [model: string]: any
}
export interface Wx {
  icao: string; raw_metar: string; flight_category: 'VFR' | 'MVFR' | 'IFR' | 'LIFR'; wind_speed_ms: number; wind_gust_ms?: number; visibility_m: number
  ceiling_m: number; sky_cover_oktas: number; thunderstorm: number; rain: number; snow: number; fog: number; temp_c: number
}
export interface Forecast {
  prob_delay_15: number; expected_delay_min: number; cqr_80_interval: [number, number]; cqr_50_interval?: [number, number]
  quantiles_min?: { q10: number; q25: number; q50: number; q75: number; q90: number }
  decision: { action: string; optimal_threshold?: number; expected_cost_delay_usd?: number; expected_cost_hold_usd?: number }
  weather_sources: { origin: string; dest: string }; origin_weather: Wx; dest_weather: Wx
  model_info?: { served: string; features: number; coverage_80?: number }
  shap_top10: { feature: string; value: number; shap_logit: number }[]
}
export interface ForecastRequest {
  carrier: string; origin: string; dest: string; departure_iso: string; inbound_landed: boolean; prior_leg_delay_min: number
  turnaround_min: number; use_live_weather: boolean; origin_storm_override: boolean; dest_storm_override: boolean
  fn_cost_usd?: number; fp_cost_usd?: number
}
export interface DayCurveHour { hour: number; label: string; prob_delay_15: number; expected_delay_min: number; cqr_80_interval: [number, number]; risk_tier: string }
export interface DayCurve { route: { carrier: string; origin: string; dest: string; tz: string }; hours: DayCurveHour[]; best_hour: DayCurveHour; worst_hour: DayCurveHour; swing_pp: number }
export interface CarrierRow { carrier: string; name: string; prob_delay_15: number; expected_delay_min: number; cqr_80_interval: [number, number]; historical_del15: number; risk_tier: string }
export interface CarrierComparison { route: { origin: string; dest: string; departure_local: string }; carriers: CarrierRow[]; best_carrier: CarrierRow; worst_carrier: CarrierRow }
export interface LiveWxAirport { iata: string; icao: string; city: string; flight_category: 'VFR' | 'MVFR' | 'IFR' | 'LIFR'; fcat_ord: number; wind_kt: number; gust_kt: number; visibility_mi: number; ceiling_ft: number; temp_c: number | null; thunderstorm: number; rain: number; snow: number; fog: number; raw_metar: string; obs_time: string }
export interface WeatherBoard { count: number; requested: number; by_category: Record<string, number>; airports: LiveWxAirport[] }
export interface LiveAircraft { icao24: string; callsign: string; lon: number; lat: number; alt_m: number; speed_ms: number; heading: number }
export interface AdjCoupling { from?: string; to?: string; src?: string; dst?: string; weight?: number; w?: number; val?: number }
export interface LearnedAdj { nodes: string[]; top_couplings?: AdjCoupling[]; long_range_latent?: AdjCoupling[] }
export type Ripples = Record<string, Record<string, Record<string, { iata: string; delta_del15_pct: number; delta_delay_min: number }[]>>>
export interface Core {
  airports: AirportNode[]
  routes: RouteEdge[]
  replays: Replay[]
  ripples: { hubs: string[]; shockwaves: Ripples }
  scores: Scores
  legacy: { leaked: number; honest: number; findings: { id?: string; title?: string; severity?: string; detail?: string; description?: string; impact?: string }[] }
  benchmark?: any
  conformal?: any
  learnedAdj?: LearnedAdj | null
  extensions?: any
  gpuZoo?: any
}

const local = async (name: string) => {
  const r = await fetch(`/data/${name}.json`)
  if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`)
  return r.json()
}
const maybeLocal = async (name: string) => {
  try {
    const r = await fetch(`/data/${name}.json`)
    if (!r.ok) return null
    const txt = await r.text()
    return txt.trim().startsWith('<') ? null : JSON.parse(txt)
  } catch { return null }
}

export async function loadCore(): Promise<Core> {
  const [airports, routes, replays, ripples, scores, audit, benchmark, conformal, learnedAdj, extensions, gpuZoo] = await Promise.all([
    local('airports_top100'), local('routes_top260'), local('storm_replays_2025'), local('stgnn_shockwave_matrix'), local('fullscale_metrics'), local('legacy_audit'),
    maybeLocal('full_benchmark'), maybeLocal('conformal_cqr'), maybeLocal('stgnn_learned_adj'), maybeLocal('extensions_report'), maybeLocal('gpu_zoo_metrics'),
  ])
  const b = audit.reproduced_benchmarks
  return {
    airports, routes, replays, ripples, scores,
    legacy: { leaked: b.legacy_leaked_logreg.roc_auc, honest: b.honest_leakfree_logreg_2015.roc_auc, findings: audit.findings ?? [] },
    benchmark, conformal, learnedAdj, extensions, gpuZoo,
  }
}

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  let r: Response
  try {
    r = await fetch(BASE + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new Error('The forecast server did not respond. Check your connection and try again.')
  }
  if (r.ok) return r.json()
  const detail = await r.json().then((j) => j.detail).catch(() => null)
  throw new Error(typeof detail === 'string' ? detail : `The forecast server returned an error (${r.status}). Try again in a moment.`)
}

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(BASE + path, { signal })
  if (!r.ok) throw new Error(`The forecast server returned an error (${r.status}).`)
  return r.json()
}

export const requestForecast = (body: ForecastRequest, signal?: AbortSignal) => post<Forecast>('/api/predict', body, signal)
export const requestDayCurve = (body: ForecastRequest, signal?: AbortSignal) => post<DayCurve>('/api/predict/day_curve', body, signal)
export const requestCompareCarriers = (body: ForecastRequest, signal?: AbortSignal) => post<CarrierComparison>('/api/predict/compare_carriers', body, signal)
export const fetchWeatherBoard = (limit = 40, signal?: AbortSignal) => get<WeatherBoard>(`/api/live/weather_board?limit=${limit}`, signal)
export async function fetchLiveFlights(): Promise<LiveAircraft[]> {
  try {
    const j = await get<{ aircraft: LiveAircraft[] }>('/api/live/flights?limit=160')
    if (j.aircraft?.length) return j.aircraft
  } catch {}
  // OpenSky allows direct anonymous browser reads when shared cloud IPs are throttled.
  try {
    const r = await fetch('https://opensky-network.org/api/states/all?lamin=24.0&lomin=-125.0&lamax=50.0&lomax=-66.0')
    if (!r.ok) return []
    const j = await r.json()
    return (j.states || []).filter((s: any[]) => s[5] != null && s[6] != null && !s[8]).slice(0, 160).map((s: any[]) => ({
      icao24: s[0], callsign: (s[1] || '').trim(), lon: s[5], lat: s[6], alt_m: s[7] || 10000, speed_ms: s[9] || 210, heading: s[10] || 0,
    }))
  } catch { return [] }
}
export interface Dispatch { lines: string[]; route: { carrier: string; origin: string; dest: string }; trace: { node: string; status: string; detail: string }[]; forecast: Partial<Forecast>; intents: string[] }
export const requestDispatch = (query: string) => post<Dispatch>('/api/agent/dispatch', { query })

/** Next occurrence of a local clock hour at an airport, as a UTC instant. */
export function nextDeparture(hour: number, tz: string): string {
  const now = new Date(), wall = new Date(now.toLocaleString('en-US', { timeZone: tz })), offset = wall.getTime() - Math.floor(now.getTime() / 1000) * 1000
  const at = new Date(wall); at.setHours(Math.floor(hour), Math.round((hour % 1) * 60), 0, 0)
  if (at < wall) at.setDate(at.getDate() + 1)
  return new Date(at.getTime() - offset).toISOString()
}
