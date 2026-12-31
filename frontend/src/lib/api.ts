// Typed client. Reference data ships with the page; forecasts always come from the
// API, and when it cannot answer the caller is told so rather than given an estimate.
const BASE: string = (import.meta as any).env?.VITE_API_URL || ''

export interface AirportNode { iata: string; icao: string; name: string; city: string; lat: number; lon: number; tz: string; pagerank: number }
export interface RouteEdge { origin: string; dest: string; flights: number; del15_rate: number }
export interface ReplayFrame { ts: string; nas_del15: number; del15: number[]; delay_min: number[]; fcat: number[] }
export interface Replay { date: string; frames: ReplayFrame[] }
export interface Score { roc_auc: number; pr_auc: number; brier: number; roc_auc_inbound_landed: number; train_rows?: number }
export interface Scores {
  data: { train_rows: number; test_rows: number; inbound_not_landed_share: number; late_rate_inbound_not_landed: number; late_rate_inbound_landed: number }
  serve_intervals: { coverage_80: number; width_80_min: number; median_mae_min: number }
  [model: string]: any
}
export interface Wx {
  icao: string; raw_metar: string; flight_category: 'VFR' | 'MVFR' | 'IFR' | 'LIFR'; wind_speed_ms: number; visibility_m: number
  ceiling_m: number; sky_cover_oktas: number; thunderstorm: number; rain: number; snow: number; fog: number; temp_c: number
}
export interface Forecast {
  prob_delay_15: number; expected_delay_min: number; cqr_80_interval: [number, number]
  decision: { action: string }; weather_sources: { origin: string; dest: string }; origin_weather: Wx; dest_weather: Wx
  shap_top10: { feature: string; value: number; shap_logit: number }[]
}
export interface ForecastRequest {
  carrier: string; origin: string; dest: string; departure_iso: string; inbound_landed: boolean; prior_leg_delay_min: number
  turnaround_min: number; use_live_weather: boolean; origin_storm_override: boolean; dest_storm_override: boolean
}
export type Ripples = Record<string, Record<string, Record<string, { iata: string; delta_del15_pct: number; delta_delay_min: number }[]>>>
export interface Core { airports: AirportNode[]; routes: RouteEdge[]; replays: Replay[]; ripples: { hubs: string[]; shockwaves: Ripples }; scores: Scores; legacy: { leaked: number; honest: number } }

const local = async (name: string) => {
  const r = await fetch(`/data/${name}.json`)
  if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`)
  return r.json()
}

export async function loadCore(): Promise<Core> {
  const [airports, routes, replays, ripples, scores, audit] = await Promise.all(['airports_top100', 'routes_top260', 'storm_replays_2025', 'stgnn_shockwave_matrix', 'fullscale_metrics', 'legacy_audit'].map(local))
  const b = audit.reproduced_benchmarks
  return { airports, routes, replays, ripples, scores, legacy: { leaked: b.legacy_leaked_logreg.roc_auc, honest: b.honest_leakfree_logreg_2015.roc_auc } }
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

export const requestForecast = (body: ForecastRequest, signal?: AbortSignal) => post<Forecast>('/api/predict', body, signal)
export interface Dispatch { lines: string[]; route: { carrier: string; origin: string; dest: string }; trace: { node: string; status: string; detail: string }[]; forecast: Partial<Forecast>; intents: string[] }
export const requestDispatch = (query: string) => post<Dispatch>('/api/agent/dispatch', { query })

/** Next occurrence of a local clock hour at an airport, as a UTC instant. */
export function nextDeparture(hour: number, tz: string): string {
  const now = new Date(), wall = new Date(now.toLocaleString('en-US', { timeZone: tz })), offset = wall.getTime() - Math.floor(now.getTime() / 1000) * 1000
  const at = new Date(wall); at.setHours(Math.floor(hour), Math.round((hour % 1) * 60), 0, 0)
  if (at < wall) at.setDate(at.getDate() + 1)
  return new Date(at.getTime() - offset).toISOString()
}
