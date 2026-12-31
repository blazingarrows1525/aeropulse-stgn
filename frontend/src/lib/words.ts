import type { Forecast } from './api'

const WX: Record<string, string> = {
  temp_c: 'temperature', dewpoint_c: 'dew point', relative_humidity_pct: 'humidity', wind_speed_ms: 'wind', wind_gust_ms: 'gusts', visibility_m: 'visibility', ceiling_m: 'cloud ceiling',
  ceiling_unlimited: 'open sky', sea_level_pressure_hpa: 'air pressure', sky_cover_oktas: 'cloud cover', thunderstorm: 'thunderstorm', snow: 'snow', freezing_precip: 'freezing rain', fog: 'fog', rain: 'rain', flight_category_ordinal: 'flight category',
}
const NAMES: Record<string, string> = {
  prior_leg_slack_ratio: 'Ground time against inbound delay', prior_leg_available: 'Inbound aircraft on the ground', prior_leg_arr_delay_min: 'Inbound delay', prior_leg_turnaround_min: 'Ground time', prior_leg_is_late15: 'Inbound over 15 min late', prior_leg_tight_turn: 'Tight turnaround',
  operating_carrier: 'Airline', origin_iata: 'Departure airport', dest_iata: 'Arrival airport', crs_elapsed_min: 'Scheduled block time', distance_miles: 'Distance', sched_block_speed: 'Slack in the schedule',
  te_carrier_del15: 'Airline track record', te_origin_del15: 'Departure airport track record', te_dest_del15: 'Arrival airport track record', te_route_del15: 'Route track record', te_route_mean_arr_delay: 'Route average delay', te_carrier_hour_del15: 'Airline record at this hour', te_origin_month_del15: 'Airport record this month',
  orig_pagerank: 'Departure hub size', dest_pagerank: 'Arrival hub size', orig_degree: 'Departure traffic', dest_degree: 'Arrival traffic', is_weekend: 'Weekend', is_redeye: 'Overnight departure', is_morning_bank: 'Morning peak', is_evening_bank: 'Evening peak',
}
export function featureName(f: string): string {
  if (NAMES[f]) return NAMES[f]
  const wx = f.match(/^wx_(origin|dest)_(.+)$/)
  if (wx) return `${wx[1] === 'origin' ? 'Departure' : 'Arrival'} ${WX[wx[2]] ?? wx[2]}`
  const wind = f.match(/^(origin|dest)_(head|cross)wind_ms$/)
  if (wind) return `${wind[1] === 'origin' ? 'Departure' : 'Arrival'} ${wind[2]}wind`
  if (f.startsWith('dep_hour')) return 'Departure time'
  if (f.startsWith('arr_hour')) return 'Arrival time'
  if (f.startsWith('dow')) return 'Day of week'
  if (f.startsWith('doy') || f.startsWith('month')) return 'Time of year'
  return f.replace(/_/g, ' ')
}

/** Sine/cosine pairs describe one thing, so show them as one bar. */
export function reasons(f: Forecast, n = 5) {
  const sum = new Map<string, number>()
  for (const s of f.shap_top10) { const k = featureName(s.feature); sum.set(k, (sum.get(k) ?? 0) + s.shap_logit) }
  return [...sum].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, n)
}
export const signed = (m: number) => `${m >= 0 ? '+' : '-'}${Math.abs(Math.round(m))}`
export const AIRLINES: [string, string][] = [['DL', 'Delta'], ['AA', 'American'], ['UA', 'United'], ['WN', 'Southwest'], ['AS', 'Alaska'], ['B6', 'JetBlue'], ['NK', 'Spirit'], ['F9', 'Frontier'], ['OO', 'SkyWest'], ['HA', 'Hawaiian'], ['MQ', 'Envoy'], ['YX', 'Republic']]
