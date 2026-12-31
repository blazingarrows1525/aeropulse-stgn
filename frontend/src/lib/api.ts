// Typed API client: prefers live FastAPI backend (VITE_API_URL or /api proxy)
// and seamlessly falls back to precomputed static JSON artifacts in /data/*
// so the 3D Vercel deployment stays instantaneous 24/7 even if the API sleeps.

const API_BASE = (import.meta as any).env?.VITE_API_URL || '';

async function fetchJson<T>(apiPath: string, fallbackPath?: string): Promise<T> {
  const candidates: string[] = [];
  if (API_BASE) candidates.push(`${API_BASE}${apiPath}`);
  if (fallbackPath) candidates.push(fallbackPath);
  if (!API_BASE && !fallbackPath) candidates.push(apiPath);

  // Always prefer static JSON first when no explicit VITE_API_URL is set (zero cold-start delay on Vercel!)
  const ordered = API_BASE
    ? [`${API_BASE}${apiPath}`, ...(fallbackPath ? [fallbackPath] : [])]
    : [...(fallbackPath ? [fallbackPath] : []), apiPath];

  let lastErr: unknown;
  for (const url of ordered) {
    try {
      const r = await fetch(url);
      if (!r.ok) continue;
      const text = await r.text();
      if (text.trim().startsWith('<')) continue; // SPA HTML fallback guard
      return JSON.parse(text) as T;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr ?? new Error(`Failed loading ${apiPath}`);
}

export interface AirportNode {
  idx: number;
  iata: string;
  icao: string;
  name: string;
  city: string;
  state: string;
  lat: number;
  lon: number;
  elev_m: number;
  tz: string;
  total_flights: number;
  train_deps: number;
  pagerank: number;
  betweenness: number;
  clustering: number;
}

export interface RouteEdge {
  origin: string;
  dest: string;
  flights: number;
  avg_dist_mi: number;
  del15_rate: number;
  mean_arr_delay: number;
}

export interface ReplayFrame {
  ts: string;
  nas_del15: number;
  del15: number[];
  delay_min: number[];
  vol: number[];
  fcat: number[];
  ts_flag: number[];
  sn_flag: number[];
  wind: number[];
  precip: number[];
}

export interface StormReplay {
  date: string;
  peak_24h_del15: number;
  label: string;
  frames: ReplayFrame[];
}

export async function loadCoreData() {
  const [overview, airports, routes, replays, audit, benchmark, stgnn, conformal, shapGlobal, ftAttn, graphStats, learnedAdj, shockwave] =
    await Promise.all([
      fetchJson<any>('/api/overview', '/data/lakehouse_analytics.json'),
      fetchJson<AirportNode[]>('/api/airports', '/data/airports_top100.json'),
      fetchJson<RouteEdge[]>('/api/routes', '/data/routes_top260.json'),
      fetchJson<StormReplay[]>('/api/replays', '/data/storm_replays_2025.json'),
      fetchJson<any>('/api/audit', '/data/legacy_audit.json'),
      fetchJson<any>('/data/full_benchmark.json', '/data/full_benchmark.json'),
      fetchJson<any>('/data/stgnn_metrics.json', '/data/stgnn_metrics.json'),
      fetchJson<any>('/data/conformal_cqr.json', '/data/conformal_cqr.json'),
      fetchJson<any>('/data/shap_global.json', '/data/shap_global.json'),
      fetchJson<any>('/data/ft_transformer_attention.json', '/data/ft_transformer_attention.json'),
      fetchJson<any>('/data/graph_stats.json', '/data/graph_stats.json'),
      fetchJson<any>('/data/stgnn_learned_adj.json', '/data/stgnn_learned_adj.json'),
      fetchJson<any>('/data/stgnn_shockwave_matrix.json', '/data/stgnn_shockwave_matrix.json'),
    ]);
  return {
    overview, airports, routes, replays, audit, benchmark,
    stgnn, conformal, shapGlobal, ftAttn, graphStats, learnedAdj, shockwave,
  };
}

export async function fetchLiveMetar(icaos: string[]) {
  const ids = icaos.slice(0, 40).join(',');
  // Try backend first; fallback direct public NOAA CORS-friendly or silent fail
  if (API_BASE) {
    try {
      const r = await fetch(`${API_BASE}/api/live/metar?ids=${ids}`);
      if (r.ok) return (await r.json()).metars as Record<string, any>;
    } catch {}
  }
  return {};
}

export async function fetchLiveOpenSky() {
  if (API_BASE) {
    try {
      const r = await fetch(`${API_BASE}/api/live/flights?limit=180`);
      if (r.ok) return (await r.json()).aircraft as any[];
    } catch {}
  }
  // OpenSky supports anonymous public REST from browser!
  try {
    const r = await fetch('https://opensky-network.org/api/states/all?lamin=24.0&lomin=-125.0&lamax=50.0&lomax=-66.0');
    if (r.ok) {
      const j = await r.json();
      return (j.states || [])
        .filter((s: any[]) => s[5] != null && s[6] != null && !s[8])
        .slice(0, 180)
        .map((s: any[]) => ({
          icao24: s[0],
          callsign: (s[1] || '').trim(),
          lon: s[5],
          lat: s[6],
          alt_m: s[7] || 10000,
          speed_ms: s[9] || 210,
          heading: s[10] || 0,
        }));
    }
  } catch {}
  return [];
}

export async function runLivePrediction(payload: any): Promise<{ data: any; mode: 'live_api' | 'edge_surrogate' }> {
  const targets = API_BASE ? [`${API_BASE}/api/predict`] : ['/api/predict'];
  for (const url of targets) {
    try {
      const r = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (r.ok) {
        return { data: await r.json(), mode: 'live_api' };
      }
    } catch {}
  }
  throw new Error('Live API unavailable');
}
