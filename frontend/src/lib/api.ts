import type {
  ChatResponse,
  H2HResponse,
  HealthResponse,
  HistoricalInsightsResponse,
  MatchFormat,
  ModelInsightsResponse,
  PlayerDetailResponse,
  PlayersListResponse,
  PredictResponse,
  ReportProvider,
  ReportResponse,
  RoundName,
  Surface,
  TourneyLevel,
} from '../types/api'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '')

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  })
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const data = (await res.json()) as { detail?: string }
      if (data.detail) detail = data.detail
    } catch {
      // ignore parse failure
    }
    throw new ApiError(detail, res.status)
  }
  return (await res.json()) as T
}

export const api = {
  health: (signal?: AbortSignal) => request<HealthResponse>('/api/health', { signal }),

  searchPlayers: (q: string, limit = 25, offset = 0, signal?: AbortSignal) =>
    request<PlayersListResponse>(
      `/api/players?q=${encodeURIComponent(q)}&limit=${limit}&offset=${offset}`,
      { signal }
    ),

  getPlayerDetail: (playerId: number, surface?: Surface | '', matchLimit = 20, signal?: AbortSignal) => {
    const params = new URLSearchParams({ match_limit: String(matchLimit) })
    if (surface) params.set('surface', surface)
    return request<PlayerDetailResponse>(`/api/players/${playerId}?${params.toString()}`, { signal })
  },

  predictMatch: (
    payload: {
      player_1: string
      player_2: string
      surface: Surface
      tourney_level: TourneyLevel
      best_of: MatchFormat
      round_name: RoundName
      use_live_api?: boolean
    },
    signal?: AbortSignal
  ) =>
    request<PredictResponse>('/api/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  generateReport: (
    payload: {
      prediction_id: string
      provider?: ReportProvider
    },
    signal?: AbortSignal
  ) =>
    request<ReportResponse>('/api/report', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  chatMatch: (
    payload: {
      prediction_id: string
      question: string
      history?: { role: string; content: string }[]
      provider?: ReportProvider
    },
    signal?: AbortSignal
  ) =>
    request<ChatResponse>('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  getH2H: (p1Id: number, p2Id: number, signal?: AbortSignal) =>
    request<H2HResponse>(`/api/h2h?p1=${p1Id}&p2=${p2Id}`, { signal }),

  getHistoricalInsights: (
    filters?: { surface?: string; tourney_level?: string; year_from?: number; year_to?: number },
    signal?: AbortSignal
  ) => {
    const params = new URLSearchParams()
    if (filters?.surface) params.set('surface', filters.surface)
    if (filters?.tourney_level) params.set('tourney_level', filters.tourney_level)
    if (filters?.year_from) params.set('year_from', String(filters.year_from))
    if (filters?.year_to) params.set('year_to', String(filters.year_to))
    const qs = params.toString()
    return request<HistoricalInsightsResponse>(`/api/insights/historical${qs ? `?${qs}` : ''}`, { signal })
  },

  getModelInsights: (signal?: AbortSignal) =>
    request<ModelInsightsResponse>('/api/insights/models', { signal }),
}
