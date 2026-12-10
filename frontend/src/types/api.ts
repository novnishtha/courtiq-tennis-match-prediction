export type Surface = 'Hard' | 'Clay' | 'Grass'
export type TourneyLevel = 'G' | 'M' | 'A' | 'F'
export type MatchFormat = 3 | 5
export type RoundName = 'ER' | 'RR' | 'R128' | 'R64' | 'R32' | 'R16' | 'QF' | 'SF' | 'BR' | 'F'
export type ReportProvider = 'auto' | 'template' | 'gemini' | 'openai'

export interface HealthResponse {
  status: string
  local_min_date: string
  local_max_date: string
  total_matches: number
  total_players: number
  supported_surfaces: Surface[]
  supported_tourney_levels: TourneyLevel[]
  supported_rounds: RoundName[]
  supported_best_of: MatchFormat[]
  live_api_configured: boolean
  llm_configured: {
    gemini: boolean
    openai: boolean
  }
}

export interface PlayerSummary {
  player_id: number
  player_name: string
  hand: string | null
  ioc: string | null
  height_cm: number | null
  latest_rank: number | null
  best_rank: number | null
  latest_rank_points: number | null
  matches_played: number
  wins: number
  losses: number
  win_rate: number | null
  titles_won: number
  grand_slam_titles: number
  masters_titles: number
  first_match_date: string | null
  last_match_date: string | null
  elo_overall: number | null
}

export interface PlayersListResponse {
  total: number
  limit: number
  offset: number
  items: PlayerSummary[]
}

export interface PlayerSurfaceStat {
  surface: Surface
  matches_played: number
  wins: number
  losses: number
  win_rate: number | null
  titles_won: number
  ace_rate: number | null
  df_rate: number | null
  first_serve_in_pct: number | null
  first_serve_won_pct: number | null
  second_serve_won_pct: number | null
  service_pts_won_pct: number | null
  bp_saved_pct: number | null
}

export interface PlayerRecentMatch {
  date: string
  tournament: string
  tourney_level: string
  surface: Surface
  round: string
  best_of: number | null
  opponent: string
  opponent_id: number
  won: boolean
  score: string
  source?: string
}

export interface RankingPoint {
  date: string
  rank: number
  points: number | null
}

export interface PlayerDetailResponse {
  profile: PlayerSummary & {
    dob: string | null
    ace_rate: number | null
    df_rate: number | null
    first_serve_in_pct: number | null
    first_serve_won_pct: number | null
    second_serve_won_pct: number | null
    service_pts_won_pct: number | null
    bp_saved_pct: number | null
  }
  dyn_elo: {
    overall: number | null
    hard: number | null
    clay: number | null
    grass: number | null
  } | null
  surfaces: PlayerSurfaceStat[]
  recent_matches: PlayerRecentMatch[]
  ranking_history: RankingPoint[]
  data_coverage: {
    local_max_date: string
  }
}

export interface ShapDriver {
  feature: string
  label: string
  value: number | null
  shap_log_odds: number
  abs_shap: number
  favors: string
}

export interface BriefPlayerComparison {
  atp_rank: number
  dyn_elo_overall: number
  dyn_elo_hard?: number
  dyn_elo_clay?: number
  dyn_elo_grass?: number
  career_win_pct: number
  hard_win_pct?: number
  clay_win_pct?: number
  grass_win_pct?: number
  last_5_win_pct: number
  last_5_record: string
  last_10_win_pct: number
  matches_14d: number
  last_match_date: string | null
  days_inactive: number
  h2h_wins: number
  hard_h2h_wins?: number
  clay_h2h_wins?: number
  grass_h2h_wins?: number
  hand: string
  height_cm: number | null
  [key: string]: string | number | null | undefined
}

export interface PredictResponse {
  prediction_id: string
  p1_name: string
  p2_name: string
  surface: Surface
  tourney_level: TourneyLevel
  best_of: MatchFormat
  round_name: RoundName
  xgb_p1_prob: number
  lr_p1_prob: number
  rf_p1_prob: number
  predicted_winner: string
  confidence_pct: number
  consensus_label: string
  shap_drivers: ShapDriver[]
  local_max_date: string
  match_brief: {
    match_context: {
      player_1: string
      player_2: string
      surface: Surface
      tourney_level: TourneyLevel
      best_of: MatchFormat
      round: RoundName
    }
    prediction: {
      predicted_winner: string
      confidence_pct: number
      model_probabilities_p1: {
        xgboost: number
        logistic_regression: number
        random_forest: number
      }
      consensus: string
    }
    player_comparison: Record<string, BriefPlayerComparison>
    recent_matches: Record<string, PlayerRecentMatch[]>
    live_matches_added: Record<string, number>
    top_shap_drivers: ShapDriver[]
  }
}

export interface ReportResponse {
  report_markdown: string
  backend_used: string
  llm_error: string | null
}

export interface ChatResponse {
  reply: string
  backend_used: string
}

export interface H2HPlayerSummary {
  player_id: number
  player_name: string
  ioc: string | null
  hand: string | null
  height_cm: number | null
  latest_rank: number | null
  best_rank: number | null
  matches_played: number
  wins: number
  losses: number
  win_rate: number | null
  titles_won: number
  grand_slam_titles: number
  ace_rate: number | null
  first_serve_won_pct: number | null
  service_pts_won_pct: number | null
  bp_saved_pct: number | null
  dyn_elo_overall: number | null
}

export interface H2HResponse {
  player_1: H2HPlayerSummary
  player_2: H2HPlayerSummary
  total_meetings: number
  p1_wins: number
  p2_wins: number
  surface_breakdown: {
    surface: Surface
    total: number
    p1_wins: number
    p2_wins: number
  }[]
  recent_meetings: {
    date: string
    tournament: string
    tourney_level: string
    surface: Surface
    round: string
    best_of: number | null
    winner_id: number
    winner_name: string
    score: string
  }[]
  local_max_date: string
}

export interface HistoricalInsightsResponse {
  total_matches: number
  min_date: string
  max_date: string
  incomplete_seasons: number[]
  exclusions_note: string
  by_year: {
    year: number
    Hard: number
    Clay: number
    Grass: number
    total: number
    incomplete: boolean
  }[]
  by_surface: { surface: Surface; count: number }[]
  by_level: { level: TourneyLevel; label: string; count: number }[]
}

export interface ModelMetricSplit {
  accuracy: number
  roc_auc: number
  log_loss: number
  brier_score: number
  f1_score: number
  n_samples: number
}

export interface ModelBenchmark {
  model_slug: string
  model_name: string
  train_years: string
  val_years: string
  test_years: string
  best_params: Record<string, string | number>
  validation: ModelMetricSplit
  test: ModelMetricSplit
  test_by_surface: Record<Surface, ModelMetricSplit>
}

export interface ModelInsightsResponse {
  splits: {
    train: { years: string; n_samples: number }
    validation: { years: string; n_samples: number }
    test: { years: string; n_samples: number }
  }
  models: ModelBenchmark[]
  version_comparison: {
    model: string
    version: string
    split: string
    accuracy: number
    roc_auc: number
    log_loss: number
    brier_score: number
    f1_score: number
  }[]
  feature_importance: {
    feature: string
    importance: number
  }[]
}
