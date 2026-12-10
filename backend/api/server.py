"""FastAPI adapter exposing CourtIQ ML inference, AI reports, player analytics, H2H, and insights."""

from __future__ import annotations

import json
import math
import os
import sys
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.config import (
    RAW_RANKINGS_DIR,
    REPORTS_DIR,
    ROUND_ORDER,
    TRAIN_YEARS,
    VAL_YEARS,
    TEST_YEARS,
    VALID_SURFACES,
    VALID_TOURNEY_LEVELS,
)
from database.db import get_engine as get_pg_engine, is_postgres_configured
from backend.ml.inference import MatchPredictionResult, TennisInferenceEngine
from backend.ml.llm_explainer import chat_about_match, explain_prediction, get_last_llm_error

V3_REPORTS_DIR = REPORTS_DIR / "models_v3"
MAX_CACHED_PREDICTIONS = 64


def _clean_val(val: Any) -> Any:
    """Convert pandas/numpy NaN, Inf, or scalar types to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return float(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def _clean_dict(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _clean_dict(v)
        elif isinstance(v, list):
            out[k] = [_clean_dict(x) if isinstance(x, dict) else _clean_val(x) for x in v]
        else:
            out[k] = _clean_val(v)
    return out


class AppState:
    engine: TennisInferenceEngine
    rankings_df: pd.DataFrame | None = None
    prediction_cache: OrderedDict[str, MatchPredictionResult] = OrderedDict()


state = AppState()


def _get_player_ranking_history(player_id: int) -> list[dict[str, Any]]:
    if is_postgres_configured():
        from sqlalchemy import text
        pg_eng = get_pg_engine()
        with pg_eng.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT ranking_date::text AS date, rank, points "
                    "FROM rankings WHERE player_id = :pid ORDER BY ranking_date ASC"
                ),
                {"pid": player_id},
            ).fetchall()
        p_rk = pd.DataFrame(rows, columns=["ranking_date_str", "rank", "points"])
    else:
        rk_df = _load_rankings()
        p_rk = rk_df[rk_df["player"] == player_id].sort_values("ranking_date")

    if len(p_rk) > 120:
        step = max(1, len(p_rk) // 120)
        p_rk = pd.concat([p_rk.iloc[::step], p_rk.iloc[[-1]]]).drop_duplicates(subset=["ranking_date_str"])

    return [
        {
            "date": row.ranking_date_str,
            "rank": int(row.rank),
            "points": _clean_val(row.points),
        }
        for row in p_rk.itertuples(index=False)
    ]


def _load_rankings() -> pd.DataFrame:
    if state.rankings_df is not None:
        return state.rankings_df
    frames = []
    if RAW_RANKINGS_DIR.exists():
        for csv_path in sorted(RAW_RANKINGS_DIR.glob("atp_rankings_*.csv")):
            try:
                df = pd.read_csv(csv_path, usecols=["ranking_date", "rank", "player", "points"], low_memory=False)
                frames.append(df)
            except Exception:
                continue
    if frames:
        rk = pd.concat(frames, ignore_index=True)
        rk["ranking_date_str"] = pd.to_datetime(rk["ranking_date"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
        rk = rk.dropna(subset=["ranking_date_str", "rank", "player"])
        rk["player"] = rk["player"].astype(int)
        rk["rank"] = rk["rank"].astype(int)
        state.rankings_df = rk
    else:
        state.rankings_df = pd.DataFrame(columns=["ranking_date", "rank", "player", "points", "ranking_date_str"])
    return state.rankings_df


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.engine = TennisInferenceEngine()
    yield


app = FastAPI(
    title="CourtIQ API",
    description="Pre-match ATP tennis prediction, TreeSHAP attribution, AI scouting reports, and historical analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_extra_origins = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Schemas ---

class PredictRequest(BaseModel):
    player_1: str = Field(..., min_length=1)
    player_2: str = Field(..., min_length=1)
    surface: str = Field(default="Hard")
    tourney_level: str = Field(default="G")
    best_of: int = Field(default=5)
    round_name: str = Field(default="F")
    use_live_api: bool = Field(default=False)


class ReportRequest(BaseModel):
    prediction_id: str | None = None
    player_1: str | None = None
    player_2: str | None = None
    surface: str = "Hard"
    tourney_level: str = "G"
    best_of: int = 5
    round_name: str = "F"
    provider: str = "auto"


class ChatRequest(BaseModel):
    prediction_id: str
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = Field(default_factory=list)
    provider: str = "auto"


# --- Endpoints ---

@app.get("/api/health")
def health() -> dict[str, Any]:
    eng = state.engine
    min_date = eng.matches["match_date"].min().strftime("%Y-%m-%d")
    return {
        "status": "ok",
        "database": "postgresql" if is_postgres_configured() else "local_csv",
        "local_min_date": min_date,
        "local_max_date": eng.local_max_date,
        "total_matches": int(len(eng.matches)),
        "total_players": int(len(eng.profiles)),
        "supported_surfaces": list(VALID_SURFACES),
        "supported_tourney_levels": list(VALID_TOURNEY_LEVELS),
        "supported_rounds": list(ROUND_ORDER.keys()),
        "supported_best_of": [3, 5],
        "live_api_configured": bool(os.getenv("TENNIS_API_KEY", "").strip()),
        "llm_configured": {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        },
    }


@app.get("/api/players")
def list_players(
    q: str = Query(default="", description="Search query for player name or IOC code"),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    prof = state.engine.profiles
    query = q.strip().lower()
    if query:
        mask = (
            prof["player_name"].fillna("").str.lower().str.contains(query, regex=False)
            | prof["ioc"].fillna("").str.lower().str.contains(query, regex=False)
        )
        filtered = prof[mask].copy()
        filtered["_starts"] = filtered["player_name"].str.lower().str.startswith(query).astype(int)
        filtered = filtered.sort_values(["_starts", "matches_played"], ascending=[False, False])
    else:
        filtered = prof.sort_values("matches_played", ascending=False)

    total = int(len(filtered))
    page = filtered.iloc[offset : offset + limit]

    items = []
    for r in page.itertuples(index=False):
        items.append(_clean_dict({
            "player_id": r.player_id,
            "player_name": r.player_name,
            "hand": r.hand,
            "ioc": r.ioc,
            "height_cm": r.height_cm,
            "latest_rank": r.latest_rank,
            "best_rank": r.best_rank,
            "latest_rank_points": r.latest_rank_points,
            "matches_played": r.matches_played,
            "wins": r.wins,
            "losses": r.losses,
            "win_rate": round(float(r.win_rate) * 100, 1) if pd.notna(r.win_rate) else None,
            "titles_won": r.titles_won,
            "grand_slam_titles": r.grand_slam_titles,
            "masters_titles": r.masters_titles,
            "first_match_date": r.first_match_date,
            "last_match_date": r.last_match_date,
            "elo_overall": round(float(r.elo_overall), 1) if pd.notna(r.elo_overall) else None,
        }))

    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get("/api/players/{player_id}")
def get_player_detail(
    player_id: int,
    surface: str | None = Query(default=None),
    match_limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    eng = state.engine
    row_df = eng.profiles[eng.profiles["player_id"] == player_id]
    if len(row_df) == 0:
        raise HTTPException(status_code=404, detail=f"Player ID {player_id} not found.")
    r = row_df.iloc[0]

    # Dynamic Elo
    dyn_row = eng.dyn_elo[eng.dyn_elo["player_id"] == player_id]
    dyn_elo = None
    if len(dyn_row) > 0:
        dr = dyn_row.iloc[0]
        dyn_elo = _clean_dict({
            "overall": round(float(dr["dyn_elo_overall"]), 1),
            "hard": round(float(dr["dyn_elo_hard"]), 1),
            "clay": round(float(dr["dyn_elo_clay"]), 1),
            "grass": round(float(dr["dyn_elo_grass"]), 1),
        })

    # Surface stats
    surf_df = eng.surface_stats[eng.surface_stats["player_id"] == player_id]
    surfaces = []
    for sr in surf_df.itertuples(index=False):
        surfaces.append(_clean_dict({
            "surface": sr.surface,
            "matches_played": sr.matches_played,
            "wins": sr.wins,
            "losses": sr.losses,
            "win_rate": round(float(sr.win_rate) * 100, 1) if pd.notna(sr.win_rate) else None,
            "titles_won": sr.titles_won,
            "ace_rate": round(float(sr.ace_rate) * 100, 2) if pd.notna(sr.ace_rate) else None,
            "df_rate": round(float(sr.df_rate) * 100, 2) if pd.notna(sr.df_rate) else None,
            "first_serve_in_pct": round(float(sr.first_serve_in_pct) * 100, 1) if pd.notna(sr.first_serve_in_pct) else None,
            "first_serve_won_pct": round(float(sr.first_serve_won_pct) * 100, 1) if pd.notna(sr.first_serve_won_pct) else None,
            "second_serve_won_pct": round(float(sr.second_serve_won_pct) * 100, 1) if pd.notna(sr.second_serve_won_pct) else None,
            "service_pts_won_pct": round(float(sr.service_pts_won_pct) * 100, 1) if pd.notna(sr.service_pts_won_pct) else None,
            "bp_saved_pct": round(float(sr.bp_saved_pct) * 100, 1) if pd.notna(sr.bp_saved_pct) else None,
        }))

    # Recent matches
    m = eng.matches[(eng.matches["winner_id"] == player_id) | (eng.matches["loser_id"] == player_id)]
    if surface and surface.capitalize() in VALID_SURFACES:
        m = m[m["surface"] == surface.capitalize()]
    m = m.sort_values("match_date", ascending=False).head(match_limit)

    recent_matches = []
    for mr in m.itertuples(index=False):
        won = bool(mr.winner_id == player_id)
        recent_matches.append(_clean_dict({
            "date": mr.match_date.strftime("%Y-%m-%d"),
            "tournament": str(mr.tourney_name),
            "tourney_level": str(mr.tourney_level),
            "surface": str(mr.surface),
            "round": str(mr.round),
            "best_of": int(mr.best_of) if pd.notna(mr.best_of) else None,
            "opponent": str(mr.loser_name if won else mr.winner_name),
            "opponent_id": int(mr.loser_id if won else mr.winner_id),
            "won": won,
            "score": str(mr.score) if pd.notna(mr.score) else "",
        }))

    # Ranking history (sampled if large so chart stays crisp)
    ranking_history = _get_player_ranking_history(player_id)

    profile = _clean_dict({
        "player_id": r["player_id"],
        "player_name": r["player_name"],
        "hand": r["hand"],
        "ioc": r["ioc"],
        "height_cm": r["height_cm"],
        "dob": r["dob"],
        "first_match_date": r["first_match_date"],
        "last_match_date": r["last_match_date"],
        "matches_played": r["matches_played"],
        "wins": r["wins"],
        "losses": r["losses"],
        "win_rate": round(float(r["win_rate"]) * 100, 1) if pd.notna(r["win_rate"]) else None,
        "best_rank": r["best_rank"],
        "latest_rank": r["latest_rank"],
        "latest_rank_points": r["latest_rank_points"],
        "titles_won": r["titles_won"],
        "grand_slam_titles": r["grand_slam_titles"],
        "masters_titles": r["masters_titles"],
        "ace_rate": round(float(r["ace_rate"]) * 100, 2) if pd.notna(r["ace_rate"]) else None,
        "df_rate": round(float(r["df_rate"]) * 100, 2) if pd.notna(r["df_rate"]) else None,
        "first_serve_in_pct": round(float(r["first_serve_in_pct"]) * 100, 1) if pd.notna(r["first_serve_in_pct"]) else None,
        "first_serve_won_pct": round(float(r["first_serve_won_pct"]) * 100, 1) if pd.notna(r["first_serve_won_pct"]) else None,
        "second_serve_won_pct": round(float(r["second_serve_won_pct"]) * 100, 1) if pd.notna(r["second_serve_won_pct"]) else None,
        "service_pts_won_pct": round(float(r["service_pts_won_pct"]) * 100, 1) if pd.notna(r["service_pts_won_pct"]) else None,
        "bp_saved_pct": round(float(r["bp_saved_pct"]) * 100, 1) if pd.notna(r["bp_saved_pct"]) else None,
        "elo_overall": round(float(r["elo_overall"]), 1) if pd.notna(r["elo_overall"]) else None,
    })

    return {
        "profile": profile,
        "dyn_elo": dyn_elo,
        "surfaces": surfaces,
        "recent_matches": recent_matches,
        "ranking_history": ranking_history,
        "data_coverage": {
            "local_max_date": eng.local_max_date,
        },
    }


@app.post("/api/predict")
def predict_match(req: PredictRequest) -> dict[str, Any]:
    eng = state.engine
    if req.player_1.strip().lower() == req.player_2.strip().lower():
        raise HTTPException(status_code=400, detail="Please select two different players.")

    surface = req.surface.capitalize()
    if surface not in VALID_SURFACES:
        raise HTTPException(status_code=400, detail=f"Unsupported surface '{req.surface}'. Must be one of {VALID_SURFACES}.")
    if req.tourney_level not in VALID_TOURNEY_LEVELS:
        raise HTTPException(status_code=400, detail=f"Unsupported tourney_level '{req.tourney_level}'. Must be one of {VALID_TOURNEY_LEVELS}.")
    if req.best_of not in (3, 5):
        raise HTTPException(status_code=400, detail="best_of must be 3 or 5.")
    if req.round_name not in ROUND_ORDER:
        raise HTTPException(status_code=400, detail=f"Unsupported round '{req.round_name}'.")

    try:
        p1_row = eng.find_player(req.player_1)
        p2_row = eng.find_player(req.player_2)
        if int(p1_row["player_id"]) == int(p2_row["player_id"]):
            raise HTTPException(status_code=400, detail="Please select two different players.")

        result = eng.predict(
            player_1=str(p1_row["player_name"]),
            player_2=str(p2_row["player_name"]),
            surface=surface,
            tourney_level=req.tourney_level,
            best_of=req.best_of,
            round_name=req.round_name,
            use_live_api=req.use_live_api,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    pred_id = str(uuid.uuid4())
    state.prediction_cache[pred_id] = result
    if len(state.prediction_cache) > MAX_CACHED_PREDICTIONS:
        state.prediction_cache.popitem(last=False)

    return _clean_dict({
        "prediction_id": pred_id,
        "p1_name": result.p1_name,
        "p2_name": result.p2_name,
        "surface": result.surface,
        "tourney_level": result.tourney_level,
        "best_of": result.best_of,
        "round_name": result.round_name,
        "xgb_p1_prob": result.xgb_p1_prob,
        "lr_p1_prob": result.lr_p1_prob,
        "rf_p1_prob": result.rf_p1_prob,
        "predicted_winner": result.predicted_winner,
        "confidence_pct": result.confidence_pct,
        "consensus_label": result.consensus_label,
        "shap_drivers": result.shap_drivers,
        "match_brief": result.match_brief,
        "local_max_date": eng.local_max_date,
    })


@app.post("/api/report")
def generate_report(req: ReportRequest) -> dict[str, Any]:
    result: MatchPredictionResult | None = None
    if req.prediction_id and req.prediction_id in state.prediction_cache:
        result = state.prediction_cache[req.prediction_id]
    elif req.player_1 and req.player_2:
        try:
            result = state.engine.predict(
                player_1=req.player_1,
                player_2=req.player_2,
                surface=req.surface,
                tourney_level=req.tourney_level,
                best_of=req.best_of,
                round_name=req.round_name,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        raise HTTPException(status_code=404, detail="Prediction session expired or missing. Please run prediction again.")

    provider = req.provider if req.provider in ("auto", "template", "gemini", "openai") else "auto"
    explanation, backend_used = explain_prediction(result, provider=provider)
    llm_err = get_last_llm_error()
    return {
        "report_markdown": explanation,
        "backend_used": backend_used,
        "llm_error": llm_err,
    }


@app.post("/api/chat")
def chat_match(req: ChatRequest) -> dict[str, Any]:
    result = state.prediction_cache.get(req.prediction_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Prediction session not found. Please generate a prediction first.")

    provider = req.provider if req.provider in ("auto", "template", "gemini", "openai") else "auto"
    reply, backend_used = chat_about_match(
        result,
        req.question,
        history=req.history,
        provider=provider,
        engine=state.engine,
    )
    return {
        "reply": reply,
        "backend_used": backend_used,
    }


@app.get("/api/h2h")
def get_h2h(
    p1: int = Query(..., description="Player 1 ID"),
    p2: int = Query(..., description="Player 2 ID"),
) -> dict[str, Any]:
    if p1 == p2:
        raise HTTPException(status_code=400, detail="Please select two different players for Head-to-Head.")

    eng = state.engine
    p1_df = eng.profiles[eng.profiles["player_id"] == p1]
    p2_df = eng.profiles[eng.profiles["player_id"] == p2]
    if len(p1_df) == 0 or len(p2_df) == 0:
        raise HTTPException(status_code=404, detail="One or both player IDs were not found.")

    r1, r2 = p1_df.iloc[0], p2_df.iloc[0]

    meetings = eng.matches[
        ((eng.matches["winner_id"] == p1) & (eng.matches["loser_id"] == p2))
        | ((eng.matches["winner_id"] == p2) & (eng.matches["loser_id"] == p1))
    ].sort_values("match_date", ascending=False)

    p1_wins = int((meetings["winner_id"] == p1).sum())
    p2_wins = int((meetings["winner_id"] == p2).sum())

    surface_breakdown = []
    for surf in VALID_SURFACES:
        sm = meetings[meetings["surface"] == surf]
        surface_breakdown.append({
            "surface": surf,
            "total": int(len(sm)),
            "p1_wins": int((sm["winner_id"] == p1).sum()),
            "p2_wins": int((sm["winner_id"] == p2).sum()),
        })

    recent_meetings = []
    for mr in meetings.head(30).itertuples(index=False):
        recent_meetings.append(_clean_dict({
            "date": mr.match_date.strftime("%Y-%m-%d"),
            "tournament": str(mr.tourney_name),
            "tourney_level": str(mr.tourney_level),
            "surface": str(mr.surface),
            "round": str(mr.round),
            "best_of": int(mr.best_of) if pd.notna(mr.best_of) else None,
            "winner_id": int(mr.winner_id),
            "winner_name": str(mr.winner_name),
            "score": str(mr.score) if pd.notna(mr.score) else "",
        }))

    def _p_summary(row: pd.Series) -> dict[str, Any]:
        pid = int(row["player_id"])
        dyn = eng.dyn_elo[eng.dyn_elo["player_id"] == pid]
        dyn_overall = float(dyn.iloc[0]["dyn_elo_overall"]) if len(dyn) > 0 else None
        return _clean_dict({
            "player_id": pid,
            "player_name": row["player_name"],
            "ioc": row["ioc"],
            "hand": row["hand"],
            "height_cm": row["height_cm"],
            "latest_rank": row["latest_rank"],
            "best_rank": row["best_rank"],
            "matches_played": row["matches_played"],
            "wins": row["wins"],
            "losses": row["losses"],
            "win_rate": round(float(row["win_rate"]) * 100, 1) if pd.notna(row["win_rate"]) else None,
            "titles_won": row["titles_won"],
            "grand_slam_titles": row["grand_slam_titles"],
            "ace_rate": round(float(row["ace_rate"]) * 100, 2) if pd.notna(row["ace_rate"]) else None,
            "first_serve_won_pct": round(float(row["first_serve_won_pct"]) * 100, 1) if pd.notna(row["first_serve_won_pct"]) else None,
            "service_pts_won_pct": round(float(row["service_pts_won_pct"]) * 100, 1) if pd.notna(row["service_pts_won_pct"]) else None,
            "bp_saved_pct": round(float(row["bp_saved_pct"]) * 100, 1) if pd.notna(row["bp_saved_pct"]) else None,
            "dyn_elo_overall": round(dyn_overall, 1) if dyn_overall is not None else None,
        })

    return {
        "player_1": _p_summary(r1),
        "player_2": _p_summary(r2),
        "total_meetings": int(len(meetings)),
        "p1_wins": p1_wins,
        "p2_wins": p2_wins,
        "surface_breakdown": surface_breakdown,
        "recent_meetings": recent_meetings,
        "local_max_date": eng.local_max_date,
    }


@app.get("/api/insights/historical")
def get_historical_insights(
    surface: str | None = Query(default=None),
    tourney_level: str | None = Query(default=None),
    year_from: int | None = Query(default=None),
    year_to: int | None = Query(default=None),
) -> dict[str, Any]:
    m = state.engine.matches.copy()
    m["year"] = m["match_date"].dt.year

    if surface and surface.capitalize() in VALID_SURFACES:
        m = m[m["surface"] == surface.capitalize()]
    if tourney_level and tourney_level in VALID_TOURNEY_LEVELS:
        m = m[m["tourney_level"] == tourney_level]
    if year_from is not None:
        m = m[m["year"] >= year_from]
    if year_to is not None:
        m = m[m["year"] <= year_to]

    by_year = (
        m.groupby(["year", "surface"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("year")
    )
    year_rows = []
    for row in by_year.itertuples(index=False):
        hard = int(getattr(row, "Hard", 0))
        clay = int(getattr(row, "Clay", 0))
        grass = int(getattr(row, "Grass", 0))
        year_rows.append({
            "year": int(row.year),
            "Hard": hard,
            "Clay": clay,
            "Grass": grass,
            "total": hard + clay + grass,
            "incomplete": int(row.year) == 2026,
        })

    surf_counts = m["surface"].value_counts().to_dict()
    level_counts = m["tourney_level"].value_counts().to_dict()
    level_labels = {
        "A": "ATP 250 / 500",
        "M": "Masters 1000",
        "G": "Grand Slam",
        "F": "Tour Finals",
    }

    return {
        "total_matches": int(len(m)),
        "min_date": state.engine.matches["match_date"].min().strftime("%Y-%m-%d"),
        "max_date": state.engine.local_max_date,
        "incomplete_seasons": [2026],
        "exclusions_note": (
            "Processed match archive includes ATP tour-level singles on Hard, Clay, and Grass "
            "(Grand Slams, Masters 1000, ATP 250/500, and Tour Finals). "
            "Davis Cup (D), Olympics (O), and Carpet matches are excluded by the data cleaning pipeline."
        ),
        "by_year": year_rows,
        "by_surface": [{"surface": k, "count": int(v)} for k, v in surf_counts.items()],
        "by_level": [
            {"level": k, "label": level_labels.get(k, k), "count": int(v)}
            for k, v in level_counts.items()
        ],
    }


@app.get("/api/insights/models")
def get_model_insights() -> dict[str, Any]:
    models_data = []
    for slug in ("xgboost", "logistic_regression", "random_forest"):
        metrics_path = V3_REPORTS_DIR / slug / "metrics.json"
        if metrics_path.exists():
            models_data.append(json.loads(metrics_path.read_text(encoding="utf-8")))

    comparison_path = V3_REPORTS_DIR / "comparison" / "v1_v2_v3_comparison.csv"
    comparison_rows = []
    if comparison_path.exists():
        cdf = pd.read_csv(comparison_path)
        comparison_rows = [_clean_dict(r) for r in cdf.to_dict(orient="records")]

    fi_path = V3_REPORTS_DIR / "xgboost" / "feature_importance.csv"
    feature_importance = []
    if fi_path.exists():
        fdf = pd.read_csv(fi_path)
        feature_importance = [_clean_dict(r) for r in fdf.to_dict(orient="records")]

    return {
        "splits": {
            "train": {"years": f"{TRAIN_YEARS[0]}–{TRAIN_YEARS[1]}", "n_samples": 30368},
            "validation": {"years": f"{VAL_YEARS[0]}–{VAL_YEARS[1]}", "n_samples": 5437},
            "test": {"years": f"{TEST_YEARS[0]}–{TEST_YEARS[1]}", "n_samples": 5401},
        },
        "models": models_data,
        "version_comparison": comparison_rows,
        "feature_importance": feature_importance,
    }
