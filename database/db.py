"""PostgreSQL connection, schema definition, and query helpers for CourtIQ."""

from __future__ import annotations

import os
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from backend.ml.config import load_local_env

load_local_env()


def get_database_url() -> str:
    """Return a SQLAlchemy-compatible PostgreSQL URL from DATABASE_URL, or empty string."""
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return ""
    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def is_postgres_configured() -> bool:
    return bool(get_database_url())


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS players (
        player_id BIGINT PRIMARY KEY,
        player_name TEXT NOT NULL,
        hand TEXT,
        ioc TEXT,
        height_cm DOUBLE PRECISION,
        dob TEXT,
        first_match_date TEXT,
        last_match_date TEXT,
        matches_played INT NOT NULL DEFAULT 0,
        wins INT NOT NULL DEFAULT 0,
        losses INT NOT NULL DEFAULT 0,
        win_rate DOUBLE PRECISION,
        best_rank DOUBLE PRECISION,
        latest_rank DOUBLE PRECISION,
        latest_rank_points DOUBLE PRECISION,
        titles_won INT NOT NULL DEFAULT 0,
        grand_slam_titles INT NOT NULL DEFAULT 0,
        masters_titles INT NOT NULL DEFAULT 0,
        ace_rate DOUBLE PRECISION,
        df_rate DOUBLE PRECISION,
        first_serve_in_pct DOUBLE PRECISION,
        first_serve_won_pct DOUBLE PRECISION,
        second_serve_won_pct DOUBLE PRECISION,
        service_pts_won_pct DOUBLE PRECISION,
        bp_saved_pct DOUBLE PRECISION,
        elo_overall DOUBLE PRECISION,
        elo_hard DOUBLE PRECISION,
        elo_clay DOUBLE PRECISION,
        elo_grass DOUBLE PRECISION,
        dyn_elo_overall DOUBLE PRECISION,
        dyn_elo_hard DOUBLE PRECISION,
        dyn_elo_clay DOUBLE PRECISION,
        dyn_elo_grass DOUBLE PRECISION
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_players_name_lower ON players (LOWER(player_name));",
    "CREATE INDEX IF NOT EXISTS idx_players_matches_played ON players (matches_played DESC);",
    """
    CREATE TABLE IF NOT EXISTS player_surface_stats (
        player_id BIGINT NOT NULL,
        surface TEXT NOT NULL,
        player_name TEXT,
        matches_played INT NOT NULL DEFAULT 0,
        wins INT NOT NULL DEFAULT 0,
        losses INT NOT NULL DEFAULT 0,
        titles_won INT NOT NULL DEFAULT 0,
        win_rate DOUBLE PRECISION,
        ace_rate DOUBLE PRECISION,
        df_rate DOUBLE PRECISION,
        first_serve_in_pct DOUBLE PRECISION,
        first_serve_won_pct DOUBLE PRECISION,
        second_serve_won_pct DOUBLE PRECISION,
        service_pts_won_pct DOUBLE PRECISION,
        bp_saved_pct DOUBLE PRECISION,
        PRIMARY KEY (player_id, surface)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        match_date DATE NOT NULL,
        year INT NOT NULL,
        tourney_name TEXT,
        surface TEXT NOT NULL,
        tourney_level TEXT NOT NULL,
        round TEXT,
        best_of INT,
        score TEXT,
        winner_id BIGINT NOT NULL,
        winner_name TEXT,
        loser_id BIGINT NOT NULL,
        loser_name TEXT,
        winner_age DOUBLE PRECISION,
        loser_age DOUBLE PRECISION,
        w_ace DOUBLE PRECISION,
        w_df DOUBLE PRECISION,
        w_svpt DOUBLE PRECISION,
        "w_1stIn" DOUBLE PRECISION,
        "w_1stWon" DOUBLE PRECISION,
        "w_2ndWon" DOUBLE PRECISION,
        "w_bpSaved" DOUBLE PRECISION,
        "w_bpFaced" DOUBLE PRECISION,
        l_ace DOUBLE PRECISION,
        l_df DOUBLE PRECISION,
        l_svpt DOUBLE PRECISION,
        "l_1stIn" DOUBLE PRECISION,
        "l_1stWon" DOUBLE PRECISION,
        "l_2ndWon" DOUBLE PRECISION,
        "l_bpSaved" DOUBLE PRECISION,
        "l_bpFaced" DOUBLE PRECISION
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_matches_date ON matches (match_date DESC);",
    "CREATE INDEX IF NOT EXISTS idx_matches_winner ON matches (winner_id, match_date DESC);",
    "CREATE INDEX IF NOT EXISTS idx_matches_loser ON matches (loser_id, match_date DESC);",
    "CREATE INDEX IF NOT EXISTS idx_matches_surface_level ON matches (surface, tourney_level, year);",
    """
    CREATE TABLE IF NOT EXISTS rankings (
        player_id BIGINT NOT NULL,
        ranking_date DATE NOT NULL,
        rank INT NOT NULL,
        points DOUBLE PRECISION,
        PRIMARY KEY (player_id, ranking_date)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_rankings_player_date ON rankings (player_id, ranking_date ASC);",
]


def init_schema(engine: Engine | None = None) -> None:
    eng = engine or get_engine()
    with eng.begin() as conn:
        for stmt in SCHEMA_STATEMENTS:
            conn.execute(text(stmt))
