"""Load, clean, and filter raw ATP data; build player profiles and surface statistics."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    PROCESSED_DIR,
    RAW_MATCHES_DIR,
    RAW_PLAYERS_FILE,
    ROUND_ORDER,
    VALID_SURFACES,
    VALID_TOURNEY_LEVELS,
)

logger = logging.getLogger(__name__)

# Columns to keep in matches_clean.csv (relevant to modeling, Elo, rolling stats, and LLM context)
MATCH_KEEP_COLUMNS = [
    "match_id",
    "tourney_id",
    "tourney_name",
    "surface",
    "draw_size",
    "tourney_level",
    "tourney_date",
    "match_date",
    "year",
    "match_num",
    "round",
    "round_order",
    "best_of",
    "score",
    "minutes",
    "is_retirement",
    "winner_id",
    "winner_name",
    "winner_seed",
    "winner_entry",
    "winner_hand",
    "winner_ht",
    "winner_ioc",
    "winner_age",
    "winner_rank",
    "winner_rank_points",
    "loser_id",
    "loser_name",
    "loser_seed",
    "loser_entry",
    "loser_hand",
    "loser_ht",
    "loser_ioc",
    "loser_age",
    "loser_rank",
    "loser_rank_points",
    "w_ace",
    "w_df",
    "w_svpt",
    "w_1stIn",
    "w_1stWon",
    "w_2ndWon",
    "w_SvGms",
    "w_bpSaved",
    "w_bpFaced",
    "l_ace",
    "l_df",
    "l_svpt",
    "l_1stIn",
    "l_1stWon",
    "l_2ndWon",
    "l_SvGms",
    "l_bpSaved",
    "l_bpFaced",
]


def load_raw_matches(matches_dir: Path = RAW_MATCHES_DIR) -> pd.DataFrame:
    """Load and concatenate all yearly ATP match CSV files."""
    files = sorted(matches_dir.glob("atp_matches_*.csv"))
    if not files:
        raise FileNotFoundError(f"No match CSV files found in {matches_dir}")

    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d raw matches from %d files.", len(df), len(files))
    return df


def load_raw_players(players_file: Path = RAW_PLAYERS_FILE) -> pd.DataFrame:
    """Load ATP players metadata."""
    if not players_file.exists():
        raise FileNotFoundError(f"Players file not found: {players_file}")
    players = pd.read_csv(players_file, low_memory=False)
    players["player_name"] = (
        players["name_first"].fillna("").str.strip()
        + " "
        + players["name_last"].fillna("").str.strip()
    ).str.strip()
    players["hand"] = players["hand"].fillna("U").replace("", "U")
    return players


def clean_matches(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Filter irrelevant matches, standardize types, and sort chronologically."""
    df = raw_df.copy()
    initial_count = len(df)

    # 1. Drop matches with missing player IDs
    df = df.dropna(subset=["winner_id", "loser_id", "tourney_date"]).copy()
    df["winner_id"] = df["winner_id"].astype(int)
    df["loser_id"] = df["loser_id"].astype(int)

    # 2. Remove walkovers / defaults where no real match was played
    score_str = df["score"].fillna("").astype(str)
    walkover_mask = score_str.str.contains(r"\bW/O\b|\bDEF\b|Default|Walkover", case=False, regex=True)
    df = df[~walkover_mask].copy()
    logger.info("Removed %d walkover/default matches.", int(walkover_mask.sum()))

    # 3. Filter tourney_level and surface
    df = df[df["tourney_level"].isin(VALID_TOURNEY_LEVELS)].copy()
    df = df[df["surface"].isin(VALID_SURFACES)].copy()
    logger.info(
        "Filtered to tourney_levels=%s and surfaces=%s: %d -> %d matches.",
        VALID_TOURNEY_LEVELS,
        VALID_SURFACES,
        initial_count,
        len(df),
    )

    # 4. Dates, year, and retirement flag
    df["tourney_date"] = pd.to_numeric(df["tourney_date"], errors="coerce").astype("Int64")
    df["match_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["match_date"]).copy()
    df["year"] = df["match_date"].dt.year.astype(int)
    df["is_retirement"] = df["score"].fillna("").astype(str).str.contains(r"\bRET\b", case=False, regex=True)

    # 5. Standardize categorical & numeric columns
    for side in ("winner", "loser"):
        df[f"{side}_hand"] = df[f"{side}_hand"].fillna("U").replace("", "U")
        for col in ("ht", "age", "rank", "rank_points", "seed"):
            df[f"{side}_{col}"] = pd.to_numeric(df[f"{side}_{col}"], errors="coerce")

    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int)
    df["draw_size"] = pd.to_numeric(df["draw_size"], errors="coerce")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    # Clean implausible match durations (e.g. <= 0 or > 700 mins)
    df.loc[(df["minutes"] <= 0) | (df["minutes"] > 700), "minutes"] = np.nan

    # 6. Deterministic chronological sort
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(99).astype(int)
    df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values(
        by=["tourney_date", "tourney_id", "round_order", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Unique sequential match_id
    df["match_id"] = np.arange(1, len(df) + 1, dtype=int)

    # Deduplicate if any identical match_num/tourney_id/players exist
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["tourney_id", "winner_id", "loser_id", "round"], keep="first").reset_index(drop=True)
    if len(df) < before_dedup:
        logger.info("Dropped %d duplicate match rows.", before_dedup - len(df))
        df["match_id"] = np.arange(1, len(df) + 1, dtype=int)

    return df[MATCH_KEEP_COLUMNS]


def _build_player_match_long(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Expand matches into two rows per match (winner perspective and loser perspective)."""
    w_df = pd.DataFrame({
        "player_id": matches_df["winner_id"],
        "player_name": matches_df["winner_name"],
        "hand": matches_df["winner_hand"],
        "ioc": matches_df["winner_ioc"],
        "ht": matches_df["winner_ht"],
        "rank": matches_df["winner_rank"],
        "rank_points": matches_df["winner_rank_points"],
        "surface": matches_df["surface"],
        "tourney_level": matches_df["tourney_level"],
        "round": matches_df["round"],
        "match_date": matches_df["match_date"],
        "won": 1,
        "ace": matches_df["w_ace"],
        "df": matches_df["w_df"],
        "svpt": matches_df["w_svpt"],
        "1stIn": matches_df["w_1stIn"],
        "1stWon": matches_df["w_1stWon"],
        "2ndWon": matches_df["w_2ndWon"],
        "bpSaved": matches_df["w_bpSaved"],
        "bpFaced": matches_df["w_bpFaced"],
    })

    l_df = pd.DataFrame({
        "player_id": matches_df["loser_id"],
        "player_name": matches_df["loser_name"],
        "hand": matches_df["loser_hand"],
        "ioc": matches_df["loser_ioc"],
        "ht": matches_df["loser_ht"],
        "rank": matches_df["loser_rank"],
        "rank_points": matches_df["loser_rank_points"],
        "surface": matches_df["surface"],
        "tourney_level": matches_df["tourney_level"],
        "round": matches_df["round"],
        "match_date": matches_df["match_date"],
        "won": 0,
        "ace": matches_df["l_ace"],
        "df": matches_df["l_df"],
        "svpt": matches_df["l_svpt"],
        "1stIn": matches_df["l_1stIn"],
        "1stWon": matches_df["l_1stWon"],
        "2ndWon": matches_df["l_2ndWon"],
        "bpSaved": matches_df["l_bpSaved"],
        "bpFaced": matches_df["l_bpFaced"],
    })

    long_df = pd.concat([w_df, l_df], ignore_index=True)
    long_df = long_df.sort_values(["player_id", "match_date"], kind="mergesort").reset_index(drop=True)
    return long_df


def _compute_serve_aggregates(grouped: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
    """Compute aggregated serve efficiency metrics from summed counts."""
    sums = grouped[["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "bpSaved", "bpFaced"]].sum()
    svpt = sums["svpt"].replace(0, np.nan)
    first_in = sums["1stIn"].replace(0, np.nan)
    second_att = (sums["svpt"] - sums["1stIn"]).replace(0, np.nan)
    bp_faced = sums["bpFaced"].replace(0, np.nan)

    return pd.DataFrame({
        "ace_rate": (sums["ace"] / svpt).round(4),
        "df_rate": (sums["df"] / svpt).round(4),
        "first_serve_in_pct": (sums["1stIn"] / svpt).round(4),
        "first_serve_won_pct": (sums["1stWon"] / first_in).round(4),
        "second_serve_won_pct": (sums["2ndWon"] / second_att).round(4),
        "service_pts_won_pct": ((sums["1stWon"] + sums["2ndWon"]) / svpt).round(4),
        "bp_saved_pct": (sums["bpSaved"] / bp_faced).round(4),
    })


def build_player_profiles(matches_df: pd.DataFrame, players_df: pd.DataFrame) -> pd.DataFrame:
    """Build consolidated player profiles from cleaned matches and player metadata."""
    long_df = _build_player_match_long(matches_df)
    long_df["is_title"] = ((long_df["won"] == 1) & (long_df["round"] == "F")).astype(int)
    long_df["is_gs_title"] = ((long_df["is_title"] == 1) & (long_df["tourney_level"] == "G")).astype(int)
    long_df["is_masters_title"] = ((long_df["is_title"] == 1) & (long_df["tourney_level"] == "M")).astype(int)

    grp = long_df.groupby("player_id", sort=True)
    agg = grp.agg(
        player_name=("player_name", "last"),
        hand=("hand", "last"),
        ioc=("ioc", "last"),
        height_cm=("ht", "median"),
        first_match_date=("match_date", "min"),
        last_match_date=("match_date", "max"),
        matches_played=("won", "count"),
        wins=("won", "sum"),
        best_rank=("rank", "min"),
        latest_rank=("rank", "last"),
        latest_rank_points=("rank_points", "last"),
        titles_won=("is_title", "sum"),
        grand_slam_titles=("is_gs_title", "sum"),
        masters_titles=("is_masters_title", "sum"),
    )
    agg["losses"] = agg["matches_played"] - agg["wins"]
    agg["win_rate"] = (agg["wins"] / agg["matches_played"]).round(4)

    serve_stats = _compute_serve_aggregates(grp)
    profiles = agg.join(serve_stats).reset_index()

    # Enrich missing metadata from atp_players.csv
    meta = players_df[["player_id", "player_name", "hand", "ioc", "height", "dob"]].drop_duplicates("player_id")
    profiles = profiles.merge(meta, on="player_id", how="left", suffixes=("", "_meta"))
    profiles["player_name"] = profiles["player_name"].fillna(profiles["player_name_meta"])
    profiles["hand"] = profiles["hand"].where(profiles["hand"] != "U", profiles["hand_meta"].fillna("U"))
    profiles["ioc"] = profiles["ioc"].fillna(profiles["ioc_meta"])
    profiles["height_cm"] = profiles["height_cm"].fillna(profiles["height"])
    profiles["dob"] = pd.to_datetime(
        pd.to_numeric(profiles["dob"], errors="coerce").dropna().astype(int).astype(str),
        format="%Y%m%d",
        errors="coerce",
    ).reindex(profiles.index)

    profiles = profiles.drop(columns=["player_name_meta", "hand_meta", "ioc_meta", "height"])
    profiles = profiles.sort_values(["matches_played", "wins"], ascending=[False, False]).reset_index(drop=True)
    return profiles


def build_surface_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-player, per-surface career statistics."""
    long_df = _build_player_match_long(matches_df)
    long_df["is_title"] = ((long_df["won"] == 1) & (long_df["round"] == "F")).astype(int)

    grp = long_df.groupby(["player_id", "surface"], sort=True)
    agg = grp.agg(
        player_name=("player_name", "last"),
        matches_played=("won", "count"),
        wins=("won", "sum"),
        titles_won=("is_title", "sum"),
    )
    agg["losses"] = agg["matches_played"] - agg["wins"]
    agg["win_rate"] = (agg["wins"] / agg["matches_played"]).round(4)

    serve_stats = _compute_serve_aggregates(grp)
    surface_stats = agg.join(serve_stats).reset_index()
    surface_stats = surface_stats.sort_values(
        ["player_id", "matches_played"], ascending=[True, False]
    ).reset_index(drop=True)
    return surface_stats


def run_cleaning_pipeline(output_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute data cleaning, player profile creation, and surface statistics generation."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_matches = load_raw_matches()
    raw_players = load_raw_players()

    matches_clean = clean_matches(raw_matches)
    player_profiles = build_player_profiles(matches_clean, raw_players)
    surface_stats = build_surface_stats(matches_clean)

    matches_clean.to_csv(output_dir / "matches_clean.csv", index=False)
    player_profiles.to_csv(output_dir / "player_profiles.csv", index=False)
    surface_stats.to_csv(output_dir / "player_surface_stats.csv", index=False)

    logger.info(
        "Saved cleaned data: %d matches, %d player profiles, %d surface-stat rows.",
        len(matches_clean),
        len(player_profiles),
        len(surface_stats),
    )
    return matches_clean, player_profiles, surface_stats
