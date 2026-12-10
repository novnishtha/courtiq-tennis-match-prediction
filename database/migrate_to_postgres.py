"""Migrate CourtIQ processed datasets and ATP rankings into PostgreSQL using fast COPY."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.config import MODELS_DIR, PROCESSED_DIR, RAW_RANKINGS_DIR
from database.db import get_engine, init_schema, is_postgres_configured


def _copy_dataframe(raw_conn, table_name: str, df: pd.DataFrame) -> int:
    """Bulk-load a DataFrame into PostgreSQL via COPY FROM STDIN."""
    if df.empty:
        return 0
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(f'"{c}"' for c in df.columns)
    sql = f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
    with raw_conn.cursor() as cur:
        with cur.copy(sql) as copy:
            while chunk := buf.read(65536):
                copy.write(chunk)
    return len(df)


def migrate(truncate: bool = True) -> None:
    if not is_postgres_configured():
        raise SystemExit(
            "ERROR: DATABASE_URL is not set. Add DATABASE_URL=postgresql://... to .env or your shell environment."
        )

    engine = get_engine()
    if truncate:
        print("Resetting PostgreSQL tables...")
        from sqlalchemy import text
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS rankings, matches, player_surface_stats, players;"))
    print("Initializing PostgreSQL schema...")
    init_schema(engine)

    # 1. Players + Dynamic Elo
    print("Loading player_profiles.csv + player_dyn_elo.csv...")
    profiles = pd.read_csv(PROCESSED_DIR / "player_profiles.csv", low_memory=False)
    dyn_elo = pd.read_csv(MODELS_DIR / "v3" / "player_dyn_elo.csv", low_memory=False)
    players_df = profiles.merge(
        dyn_elo[["player_id", "dyn_elo_overall", "dyn_elo_hard", "dyn_elo_clay", "dyn_elo_grass"]],
        on="player_id",
        how="left",
    )
    player_cols = [
        "player_id", "player_name", "hand", "ioc", "height_cm", "dob",
        "first_match_date", "last_match_date", "matches_played", "wins", "losses",
        "win_rate", "best_rank", "latest_rank", "latest_rank_points", "titles_won",
        "grand_slam_titles", "masters_titles", "ace_rate", "df_rate",
        "first_serve_in_pct", "first_serve_won_pct", "second_serve_won_pct",
        "service_pts_won_pct", "bp_saved_pct", "elo_overall", "elo_hard",
        "elo_clay", "elo_grass", "dyn_elo_overall", "dyn_elo_hard",
        "dyn_elo_clay", "dyn_elo_grass",
    ]
    players_df = players_df[player_cols].drop_duplicates(subset=["player_id"])
    for int_col in ("player_id", "matches_played", "wins", "losses", "titles_won", "grand_slam_titles", "masters_titles"):
        players_df[int_col] = pd.to_numeric(players_df[int_col], errors="coerce").fillna(0).astype("int64")

    # 2. Surface stats
    print("Loading player_surface_stats.csv...")
    surf_df = pd.read_csv(PROCESSED_DIR / "player_surface_stats.csv", low_memory=False)
    surf_cols = [
        "player_id", "surface", "player_name", "matches_played", "wins", "losses",
        "titles_won", "win_rate", "ace_rate", "df_rate", "first_serve_in_pct",
        "first_serve_won_pct", "second_serve_won_pct", "service_pts_won_pct", "bp_saved_pct",
    ]
    surf_df = surf_df[surf_cols].drop_duplicates(subset=["player_id", "surface"])
    for int_col in ("player_id", "matches_played", "wins", "losses", "titles_won"):
        surf_df[int_col] = pd.to_numeric(surf_df[int_col], errors="coerce").fillna(0).astype("int64")

    # 3. Matches
    print("Loading matches_clean.csv...")
    match_cols = [
        "match_id", "match_date", "year", "tourney_name", "surface", "tourney_level",
        "round", "best_of", "score", "winner_id", "winner_name", "loser_id", "loser_name",
        "winner_age", "loser_age", "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon",
        "w_2ndWon", "w_bpSaved", "w_bpFaced", "l_ace", "l_df", "l_svpt", "l_1stIn",
        "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
    ]
    matches_df = pd.read_csv(PROCESSED_DIR / "matches_clean.csv", usecols=match_cols, low_memory=False)
    matches_df = matches_df[match_cols].drop_duplicates(subset=["match_id"])
    for int_col in ("year", "winner_id", "loser_id"):
        matches_df[int_col] = pd.to_numeric(matches_df[int_col], errors="coerce").fillna(0).astype("int64")
    matches_df["best_of"] = pd.to_numeric(matches_df["best_of"], errors="coerce").astype("Int64")

    # 4. Rankings (filtered to known players to keep cloud DB lean and fast)
    print("Loading raw ATP rankings...")
    known_ids = set(players_df["player_id"].tolist())
    rk_frames = []
    if RAW_RANKINGS_DIR.exists():
        for csv_path in sorted(RAW_RANKINGS_DIR.glob("atp_rankings_*.csv")):
            df = pd.read_csv(csv_path, usecols=["ranking_date", "rank", "player", "points"], low_memory=False)
            df = df.dropna(subset=["ranking_date", "rank", "player"])
            df["player"] = pd.to_numeric(df["player"], errors="coerce")
            df = df[df["player"].isin(known_ids)]
            rk_frames.append(df)
    if rk_frames:
        rk_df = pd.concat(rk_frames, ignore_index=True)
        rk_df["ranking_date"] = pd.to_datetime(
            rk_df["ranking_date"].astype("int64").astype(str), format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        rk_df = rk_df.dropna(subset=["ranking_date"])
        rk_df = rk_df.rename(columns={"player": "player_id"})
        rk_df["player_id"] = rk_df["player_id"].astype("int64")
        rk_df["rank"] = pd.to_numeric(rk_df["rank"], errors="coerce").astype("int64")
        rk_df = rk_df[["player_id", "ranking_date", "rank", "points"]].drop_duplicates(
            subset=["player_id", "ranking_date"]
        )
    else:
        rk_df = pd.DataFrame(columns=["player_id", "ranking_date", "rank", "points"])

    raw_conn = engine.raw_connection()
    try:
        if truncate:
            print("Truncating existing tables...")
            with raw_conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE rankings, matches, player_surface_stats, players;")
            raw_conn.commit()

        n_p = _copy_dataframe(raw_conn, "players", players_df)
        print(f"Copied {n_p:,} rows -> players")
        n_s = _copy_dataframe(raw_conn, "player_surface_stats", surf_df)
        print(f"Copied {n_s:,} rows -> player_surface_stats")
        n_m = _copy_dataframe(raw_conn, "matches", matches_df)
        print(f"Copied {n_m:,} rows -> matches")
        n_r = _copy_dataframe(raw_conn, "rankings", rk_df)
        print(f"Copied {n_r:,} rows -> rankings")
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    print("PostgreSQL migration completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Migrate CourtIQ data to PostgreSQL.")
    parser.add_argument("--no-truncate", action="store_true", help="Do not truncate tables before COPY.")
    args = parser.parse_args()
    migrate(truncate=not args.no_truncate)
