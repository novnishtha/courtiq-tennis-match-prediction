"""Leakage-free sequential pre-match feature engineering for tennis matches."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ELO_BASE,
    ELO_K_OVERALL,
    ELO_K_SURFACE,
    ELO_LEVEL_MULTIPLIER,
    PROCESSED_DIR,
    RANDOM_SEED,
    RECENT_FORM_WINDOWS,
    ROLLING_STATS_WINDOW,
    VALID_SURFACES,
)

logger = logging.getLogger(__name__)


def _expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def _safe_mean(values: deque[float] | list[float]) -> float:
    if not values:
        return np.nan
    return float(np.mean(values))


def _extract_serve_metrics(
    ace: float,
    df: float,
    svpt: float,
    first_in: float,
    first_won: float,
    second_won: float,
    bp_saved: float,
    bp_faced: float,
    opp_svpt: float,
    opp_first_won: float,
    opp_second_won: float,
) -> dict[str, float] | None:
    """Compute per-match serve and return efficiency rates if serve stats are valid."""
    if pd.isna(svpt) or svpt <= 0:
        return None

    metrics: dict[str, float] = {
        "ace_rate": ace / svpt if pd.notna(ace) else np.nan,
        "df_rate": df / svpt if pd.notna(df) else np.nan,
        "first_in_pct": first_in / svpt if pd.notna(first_in) else np.nan,
        "first_won_pct": first_won / first_in if (pd.notna(first_in) and first_in > 0 and pd.notna(first_won)) else np.nan,
        "second_won_pct": (
            second_won / (svpt - first_in)
            if (pd.notna(first_in) and (svpt - first_in) > 0 and pd.notna(second_won))
            else np.nan
        ),
        "service_pts_won_pct": (
            (first_won + second_won) / svpt
            if (pd.notna(first_won) and pd.notna(second_won))
            else np.nan
        ),
        "bp_saved_pct": (
            bp_saved / bp_faced
            if (pd.notna(bp_faced) and bp_faced > 0 and pd.notna(bp_saved))
            else np.nan
        ),
        "return_pts_won_pct": (
            1.0 - (opp_first_won + opp_second_won) / opp_svpt
            if (pd.notna(opp_svpt) and opp_svpt > 0 and pd.notna(opp_first_won) and pd.notna(opp_second_won))
            else np.nan
        ),
    }
    return metrics


def build_prematch_features(
    matches_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sequentially compute strictly pre-match features for every match.

    Returns
    -------
    features_df : pd.DataFrame
        Balanced (50/50) Player 1 vs Player 2 pre-match feature dataset with `target`.
    latest_elo_df : pd.DataFrame
        Final overall and per-surface Elo ratings per player_id.
    """
    df = matches_df.sort_values(
        by=["tourney_date", "tourney_id", "round_order", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    swap_mask = rng.random(len(df)) < 0.5

    # State trackers (strictly updated AFTER recording pre-match features)
    elo_overall: dict[int, float] = defaultdict(lambda: ELO_BASE)
    elo_surface: dict[tuple[int, str], float] = defaultdict(lambda: ELO_BASE)

    # Recent results: deque of 1/0
    max_form_w = max(RECENT_FORM_WINDOWS)
    recent_results: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=max_form_w))
    surface_recent_results: dict[tuple[int, str], deque[int]] = defaultdict(lambda: deque(maxlen=10))

    # Career & surface counts
    career_matches: dict[int, int] = defaultdict(int)
    career_wins: dict[int, int] = defaultdict(int)
    surface_matches: dict[tuple[int, str], int] = defaultdict(int)
    surface_wins: dict[tuple[int, str], int] = defaultdict(int)

    # Match dates for rest/fatigue
    last_match_date: dict[int, pd.Timestamp] = {}
    recent_match_dates: dict[int, deque[pd.Timestamp]] = defaultdict(lambda: deque(maxlen=25))

    # Head-to-head: (p_a, p_b) -> wins of p_a over p_b
    h2h_wins: dict[tuple[int, int], int] = defaultdict(int)
    surface_h2h_wins: dict[tuple[int, int, str], int] = defaultdict(int)

    # Rolling serve/return stats per player
    stat_keys = (
        "ace_rate",
        "df_rate",
        "first_in_pct",
        "first_won_pct",
        "second_won_pct",
        "service_pts_won_pct",
        "bp_saved_pct",
        "return_pts_won_pct",
    )
    rolling_stats: dict[int, dict[str, deque[float]]] = defaultdict(
        lambda: {k: deque(maxlen=ROLLING_STATS_WINDOW) for k in stat_keys}
    )

    records: list[dict] = []

    # Iterate over rows using itertuples for speed
    for idx, row in enumerate(df.itertuples(index=False)):
        w_id = int(row.winner_id)
        l_id = int(row.loser_id)
        surface = row.surface
        t_level = row.tourney_level
        m_date = pd.Timestamp(row.match_date)

        # Determine Player 1 and Player 2
        if swap_mask[idx]:
            p1_id, p2_id = l_id, w_id
            p1_name, p2_name = row.loser_name, row.winner_name
            p1_rank, p2_rank = row.loser_rank, row.winner_rank
            p1_pts, p2_pts = row.loser_rank_points, row.winner_rank_points
            p1_age, p2_age = row.loser_age, row.winner_age
            p1_ht, p2_ht = row.loser_ht, row.winner_ht
            p1_hand, p2_hand = row.loser_hand, row.winner_hand
            p1_seed, p2_seed = row.loser_seed, row.winner_seed
            target = 0
        else:
            p1_id, p2_id = w_id, l_id
            p1_name, p2_name = row.winner_name, row.loser_name
            p1_rank, p2_rank = row.winner_rank, row.loser_rank
            p1_pts, p2_pts = row.winner_rank_points, row.loser_rank_points
            p1_age, p2_age = row.winner_age, row.loser_age
            p1_ht, p2_ht = row.winner_ht, row.loser_ht
            p1_hand, p2_hand = row.winner_hand, row.loser_hand
            p1_seed, p2_seed = row.winner_seed, row.loser_seed
            target = 1

        # 1. Pre-match Elo
        p1_elo = elo_overall[p1_id]
        p2_elo = elo_overall[p2_id]
        p1_surf_elo = elo_surface[(p1_id, surface)]
        p2_surf_elo = elo_surface[(p2_id, surface)]

        # 2. Pre-match H2H
        p1_h2h = h2h_wins[(p1_id, p2_id)]
        p2_h2h = h2h_wins[(p2_id, p1_id)]
        h2h_total = p1_h2h + p2_h2h
        p1_surf_h2h = surface_h2h_wins[(p1_id, p2_id, surface)]
        p2_surf_h2h = surface_h2h_wins[(p2_id, p1_id, surface)]

        # 3. Pre-match career & surface records
        p1_cm = career_matches[p1_id]
        p2_cm = career_matches[p2_id]
        p1_cwr = career_wins[p1_id] / p1_cm if p1_cm > 0 else 0.5
        p2_cwr = career_wins[p2_id] / p2_cm if p2_cm > 0 else 0.5

        p1_sm = surface_matches[(p1_id, surface)]
        p2_sm = surface_matches[(p2_id, surface)]
        p1_swr = surface_wins[(p1_id, surface)] / p1_sm if p1_sm > 0 else 0.5
        p2_swr = surface_wins[(p2_id, surface)] / p2_sm if p2_sm > 0 else 0.5

        # 4. Pre-match rest & recent workload
        p1_days_rest = (m_date - last_match_date[p1_id]).days if p1_id in last_match_date else np.nan
        p2_days_rest = (m_date - last_match_date[p2_id]).days if p2_id in last_match_date else np.nan
        cutoff_14d = m_date - pd.Timedelta(days=14)
        p1_m14 = sum(1 for d in recent_match_dates[p1_id] if d >= cutoff_14d)
        p2_m14 = sum(1 for d in recent_match_dates[p2_id] if d >= cutoff_14d)

        # 5. Assemble pre-match feature dict
        rec: dict = {
            "match_id": int(row.match_id),
            "tourney_id": row.tourney_id,
            "tourney_name": row.tourney_name,
            "match_date": m_date,
            "year": int(row.year),
            "surface": surface,
            "tourney_level": t_level,
            "draw_size": row.draw_size,
            "round": row.round,
            "round_order": int(row.round_order),
            "best_of": int(row.best_of),
            "p1_id": p1_id,
            "p1_name": p1_name,
            "p2_id": p2_id,
            "p2_name": p2_name,
            "target": target,
            # Rankings & profile
            "p1_rank": p1_rank,
            "p2_rank": p2_rank,
            "rank_diff": (p1_rank - p2_rank) if (pd.notna(p1_rank) and pd.notna(p2_rank)) else np.nan,
            "log_rank_diff": (
                np.log1p(p1_rank) - np.log1p(p2_rank)
                if (pd.notna(p1_rank) and pd.notna(p2_rank))
                else np.nan
            ),
            "p1_rank_points": p1_pts,
            "p2_rank_points": p2_pts,
            "rank_points_diff": (p1_pts - p2_pts) if (pd.notna(p1_pts) and pd.notna(p2_pts)) else np.nan,
            "p1_seed": p1_seed,
            "p2_seed": p2_seed,
            "p1_age": p1_age,
            "p2_age": p2_age,
            "age_diff": (p1_age - p2_age) if (pd.notna(p1_age) and pd.notna(p2_age)) else np.nan,
            "p1_ht": p1_ht,
            "p2_ht": p2_ht,
            "ht_diff": (p1_ht - p2_ht) if (pd.notna(p1_ht) and pd.notna(p2_ht)) else np.nan,
            "p1_is_lefty": 1 if p1_hand == "L" else 0,
            "p2_is_lefty": 1 if p2_hand == "L" else 0,
            # Elo
            "p1_elo": round(p1_elo, 2),
            "p2_elo": round(p2_elo, 2),
            "elo_diff": round(p1_elo - p2_elo, 2),
            "elo_win_prob": round(_expected_score(p1_elo, p2_elo), 4),
            "p1_surface_elo": round(p1_surf_elo, 2),
            "p2_surface_elo": round(p2_surf_elo, 2),
            "surface_elo_diff": round(p1_surf_elo - p2_surf_elo, 2),
            "surface_elo_win_prob": round(_expected_score(p1_surf_elo, p2_surf_elo), 4),
            # Career & surface history
            "p1_career_matches": p1_cm,
            "p2_career_matches": p2_cm,
            "p1_career_win_rate": round(p1_cwr, 4),
            "p2_career_win_rate": round(p2_cwr, 4),
            "career_win_rate_diff": round(p1_cwr - p2_cwr, 4),
            "p1_surface_matches": p1_sm,
            "p2_surface_matches": p2_sm,
            "p1_surface_win_rate": round(p1_swr, 4),
            "p2_surface_win_rate": round(p2_swr, 4),
            "surface_win_rate_diff": round(p1_swr - p2_swr, 4),
            # H2H
            "p1_h2h_wins": p1_h2h,
            "p2_h2h_wins": p2_h2h,
            "h2h_total": h2h_total,
            "h2h_diff": p1_h2h - p2_h2h,
            "h2h_win_pct": round(p1_h2h / h2h_total, 4) if h2h_total > 0 else 0.5,
            "surface_h2h_diff": p1_surf_h2h - p2_surf_h2h,
            # Fatigue / rest
            "p1_days_since_last": p1_days_rest,
            "p2_days_since_last": p2_days_rest,
            "p1_matches_last_14d": p1_m14,
            "p2_matches_last_14d": p2_m14,
            "matches_last_14d_diff": p1_m14 - p2_m14,
        }

        # Recent form windows
        p1_res = list(recent_results[p1_id])
        p2_res = list(recent_results[p2_id])
        for w in RECENT_FORM_WINDOWS:
            p1_wr_w = float(np.mean(p1_res[-w:])) if p1_res else 0.5
            p2_wr_w = float(np.mean(p2_res[-w:])) if p2_res else 0.5
            rec[f"p1_win_rate_last_{w}"] = round(p1_wr_w, 4)
            rec[f"p2_win_rate_last_{w}"] = round(p2_wr_w, 4)
            rec[f"win_rate_last_{w}_diff"] = round(p1_wr_w - p2_wr_w, 4)

        p1_sres = list(surface_recent_results[(p1_id, surface)])
        p2_sres = list(surface_recent_results[(p2_id, surface)])
        p1_swr10 = float(np.mean(p1_sres)) if p1_sres else 0.5
        p2_swr10 = float(np.mean(p2_sres)) if p2_sres else 0.5
        rec["p1_surface_form_10"] = round(p1_swr10, 4)
        rec["p2_surface_form_10"] = round(p2_swr10, 4)
        rec["surface_form_10_diff"] = round(p1_swr10 - p2_swr10, 4)

        # Rolling serve & return averages
        p1_rstats = rolling_stats[p1_id]
        p2_rstats = rolling_stats[p2_id]
        for k in stat_keys:
            v1 = _safe_mean(p1_rstats[k])
            v2 = _safe_mean(p2_rstats[k])
            rec[f"p1_roll_{k}"] = round(v1, 4) if pd.notna(v1) else np.nan
            rec[f"p2_roll_{k}"] = round(v2, 4) if pd.notna(v2) else np.nan
            rec[f"roll_{k}_diff"] = round(v1 - v2, 4) if (pd.notna(v1) and pd.notna(v2)) else np.nan

        records.append(rec)

        # =====================================================================
        # POST-MATCH STATE UPDATES (strictly after recording pre-match values)
        # =====================================================================
        mult = ELO_LEVEL_MULTIPLIER.get(t_level, 1.0)
        k_ov = ELO_K_OVERALL * mult
        k_sf = ELO_K_SURFACE * mult

        w_elo = elo_overall[w_id]
        l_elo = elo_overall[l_id]
        exp_w = _expected_score(w_elo, l_elo)
        elo_overall[w_id] = w_elo + k_ov * (1.0 - exp_w)
        elo_overall[l_id] = l_elo + k_ov * (0.0 - (1.0 - exp_w))

        w_selo = elo_surface[(w_id, surface)]
        l_selo = elo_surface[(l_id, surface)]
        exp_ws = _expected_score(w_selo, l_selo)
        elo_surface[(w_id, surface)] = w_selo + k_sf * (1.0 - exp_ws)
        elo_surface[(l_id, surface)] = l_selo + k_sf * (0.0 - (1.0 - exp_ws))

        # Recent results & career counts
        recent_results[w_id].append(1)
        recent_results[l_id].append(0)
        surface_recent_results[(w_id, surface)].append(1)
        surface_recent_results[(l_id, surface)].append(0)

        career_matches[w_id] += 1
        career_matches[l_id] += 1
        career_wins[w_id] += 1
        surface_matches[(w_id, surface)] += 1
        surface_matches[(l_id, surface)] += 1
        surface_wins[(w_id, surface)] += 1

        # Match dates
        last_match_date[w_id] = m_date
        last_match_date[l_id] = m_date
        recent_match_dates[w_id].append(m_date)
        recent_match_dates[l_id].append(m_date)

        # H2H
        h2h_wins[(w_id, l_id)] += 1
        surface_h2h_wins[(w_id, l_id, surface)] += 1

        # Rolling serve/return stats
        w_metrics = _extract_serve_metrics(
            row.w_ace, row.w_df, row.w_svpt, row.w_1stIn, row.w_1stWon, row.w_2ndWon,
            row.w_bpSaved, row.w_bpFaced, row.l_svpt, row.l_1stWon, row.l_2ndWon,
        )
        if w_metrics is not None:
            for k, val in w_metrics.items():
                if pd.notna(val):
                    rolling_stats[w_id][k].append(val)

        l_metrics = _extract_serve_metrics(
            row.l_ace, row.l_df, row.l_svpt, row.l_1stIn, row.l_1stWon, row.l_2ndWon,
            row.l_bpSaved, row.l_bpFaced, row.w_svpt, row.w_1stWon, row.w_2ndWon,
        )
        if l_metrics is not None:
            for k, val in l_metrics.items():
                if pd.notna(val):
                    rolling_stats[l_id][k].append(val)

    features_df = pd.DataFrame.from_records(records)

    # Latest Elo table for player profiles / inference
    all_pids = sorted(elo_overall.keys())
    elo_rows = []
    for pid in all_pids:
        row_dict = {
            "player_id": pid,
            "elo_overall": round(elo_overall[pid], 2),
        }
        for surf in VALID_SURFACES:
            row_dict[f"elo_{surf.lower()}"] = round(elo_surface[(pid, surf)], 2)
        elo_rows.append(row_dict)
    latest_elo_df = pd.DataFrame(elo_rows)

    logger.info(
        "Built %d pre-match feature rows with %d columns (target mean=%.4f).",
        len(features_df),
        features_df.shape[1],
        features_df["target"].mean(),
    )
    return features_df, latest_elo_df


def run_feature_pipeline(
    matches_df: pd.DataFrame,
    player_profiles_df: pd.DataFrame | None = None,
    output_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run feature engineering, enrich player_profiles with latest Elo, and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features_df, latest_elo_df = build_prematch_features(matches_df)
    features_df.to_csv(output_dir / "match_features.csv", index=False)

    if player_profiles_df is not None:
        enriched = player_profiles_df.drop(
            columns=[c for c in ("elo_overall", "elo_hard", "elo_clay", "elo_grass") if c in player_profiles_df.columns]
        ).merge(latest_elo_df, on="player_id", how="left")
        enriched.to_csv(output_dir / "player_profiles.csv", index=False)
        return features_df, enriched

    latest_elo_df.to_csv(output_dir / "player_elo_latest.csv", index=False)
    return features_df, latest_elo_df
