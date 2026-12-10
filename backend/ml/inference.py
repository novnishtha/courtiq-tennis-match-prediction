"""Pre-match inference engine with multi-model consensus and TreeSHAP attributions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import MODELS_DIR, PROCESSED_DIR, ROLLING_STATS_WINDOW, ROUND_ORDER
from database.db import get_engine as get_pg_engine, is_postgres_configured
from .live_tennis_api import fetch_recent_matches_live

V3_MODELS_DIR = MODELS_DIR / "v3"

# Human-readable labels for SHAP explanations
FEATURE_LABELS = {
    "dyn_elo_diff": "Dynamic Overall Elo Difference",
    "dyn_surface_elo_diff": "Dynamic Surface Elo Difference",
    "log_rank_diff": "Log ATP Ranking Difference",
    "rank_points_diff": "ATP Ranking Points Difference",
    "career_win_rate_diff": "Career Win Rate Difference",
    "surface_win_rate_diff": "Surface Win Rate Difference",
    "win_rate_last_20_diff": "Last 20 Matches Form Difference",
    "win_rate_last_10_diff": "Last 10 Matches Form Difference",
    "win_rate_last_5_diff": "Last 5 Matches Form Difference",
    "surface_form_10_diff": "Last 10 Surface Matches Form Difference",
    "h2h_diff": "Overall Head-to-Head Differential",
    "surface_h2h_diff": "Surface Head-to-Head Differential",
    "roll_service_pts_won_pct_diff": "Rolling Service Points Won % Diff",
    "roll_return_pts_won_pct_diff": "Rolling Return Points Won % Diff",
    "roll_first_won_pct_diff": "Rolling 1st-Serve Points Won % Diff",
    "roll_second_won_pct_diff": "Rolling 2nd-Serve Points Won % Diff",
    "roll_ace_rate_diff": "Rolling Ace Rate Diff",
    "roll_bp_saved_pct_diff": "Rolling Break Points Saved % Diff",
    "age_diff": "Age Difference (Years)",
    "ht_diff": "Height Difference (cm)",
    "matches_last_14d_diff": "Recent 14-Day Match Workload Diff",
    "best_of": "Match Format (Best-of-Sets)",
    "round_order": "Tournament Round Stage",
    "surface_Hard": "Hard Court Indicator",
    "surface_Clay": "Clay Court Indicator",
    "surface_Grass": "Grass Court Indicator",
}


@dataclass
class MatchPredictionResult:
    p1_name: str
    p2_name: str
    surface: str
    tourney_level: str
    best_of: int
    round_name: str
    xgb_p1_prob: float
    lr_p1_prob: float
    rf_p1_prob: float
    predicted_winner: str
    confidence_pct: float
    consensus_label: str
    shap_drivers: list[dict]
    match_brief: dict


class TennisInferenceEngine:
    """Loads v3 models and processed player/match data for live pre-match prediction."""

    def __init__(
        self,
        processed_dir: Path = PROCESSED_DIR,
        models_dir: Path = V3_MODELS_DIR,
    ) -> None:
        match_cols = [
            "match_date", "tourney_name", "surface", "tourney_level", "round", "best_of", "score",
            "winner_id", "winner_name", "loser_id", "loser_name", "winner_age", "loser_age",
            "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_bpSaved", "w_bpFaced",
            "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon", "l_bpSaved", "l_bpFaced",
        ]
        if is_postgres_configured():
            pg_eng = get_pg_engine()
            all_players = pd.read_sql("SELECT * FROM players", pg_eng)
            self.profiles = all_players.drop(
                columns=["dyn_elo_overall", "dyn_elo_hard", "dyn_elo_clay", "dyn_elo_grass"],
                errors="ignore",
            )
            self.dyn_elo = all_players[
                ["player_id", "dyn_elo_overall", "dyn_elo_hard", "dyn_elo_clay", "dyn_elo_grass"]
            ].dropna(subset=["dyn_elo_overall"])
            self.surface_stats = pd.read_sql("SELECT * FROM player_surface_stats", pg_eng)
            quoted_cols = ", ".join(f'"{c}"' for c in match_cols)
            self.matches = pd.read_sql(f"SELECT {quoted_cols} FROM matches", pg_eng)
        else:
            profiles_path = processed_dir / "player_profiles.csv"
            if not profiles_path.exists():
                raise FileNotFoundError(
                    f"'{profiles_path}' not found and DATABASE_URL is not set. "
                    "Set DATABASE_URL to your PostgreSQL connection string in your environment variables."
                )
            self.profiles = pd.read_csv(profiles_path)
            self.surface_stats = pd.read_csv(processed_dir / "player_surface_stats.csv")
            self.dyn_elo = pd.read_csv(models_dir / "player_dyn_elo.csv")
            self.matches = pd.read_csv(
                processed_dir / "matches_clean.csv",
                usecols=match_cols,
                low_memory=False,
            )
        self.matches["match_date"] = pd.to_datetime(self.matches["match_date"])
        self.local_max_date = self.matches["match_date"].max().strftime("%Y-%m-%d")

        self.feature_names: list[str] = json.loads(
            (models_dir / "xgboost" / "feature_names.json").read_text(encoding="utf-8")
        )
        self.xgb_model = joblib.load(models_dir / "xgboost" / "model.joblib")
        self.lr_model = joblib.load(models_dir / "logistic_regression" / "model.joblib")
        self.rf_model = joblib.load(models_dir / "random_forest" / "model.joblib")

    def find_player(self, name_query: str) -> pd.Series:
        exact = self.profiles[self.profiles["player_name"].str.lower() == name_query.strip().lower()]
        if len(exact) == 1:
            return exact.iloc[0]
        partial = self.profiles[self.profiles["player_name"].str.contains(name_query.strip(), case=False, na=False)]
        if len(partial) == 0:
            raise ValueError(f"No player found matching '{name_query}'.")
        return partial.sort_values("matches_played", ascending=False).iloc[0]

    def _get_player_dyn_elo(self, player_id: int, surface: str) -> tuple[float, float]:
        row = self.dyn_elo[self.dyn_elo["player_id"] == player_id]
        if len(row) == 0:
            return 1500.0, 1500.0
        r = row.iloc[0]
        return float(r["dyn_elo_overall"]), float(r[f"dyn_elo_{surface.lower()}"])

    def _get_player_surface_row(self, player_id: int, surface: str) -> tuple[int, float]:
        sub = self.surface_stats[
            (self.surface_stats["player_id"] == player_id) & (self.surface_stats["surface"] == surface)
        ]
        if len(sub) == 0:
            return 0, 0.5
        return int(sub.iloc[0]["matches_played"]), float(sub.iloc[0]["win_rate"])

    def _get_player_recent_stats(
        self,
        player_id: int,
        surface: str,
        live_matches: list[dict] | None = None,
    ) -> dict:
        m = self.matches[(self.matches["winner_id"] == player_id) | (self.matches["loser_id"] == player_id)].copy()
        live_matches = live_matches or []
        if len(m) == 0 and not live_matches:
            return {
                "win_rate_5": 0.5, "win_rate_10": 0.5, "win_rate_20": 0.5,
                "surface_form_10": 0.5, "matches_14d": 0, "latest_age": np.nan,
                "roll_service_pts_won_pct": np.nan, "roll_return_pts_won_pct": np.nan,
                "roll_first_won_pct": np.nan, "roll_second_won_pct": np.nan,
                "roll_ace_rate": np.nan, "roll_bp_saved_pct": np.nan,
                "recent_matches": [],
            }

        m = m.sort_values("match_date", kind="mergesort")
        local_outcomes = [
            {
                "date": r.match_date.strftime("%Y-%m-%d"),
                "tournament": str(r.tourney_name),
                "surface": str(r.surface),
                "round": str(r.round),
                "opponent": str(r.loser_name if r.winner_id == player_id else r.winner_name),
                "won": bool(r.winner_id == player_id),
                "score": str(r.score) if pd.notna(r.score) else "",
                "source": "Local",
            }
            for r in m.tail(20).itertuples(index=False)
        ]
        combined_recent = (local_outcomes + live_matches)[-20:]
        all_wins = [1 if x["won"] else 0 for x in combined_recent]
        wr5 = float(np.mean(all_wins[-5:])) if all_wins else 0.5
        wr10 = float(np.mean(all_wins[-10:])) if all_wins else 0.5
        wr20 = float(np.mean(all_wins[-20:])) if all_wins else 0.5

        surf_wins = [1 if x["won"] else 0 for x in combined_recent if x["surface"] == surface]
        if not surf_wins and len(m) > 0:
            m_surf = m[m["surface"] == surface]
            if len(m_surf) > 0:
                surf_wins = (m_surf["winner_id"] == player_id).astype(int).tolist()
        s_form_10 = float(np.mean(surf_wins[-10:])) if surf_wins else 0.5

        all_dates = [pd.Timestamp(x["date"]) for x in combined_recent]
        latest_date = max(all_dates) if all_dates else pd.Timestamp.today()
        matches_14d = int(sum(1 for d in all_dates if d >= (latest_date - pd.Timedelta(days=14))))

        if len(m) > 0:
            last_row = m.iloc[-1]
            latest_age = float(last_row["winner_age"]) if last_row["winner_id"] == player_id else float(last_row["loser_age"])
        else:
            latest_age = np.nan

        # Rolling serve/return stats over last ROLLING_STATS_WINDOW matches with valid svpt
        tail = m.tail(ROLLING_STATS_WINDOW + 10)
        srv_pts, ret_pts, first_won, second_won, ace_rate, bp_saved = [], [], [], [], [], []
        for r in tail.itertuples(index=False):
            if r.winner_id == player_id:
                svpt, ace, fin, fwon, swon, bps, bpf = (
                    r.w_svpt, r.w_ace, r.w_1stIn, r.w_1stWon, r.w_2ndWon, r.w_bpSaved, r.w_bpFaced
                )
                osvpt, ofwon, oswon = r.l_svpt, r.l_1stWon, r.l_2ndWon
            else:
                svpt, ace, fin, fwon, swon, bps, bpf = (
                    r.l_svpt, r.l_ace, r.l_1stIn, r.l_1stWon, r.l_2ndWon, r.l_bpSaved, r.l_bpFaced
                )
                osvpt, ofwon, oswon = r.w_svpt, r.w_1stWon, r.w_2ndWon

            if pd.notna(svpt) and svpt > 0:
                if pd.notna(fwon) and pd.notna(swon):
                    srv_pts.append((fwon + swon) / svpt)
                if pd.notna(ace):
                    ace_rate.append(ace / svpt)
                if pd.notna(fin) and fin > 0 and pd.notna(fwon):
                    first_won.append(fwon / fin)
                if pd.notna(fin) and (svpt - fin) > 0 and pd.notna(swon):
                    second_won.append(swon / (svpt - fin))
                if pd.notna(bpf) and bpf > 0 and pd.notna(bps):
                    bp_saved.append(bps / bpf)
            if pd.notna(osvpt) and osvpt > 0 and pd.notna(ofwon) and pd.notna(oswon):
                ret_pts.append(1.0 - (ofwon + oswon) / osvpt)

        def _m(arr: list[float]) -> float:
            vals = arr[-ROLLING_STATS_WINDOW:]
            return float(np.mean(vals)) if vals else np.nan

        return {
            "win_rate_5": wr5, "win_rate_10": wr10, "win_rate_20": wr20,
            "surface_form_10": s_form_10, "matches_14d": matches_14d, "latest_age": latest_age,
            "roll_service_pts_won_pct": _m(srv_pts),
            "roll_return_pts_won_pct": _m(ret_pts),
            "roll_first_won_pct": _m(first_won),
            "roll_second_won_pct": _m(second_won),
            "roll_ace_rate": _m(ace_rate),
            "roll_bp_saved_pct": _m(bp_saved),
            "recent_matches": list(reversed(combined_recent[-5:])),
            "last_match_date": combined_recent[-1]["date"] if combined_recent else None,
            "last_5_record": (
                f"{sum(all_wins[-5:])}-{len(all_wins[-5:]) - sum(all_wins[-5:])} "
                f"({' '.join('W' if w else 'L' for w in all_wins[-5:])})"
                if all_wins
                else "0-0"
            ),
        }

    @staticmethod
    def _decay_elo_for_inactivity(elo: float, last_match_date: str | None, ref_date: str) -> tuple[float, int]:
        """Decay Elo toward 1500 if player has been inactive > 60 days."""
        if not last_match_date:
            return elo, 9999
        days = max(0, (pd.Timestamp(ref_date) - pd.Timestamp(last_match_date)).days)
        if days <= 60:
            return elo, days
        excess_years = (days - 60) / 365.0
        retention = float(np.exp(-0.25 * excess_years))
        return 1500.0 + (elo - 1500.0) * retention, days

    @staticmethod
    def _apply_live_elo(
        base_elo: float,
        base_surf_elo: float,
        target_surface: str,
        live_matches: list[dict],
    ) -> tuple[float, float]:
        """Update Dynamic Elo on the fly using post-snapshot live match results."""
        elo, selo = base_elo, base_surf_elo
        k_val = 28.0
        for lm in live_matches:
            # Approximate opponent baseline at 1650 tour average when unknown
            exp = 1.0 / (1.0 + 10.0 ** ((1650.0 - elo) / 400.0))
            actual = 1.0 if lm["won"] else 0.0
            elo += k_val * (actual - exp)
            if lm.get("surface") == target_surface:
                exp_s = 1.0 / (1.0 + 10.0 ** ((1650.0 - selo) / 400.0))
                selo += (k_val * 0.9) * (actual - exp_s)
        return elo, selo

    def predict(
        self,
        player_1: str,
        player_2: str,
        surface: str = "Hard",
        tourney_level: str = "G",
        best_of: int = 5,
        round_name: str = "F",
        use_live_api: bool = False,
        tennis_api_key: str | None = None,
        tennis_api_provider: str = "api_tennis",
        rapidapi_host: str | None = None,
    ) -> MatchPredictionResult:
        surface = surface.capitalize()
        if surface not in ("Hard", "Clay", "Grass"):
            raise ValueError(f"Unsupported surface '{surface}'. Choose Hard, Clay, or Grass.")

        p1 = self.find_player(player_1)
        p2 = self.find_player(player_2)
        p1_id, p2_id = int(p1["player_id"]), int(p2["player_id"])
        p1_name, p2_name = str(p1["player_name"]), str(p2["player_name"])

        p1_live: list[dict] = []
        p2_live: list[dict] = []
        if use_live_api:
            p1_live = fetch_recent_matches_live(
                p1_name,
                after_date=self.local_max_date,
                api_key=tennis_api_key,
                provider=tennis_api_provider,
                rapidapi_host=rapidapi_host,
            )
            p2_live = fetch_recent_matches_live(
                p2_name,
                after_date=self.local_max_date,
                api_key=tennis_api_key,
                provider=tennis_api_provider,
                rapidapi_host=rapidapi_host,
            )

        p1_rec = self._get_player_recent_stats(p1_id, surface, live_matches=p1_live)
        p2_rec = self._get_player_recent_stats(p2_id, surface, live_matches=p2_live)

        p1_elo, p1_selo = self._get_player_dyn_elo(p1_id, surface)
        p2_elo, p2_selo = self._get_player_dyn_elo(p2_id, surface)
        if p1_live:
            p1_elo, p1_selo = self._apply_live_elo(p1_elo, p1_selo, surface, p1_live)
        if p2_live:
            p2_elo, p2_selo = self._apply_live_elo(p2_elo, p2_selo, surface, p2_live)

        ref_date = pd.Timestamp.today().strftime("%Y-%m-%d") if use_live_api else self.local_max_date
        p1_elo, p1_days_idle = self._decay_elo_for_inactivity(p1_elo, p1_rec["last_match_date"], ref_date)
        p1_selo, _ = self._decay_elo_for_inactivity(p1_selo, p1_rec["last_match_date"], ref_date)
        p2_elo, p2_days_idle = self._decay_elo_for_inactivity(p2_elo, p2_rec["last_match_date"], ref_date)
        p2_selo, _ = self._decay_elo_for_inactivity(p2_selo, p2_rec["last_match_date"], ref_date)

        _, p1_swr = self._get_player_surface_row(p1_id, surface)
        _, p2_swr = self._get_player_surface_row(p2_id, surface)

        # H2H (local + any live meetings between p1 and p2)
        p1_h2h = int(((self.matches["winner_id"] == p1_id) & (self.matches["loser_id"] == p2_id)).sum())
        p2_h2h = int(((self.matches["winner_id"] == p2_id) & (self.matches["loser_id"] == p1_id)).sum())
        p1_sh2h = int(
            ((self.matches["winner_id"] == p1_id) & (self.matches["loser_id"] == p2_id) & (self.matches["surface"] == surface)).sum()
        )
        p2_sh2h = int(
            ((self.matches["winner_id"] == p2_id) & (self.matches["loser_id"] == p1_id) & (self.matches["surface"] == surface)).sum()
        )
        for lm in p1_live:
            if p2_name.lower() in lm.get("opponent", "").lower():
                if lm["won"]:
                    p1_h2h += 1
                    if lm.get("surface") == surface:
                        p1_sh2h += 1
                else:
                    p2_h2h += 1
                    if lm.get("surface") == surface:
                        p2_sh2h += 1

        p1_rank = float(p1["latest_rank"]) if pd.notna(p1["latest_rank"]) else 100.0
        p2_rank = float(p2["latest_rank"]) if pd.notna(p2["latest_rank"]) else 100.0
        p1_pts = float(p1["latest_rank_points"]) if pd.notna(p1["latest_rank_points"]) else 500.0
        p2_pts = float(p2["latest_rank_points"]) if pd.notna(p2["latest_rank_points"]) else 500.0

        def _diff(a: float, b: float) -> float:
            return float(a - b) if (pd.notna(a) and pd.notna(b)) else np.nan

        feat_dict = {
            "dyn_elo_diff": round(p1_elo - p2_elo, 2),
            "dyn_surface_elo_diff": round(p1_selo - p2_selo, 2),
            "log_rank_diff": round(float(np.log1p(p1_rank) - np.log1p(p2_rank)), 4),
            "rank_points_diff": round(p1_pts - p2_pts, 1),
            "career_win_rate_diff": round(float(p1["win_rate"]) - float(p2["win_rate"]), 4),
            "surface_win_rate_diff": round(p1_swr - p2_swr, 4),
            "win_rate_last_20_diff": round(p1_rec["win_rate_20"] - p2_rec["win_rate_20"], 4),
            "win_rate_last_10_diff": round(p1_rec["win_rate_10"] - p2_rec["win_rate_10"], 4),
            "win_rate_last_5_diff": round(p1_rec["win_rate_5"] - p2_rec["win_rate_5"], 4),
            "surface_form_10_diff": round(p1_rec["surface_form_10"] - p2_rec["surface_form_10"], 4),
            "h2h_diff": p1_h2h - p2_h2h,
            "surface_h2h_diff": p1_sh2h - p2_sh2h,
            "roll_service_pts_won_pct_diff": _diff(p1_rec["roll_service_pts_won_pct"], p2_rec["roll_service_pts_won_pct"]),
            "roll_return_pts_won_pct_diff": _diff(p1_rec["roll_return_pts_won_pct"], p2_rec["roll_return_pts_won_pct"]),
            "roll_first_won_pct_diff": _diff(p1_rec["roll_first_won_pct"], p2_rec["roll_first_won_pct"]),
            "roll_second_won_pct_diff": _diff(p1_rec["roll_second_won_pct"], p2_rec["roll_second_won_pct"]),
            "roll_ace_rate_diff": _diff(p1_rec["roll_ace_rate"], p2_rec["roll_ace_rate"]),
            "roll_bp_saved_pct_diff": _diff(p1_rec["roll_bp_saved_pct"], p2_rec["roll_bp_saved_pct"]),
            "age_diff": _diff(p1_rec["latest_age"], p2_rec["latest_age"]),
            "ht_diff": _diff(p1["height_cm"], p2["height_cm"]),
            "matches_last_14d_diff": p1_rec["matches_14d"] - p2_rec["matches_14d"],
            "best_of": int(best_of),
            "round_order": ROUND_ORDER.get(round_name, 6),
            "surface_Hard": 1 if surface == "Hard" else 0,
            "surface_Clay": 1 if surface == "Clay" else 0,
            "surface_Grass": 1 if surface == "Grass" else 0,
        }

        X_row = pd.DataFrame([feat_dict])[self.feature_names]

        xgb_prob = float(self.xgb_model.predict_proba(X_row)[:, 1][0])
        lr_prob = float(self.lr_model.predict_proba(X_row)[:, 1][0])
        rf_prob = float(self.rf_model.predict_proba(X_row)[:, 1][0])

        pred_winner = p1_name if xgb_prob >= 0.5 else p2_name
        conf = max(xgb_prob, 1.0 - xgb_prob) * 100.0
        votes_p1 = sum(1 for pr in (xgb_prob, lr_prob, rf_prob) if pr >= 0.5)
        consensus_count = votes_p1 if xgb_prob >= 0.5 else (3 - votes_p1)
        consensus_label = f"{consensus_count}/3 models agree on {pred_winner}"

        # TreeSHAP attributions from XGBoost
        dmat = xgb.DMatrix(X_row, feature_names=self.feature_names)
        contribs = self.xgb_model.get_booster().predict(dmat, pred_contribs=True)[0, :-1]

        shap_drivers = []
        for fname, val, shap_val in zip(self.feature_names, X_row.iloc[0].to_numpy(), contribs):
            if abs(float(shap_val)) < 1e-4:
                continue
            favors = p1_name if shap_val > 0 else p2_name
            shap_drivers.append({
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "value": None if pd.isna(val) else round(float(val), 4),
                "shap_log_odds": round(float(shap_val), 4),
                "abs_shap": round(abs(float(shap_val)), 4),
                "favors": favors,
            })
        shap_drivers.sort(key=lambda d: d["abs_shap"], reverse=True)

        match_brief = {
            "match_context": {
                "player_1": p1_name,
                "player_2": p2_name,
                "surface": surface,
                "tourney_level": tourney_level,
                "best_of": int(best_of),
                "round": round_name,
            },
            "prediction": {
                "predicted_winner": pred_winner,
                "confidence_pct": round(conf, 2),
                "model_probabilities_p1": {
                    "xgboost": round(xgb_prob * 100, 2),
                    "logistic_regression": round(lr_prob * 100, 2),
                    "random_forest": round(rf_prob * 100, 2),
                },
                "consensus": consensus_label,
            },
            "player_comparison": {
                p1_name: {
                    "atp_rank": int(p1_rank),
                    "dyn_elo_overall": round(p1_elo, 1),
                    f"dyn_elo_{surface.lower()}": round(p1_selo, 1),
                    "career_win_pct": round(float(p1["win_rate"]) * 100, 1),
                    f"{surface.lower()}_win_pct": round(p1_swr * 100, 1),
                    "last_5_win_pct": round(p1_rec["win_rate_5"] * 100, 1),
                    "last_5_record": p1_rec["last_5_record"],
                    "last_10_win_pct": round(p1_rec["win_rate_10"] * 100, 1),
                    "matches_14d": p1_rec["matches_14d"],
                    "last_match_date": p1_rec["last_match_date"],
                    "days_inactive": p1_days_idle,
                    "h2h_wins": p1_h2h,
                    f"{surface.lower()}_h2h_wins": p1_sh2h,
                    "hand": str(p1["hand"]),
                    "height_cm": None if pd.isna(p1["height_cm"]) else float(p1["height_cm"]),
                },
                p2_name: {
                    "atp_rank": int(p2_rank),
                    "dyn_elo_overall": round(p2_elo, 1),
                    f"dyn_elo_{surface.lower()}": round(p2_selo, 1),
                    "career_win_pct": round(float(p2["win_rate"]) * 100, 1),
                    f"{surface.lower()}_win_pct": round(p2_swr * 100, 1),
                    "last_5_win_pct": round(p2_rec["win_rate_5"] * 100, 1),
                    "last_5_record": p2_rec["last_5_record"],
                    "last_10_win_pct": round(p2_rec["win_rate_10"] * 100, 1),
                    "matches_14d": p2_rec["matches_14d"],
                    "last_match_date": p2_rec["last_match_date"],
                    "days_inactive": p2_days_idle,
                    "h2h_wins": p2_h2h,
                    f"{surface.lower()}_h2h_wins": p2_sh2h,
                    "hand": str(p2["hand"]),
                    "height_cm": None if pd.isna(p2["height_cm"]) else float(p2["height_cm"]),
                },
            },
            "recent_matches": {
                p1_name: p1_rec["recent_matches"],
                p2_name: p2_rec["recent_matches"],
            },
            "live_matches_added": {
                p1_name: len(p1_live),
                p2_name: len(p2_live),
            },
            "top_shap_drivers": shap_drivers[:8],
        }

        return MatchPredictionResult(
            p1_name=p1_name,
            p2_name=p2_name,
            surface=surface,
            tourney_level=tourney_level,
            best_of=int(best_of),
            round_name=round_name,
            xgb_p1_prob=xgb_prob,
            lr_p1_prob=lr_prob,
            rf_p1_prob=rf_prob,
            predicted_winner=pred_winner,
            confidence_pct=round(conf, 2),
            consensus_label=consensus_label,
            shap_drivers=shap_drivers,
            match_brief=match_brief,
        )
