"""Correlation, mutual information feature analysis, and visualizations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from .config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR

logger = logging.getLogger(__name__)

# Exclude identifiers and raw post-match/leaky metadata from feature analysis
NON_FEATURE_COLS = {
    "match_id",
    "tourney_id",
    "tourney_name",
    "match_date",
    "year",
    "surface",
    "tourney_level",
    "round",
    "p1_id",
    "p1_name",
    "p2_id",
    "p2_name",
    "target",
}

HEATMAP_CORE_FEATURES = [
    "elo_diff",
    "surface_elo_diff",
    "elo_win_prob",
    "log_rank_diff",
    "rank_points_diff",
    "career_win_rate_diff",
    "surface_win_rate_diff",
    "win_rate_last_10_diff",
    "surface_form_10_diff",
    "h2h_diff",
    "roll_service_pts_won_pct_diff",
    "roll_return_pts_won_pct_diff",
    "age_diff",
    "ht_diff",
    "target",
]


def compute_feature_analysis(
    features_df: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Compute Pearson r, Spearman rho, Mutual Information, and missingness for numeric features."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    candidate_cols = [
        c
        for c in features_df.columns
        if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(features_df[c])
    ]

    y = features_df["target"].to_numpy()
    rows = []
    for col in candidate_cols:
        series = features_df[col]
        missing_pct = float(series.isna().mean() * 100.0)
        valid_mask = series.notna().to_numpy()
        if valid_mask.sum() < 100 or series[valid_mask].nunique() < 2:
            continue

        x_valid = series.to_numpy()[valid_mask]
        y_valid = y[valid_mask]

        pearson_r, pearson_p = stats.pearsonr(x_valid, y_valid)
        spearman_r, _ = stats.spearmanr(x_valid, y_valid)

        rows.append({
            "feature": col,
            "missing_pct": round(missing_pct, 2),
            "pearson_r": round(float(pearson_r), 4),
            "abs_pearson_r": round(abs(float(pearson_r)), 4),
            "pearson_p": float(pearson_p),
            "spearman_r": round(float(spearman_r), 4),
        })

    analysis_df = pd.DataFrame(rows)

    # Mutual Information on median-imputed sample (up to 40,000 rows for speed)
    sample_df = features_df.sample(n=min(40000, len(features_df)), random_state=RANDOM_SEED)
    valid_features = analysis_df["feature"].tolist()
    X_mi = sample_df[valid_features].copy()
    X_mi = X_mi.fillna(X_mi.median(numeric_only=True))
    mi_scores = mutual_info_classif(X_mi, sample_df["target"], random_state=RANDOM_SEED)

    mi_map = dict(zip(valid_features, mi_scores))
    analysis_df["mutual_info"] = analysis_df["feature"].map(lambda f: round(float(mi_map.get(f, 0.0)), 4))

    analysis_df = analysis_df.sort_values(
        by=["abs_pearson_r", "mutual_info"], ascending=[False, False]
    ).reset_index(drop=True)

    out_path = reports_dir / "feature_analysis.csv"
    analysis_df.to_csv(out_path, index=False)
    logger.info("Saved feature analysis (%d features) to %s", len(analysis_df), out_path)
    return analysis_df


def generate_visualizations(
    matches_df: pd.DataFrame,
    player_profiles_df: pd.DataFrame,
    features_df: pd.DataFrame,
    analysis_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save exploratory and feature-analysis plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Matches by year & surface + tourney level
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    yr_surf = matches_df.groupby(["year", "surface"]).size().unstack(fill_value=0)
    surface_colors = {"Hard": "#2b6cb0", "Clay": "#dd6b20", "Grass": "#38a169"}
    cols_ordered = [c for c in ("Hard", "Clay", "Grass") if c in yr_surf.columns]
    yr_surf[cols_ordered].plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color=[surface_colors[c] for c in cols_ordered],
        width=0.82,
    )
    axes[0].set_title("Cleaned ATP Matches by Year and Surface (2000–2026)", fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Number of Matches")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(title="Surface")

    level_labels = {"A": "ATP 250/500 (A)", "M": "Masters 1000 (M)", "G": "Grand Slam (G)", "F": "Tour Finals (F)"}
    lvl_counts = matches_df["tourney_level"].value_counts()
    axes[1].barh(
        [level_labels.get(k, k) for k in lvl_counts.index],
        lvl_counts.values,
        color="#4a5568",
    )
    axes[1].invert_yaxis()
    axes[1].set_title("Match Distribution by Tournament Level", fontweight="bold")
    axes[1].set_xlabel("Number of Matches")
    plt.tight_layout()
    p1 = figures_dir / "01_matches_by_year_surface.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Top 15 Players by Overall Elo (min 100 matches)
    if "elo_overall" in player_profiles_df.columns:
        top_elo = (
            player_profiles_df[player_profiles_df["matches_played"] >= 100]
            .sort_values("elo_overall", ascending=False)
            .head(15)
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=top_elo, x="elo_overall", y="player_name", hue="player_name", legend=False, palette="viridis", ax=ax)
        ax.set_xlim(left=max(1400, top_elo["elo_overall"].min() - 60))
        ax.set_title("Top 15 Players by Latest Elo Rating (Min. 100 Matches)", fontweight="bold")
        ax.set_xlabel("Latest Overall Elo Rating")
        ax.set_ylabel("")
        for bar, (_, r) in zip(ax.patches, top_elo.iterrows()):
            ax.text(
                bar.get_width() + 5,
                bar.get_y() + bar.get_height() / 2,
                f"{r['elo_overall']:.0f} ({r['win_rate']*100:.1f}% WR)",
                va="center",
                fontsize=9,
            )
        plt.tight_layout()
        p2 = figures_dir / "02_top_players_elo.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_paths.append(p2)

    # 3. Correlation Heatmap of Core Differential Features
    heatmap_cols = [c for c in HEATMAP_CORE_FEATURES if c in features_df.columns]
    corr_mat = features_df[heatmap_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Core Pre-Match Differential Features & Target", fontweight="bold")
    plt.tight_layout()
    p3 = figures_dir / "03_feature_correlation_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Top 20 Features by |Pearson r| and Mutual Information
    top20 = analysis_df.head(20).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    axes[0].barh(top20["feature"], top20["abs_pearson_r"], color="#2b6cb0")
    axes[0].set_title("Top 20 Features by |Pearson r| with Target", fontweight="bold")
    axes[0].set_xlabel("|Pearson Correlation|")

    axes[1].barh(top20["feature"], top20["mutual_info"], color="#38a169")
    axes[1].set_title("Mutual Information with Target", fontweight="bold")
    axes[1].set_xlabel("Mutual Information Score")
    plt.tight_layout()
    p4 = figures_dir / "04_top_features_importance.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Elo Win Probability Calibration & Recent Form Impact
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    cal_df = features_df[["elo_win_prob", "target"]].dropna().copy()
    cal_df["prob_bin"] = pd.cut(cal_df["elo_win_prob"], bins=np.linspace(0, 1, 11))
    cal_agg = cal_df.groupby("prob_bin", observed=True).agg(
        mean_pred=("elo_win_prob", "mean"),
        emp_win_rate=("target", "mean"),
        count=("target", "count"),
    )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    axes[0].plot(cal_agg["mean_pred"], cal_agg["emp_win_rate"], "o-", color="#2b6cb0", linewidth=2, label="Observed Elo")
    axes[0].set_title("Pre-Match Elo Win Probability Calibration", fontweight="bold")
    axes[0].set_xlabel("Predicted Elo Win Probability (Player 1)")
    axes[0].set_ylabel("Actual Win Rate (Player 1)")
    axes[0].legend()

    form_df = features_df[["win_rate_last_10_diff", "target"]].dropna().copy()
    form_df["form_bin"] = pd.qcut(form_df["win_rate_last_10_diff"], q=8, duplicates="drop")
    form_agg = form_df.groupby("form_bin", observed=True).agg(
        mean_diff=("win_rate_last_10_diff", "mean"),
        win_rate=("target", "mean"),
    )
    axes[1].plot(form_agg["mean_diff"], form_agg["win_rate"], "s-", color="#dd6b20", linewidth=2)
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.6)
    axes[1].axvline(0.0, color="gray", linestyle="--", alpha=0.6)
    axes[1].set_title("Empirical Win Rate vs. Recent 10-Match Form Diff", fontweight="bold")
    axes[1].set_xlabel("Recent 10-Match Win Rate Diff (P1 - P2)")
    axes[1].set_ylabel("Actual Win Rate (Player 1)")

    plt.tight_layout()
    p5 = figures_dir / "05_elo_calibration_and_form.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    logger.info("Generated %d visualizations in %s", len(saved_paths), figures_dir)
    return saved_paths
