"""Version 3 Experiment: Train & compare LR, RF, and XGBoost with Dynamic-K / Inactivity-Decay Elo."""

from __future__ import annotations

import json
import logging
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from run_v2_experiment import V2_FEATURES
from src.config import (
    ELO_BASE,
    ELO_LEVEL_MULTIPLIER,
    MODEL_REPORTS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_YEARS,
    TRAIN_YEARS,
    VAL_YEARS,
    VALID_SURFACES,
)
from src.ml_common import META_COLS, SplitData, save_model_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_v3_experiment")

# Dynamic Elo parameters
K_NEW = 48.0
K_VET = 28.0
NEW_PLAYER_MATCHES = 30
INACTIVITY_THRESHOLD_DAYS = 60
DECAY_RATE_ANNUAL = 0.25

V3_FEATURES = [
    "dyn_elo_diff" if f == "elo_diff" else ("dyn_surface_elo_diff" if f == "surface_elo_diff" else f)
    for f in V2_FEATURES
]

V3_MODELS_ROOT = MODELS_DIR / "v3"
V3_REPORTS_ROOT = REPORTS_DIR / "models_v3"
V2_REPORTS_ROOT = REPORTS_DIR / "models_v2"


def _expected(ea: float, eb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((eb - ea) / 400.0))


def _decay_elo(elo: float, days_inactive: int | None) -> float:
    if days_inactive is None or days_inactive <= INACTIVITY_THRESHOLD_DAYS:
        return elo
    excess_years = (days_inactive - INACTIVITY_THRESHOLD_DAYS) / 365.0
    retention = float(np.exp(-DECAY_RATE_ANNUAL * excess_years))
    return ELO_BASE + (elo - ELO_BASE) * retention


def compute_dynamic_elo_features(
    matches_clean: pd.DataFrame,
    features_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sequentially compute strictly pre-match Dynamic-K & Inactivity-Decay Elo."""
    m_sorted = matches_clean.sort_values(
        ["tourney_date", "tourney_id", "round_order", "match_num"], kind="mergesort"
    ).reset_index(drop=True)

    p1_map = dict(zip(features_df["match_id"], features_df["p1_id"]))

    elo_ov: dict[int, float] = defaultdict(lambda: ELO_BASE)
    elo_sf: dict[tuple[int, str], float] = defaultdict(lambda: ELO_BASE)
    m_count: dict[int, int] = defaultdict(int)
    last_date: dict[int, pd.Timestamp] = {}

    dyn_rows: dict[int, tuple[float, float]] = {}
    for row in m_sorted.itertuples(index=False):
        mid = int(row.match_id)
        w_id, l_id = int(row.winner_id), int(row.loser_id)
        surf = row.surface
        m_date = pd.Timestamp(row.match_date)

        w_days = (m_date - last_date[w_id]).days if w_id in last_date else None
        l_days = (m_date - last_date[l_id]).days if l_id in last_date else None

        w_elo = _decay_elo(elo_ov[w_id], w_days)
        l_elo = _decay_elo(elo_ov[l_id], l_days)
        w_selo = _decay_elo(elo_sf[(w_id, surf)], w_days)
        l_selo = _decay_elo(elo_sf[(l_id, surf)], l_days)

        p1_id = p1_map.get(mid)
        if p1_id is not None:
            if p1_id == w_id:
                dyn_rows[mid] = (round(w_elo - l_elo, 2), round(w_selo - l_selo, 2))
            else:
                dyn_rows[mid] = (round(l_elo - w_elo, 2), round(l_selo - w_selo, 2))

        mult = ELO_LEVEL_MULTIPLIER.get(row.tourney_level, 1.0)
        kw = (K_NEW if m_count[w_id] < NEW_PLAYER_MATCHES else K_VET) * mult
        kl = (K_NEW if m_count[l_id] < NEW_PLAYER_MATCHES else K_VET) * mult

        exp_w = _expected(w_elo, l_elo)
        elo_ov[w_id] = w_elo + kw * (1.0 - exp_w)
        elo_ov[l_id] = l_elo + kl * (0.0 - (1.0 - exp_w))

        exp_ws = _expected(w_selo, l_selo)
        elo_sf[(w_id, surf)] = w_selo + (kw * 0.9) * (1.0 - exp_ws)
        elo_sf[(l_id, surf)] = l_selo + (kl * 0.9) * (0.0 - (1.0 - exp_ws))

        m_count[w_id] += 1
        m_count[l_id] += 1
        last_date[w_id] = m_date
        last_date[l_id] = m_date

    dyn_df = pd.DataFrame.from_dict(
        dyn_rows, orient="index", columns=["dyn_elo_diff", "dyn_surface_elo_diff"]
    )
    dyn_df.index.name = "match_id"
    merged = features_df.merge(dyn_df.reset_index(), on="match_id", how="left")

    # Save latest dynamic Elo per player for downstream inference / LLM layer
    latest_rows = []
    for pid in sorted(elo_ov.keys()):
        r = {
            "player_id": pid,
            "dyn_elo_overall": round(elo_ov[pid], 2),
            "last_match_date": last_date[pid].strftime("%Y-%m-%d") if pid in last_date else None,
        }
        for s in VALID_SURFACES:
            r[f"dyn_elo_{s.lower()}"] = round(elo_sf[(pid, s)], 2)
        latest_rows.append(r)
    latest_dyn_elo = pd.DataFrame(latest_rows)
    return merged, latest_dyn_elo


def build_v3_splits() -> tuple[SplitData, pd.DataFrame]:
    features_df = pd.read_csv(PROCESSED_DIR / "match_features.csv", low_memory=False)
    features_df["match_date"] = pd.to_datetime(features_df["match_date"])

    matches_clean = pd.read_csv(
        PROCESSED_DIR / "matches_clean.csv",
        usecols=[
            "match_id", "tourney_date", "tourney_id", "round_order", "match_num",
            "match_date", "surface", "tourney_level", "winner_id", "loser_id",
        ],
    )
    matches_clean["match_date"] = pd.to_datetime(matches_clean["match_date"])

    enriched_df, latest_dyn_elo = compute_dynamic_elo_features(matches_clean, features_df)
    surf_dummies = pd.get_dummies(enriched_df["surface"], prefix="surface", dtype=int)
    enriched_df = pd.concat([enriched_df, surf_dummies], axis=1)

    X_all = enriched_df[V3_FEATURES]
    y_all = enriched_df["target"].astype(int)
    meta_all = enriched_df[META_COLS].copy()

    train_mask = (enriched_df["year"] >= TRAIN_YEARS[0]) & (enriched_df["year"] <= TRAIN_YEARS[1])
    val_mask = (enriched_df["year"] >= VAL_YEARS[0]) & (enriched_df["year"] <= VAL_YEARS[1])
    test_mask = (enriched_df["year"] >= TEST_YEARS[0]) & (enriched_df["year"] <= TEST_YEARS[1])

    splits = SplitData(
        X_train=X_all[train_mask].reset_index(drop=True),
        y_train=y_all[train_mask].reset_index(drop=True),
        meta_train=meta_all[train_mask].reset_index(drop=True),
        X_val=X_all[val_mask].reset_index(drop=True),
        y_val=y_all[val_mask].reset_index(drop=True),
        meta_val=meta_all[val_mask].reset_index(drop=True),
        X_test=X_all[test_mask].reset_index(drop=True),
        y_test=y_all[test_mask].reset_index(drop=True),
        meta_test=meta_all[test_mask].reset_index(drop=True),
        feature_names=V3_FEATURES,
    )
    return splits, latest_dyn_elo


def train_v3_logistic_regression(splits: SplitData) -> dict:
    best_model, best_c, best_loss = None, None, float("inf")
    for c_val in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_SEED)),
        ])
        pipe.fit(splits.X_train, splits.y_train)
        loss = float(log_loss(splits.y_val, pipe.predict_proba(splits.X_val)[:, 1]))
        if loss < best_loss:
            best_loss, best_model, best_c = loss, pipe, c_val

    assert best_model is not None
    coefs = best_model.named_steps["clf"].coef_[0]
    feat_imp = (
        pd.DataFrame({
            "feature": splits.feature_names,
            "coefficient": np.round(coefs, 5),
            "importance": np.round(np.abs(coefs), 5),
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return save_model_artifacts(
        model_slug="logistic_regression",
        model_display_name="Logistic Regression (v3)",
        model=best_model,
        splits=splits,
        val_prob=best_model.predict_proba(splits.X_val)[:, 1],
        test_prob=best_model.predict_proba(splits.X_test)[:, 1],
        feature_importance=feat_imp,
        best_params={"C": best_c, "n_features": len(V3_FEATURES), "elo": "dynamic_k_decay"},
        models_root=V3_MODELS_ROOT,
        reports_root=V3_REPORTS_ROOT,
    )


def train_v3_random_forest(splits: SplitData) -> dict:
    best_model, best_params, best_loss = None, {}, float("inf")
    param_grid = [
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 15},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 20},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 25},
        {"n_estimators": 400, "max_depth": 14, "min_samples_leaf": 25},
    ]
    for params in param_grid:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features="sqrt",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ])
        pipe.fit(splits.X_train, splits.y_train)
        loss = float(log_loss(splits.y_val, pipe.predict_proba(splits.X_val)[:, 1]))
        if loss < best_loss:
            best_loss, best_model, best_params = loss, pipe, params

    assert best_model is not None
    feat_imp = (
        pd.DataFrame({
            "feature": splits.feature_names,
            "importance": np.round(best_model.named_steps["clf"].feature_importances_, 6),
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return save_model_artifacts(
        model_slug="random_forest",
        model_display_name="Random Forest (v3)",
        model=best_model,
        splits=splits,
        val_prob=best_model.predict_proba(splits.X_val)[:, 1],
        test_prob=best_model.predict_proba(splits.X_test)[:, 1],
        feature_importance=feat_imp,
        best_params={**best_params, "n_features": len(V3_FEATURES), "elo": "dynamic_k_decay"},
        models_root=V3_MODELS_ROOT,
        reports_root=V3_REPORTS_ROOT,
    )


def train_v3_xgboost(splits: SplitData) -> dict:
    best_model, best_params, best_loss = None, {}, float("inf")
    param_grid = [
        {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 10, "reg_lambda": 2.0},
        {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 20, "reg_lambda": 5.0},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 15, "reg_lambda": 3.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 20, "reg_lambda": 5.0},
    ]
    for params in param_grid:
        clf = XGBClassifier(
            n_estimators=1500,
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            min_child_weight=params["min_child_weight"],
            reg_lambda=params["reg_lambda"],
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            early_stopping_rounds=40,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        clf.fit(
            splits.X_train,
            splits.y_train,
            eval_set=[(splits.X_val, splits.y_val)],
            verbose=False,
        )
        loss = float(log_loss(splits.y_val, clf.predict_proba(splits.X_val)[:, 1]))
        best_iter = getattr(clf, "best_iteration", clf.n_estimators)
        if loss < best_loss:
            best_loss = loss
            best_model = clf
            best_params = {
                **params,
                "best_iteration": int(best_iter),
                "n_features": len(V3_FEATURES),
                "elo": "dynamic_k_decay",
            }

    assert best_model is not None
    feat_imp = (
        pd.DataFrame({
            "feature": splits.feature_names,
            "importance": np.round(best_model.feature_importances_, 6),
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return save_model_artifacts(
        model_slug="xgboost",
        model_display_name="XGBoost (v3)",
        model=best_model,
        splits=splits,
        val_prob=best_model.predict_proba(splits.X_val)[:, 1],
        test_prob=best_model.predict_proba(splits.X_test)[:, 1],
        feature_importance=feat_imp,
        best_params=best_params,
        models_root=V3_MODELS_ROOT,
        reports_root=V3_REPORTS_ROOT,
    )


def compare_all_versions() -> pd.DataFrame:
    comp_dir = V3_REPORTS_ROOT / "comparison"
    fig_dir = comp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    slug_names = [
        ("logistic_regression", "Logistic Regression"),
        ("random_forest", "Random Forest"),
        ("xgboost", "XGBoost"),
    ]
    for slug, base_name in slug_names:
        v1 = json.loads((MODEL_REPORTS_DIR / slug / "metrics.json").read_text(encoding="utf-8"))
        v2 = json.loads((V2_REPORTS_ROOT / slug / "metrics.json").read_text(encoding="utf-8"))
        v3 = json.loads((V3_REPORTS_ROOT / slug / "metrics.json").read_text(encoding="utf-8"))
        for ver, summary in [
            ("v1 (92 feats)", v1),
            ("v2 (26 feats)", v2),
            ("v3 (26 + DynElo)", v3),
        ]:
            for split_name in ("validation", "test"):
                m = summary[split_name]
                rows.append({
                    "model": base_name,
                    "version": ver,
                    "split": split_name,
                    "accuracy": m["accuracy"],
                    "roc_auc": m["roc_auc"],
                    "log_loss": m["log_loss"],
                    "brier_score": m["brier_score"],
                    "f1_score": m["f1_score"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(comp_dir / "v1_v2_v3_comparison.csv", index=False)

    test_df = df[df["split"] == "test"].copy()
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    palette = {"v1 (92 feats)": "#a0aec0", "v2 (26 feats)": "#63b3ed", "v3 (26 + DynElo)": "#2b6cb0"}
    for ax, metric, title in [
        (axes[0], "accuracy", "Test Accuracy (Higher is Better)"),
        (axes[1], "roc_auc", "Test ROC-AUC (Higher is Better)"),
        (axes[2], "log_loss", "Test Log Loss (Lower is Better)"),
    ]:
        sns.barplot(data=test_df, x="model", y=metric, hue="version", palette=palette, ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        if metric in ("accuracy", "roc_auc"):
            ax.set_ylim(0.60, max(0.75, test_df[metric].max() + 0.03))
        else:
            ax.set_ylim(0.58, test_df[metric].max() + 0.015)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.4f", fontsize=7.5, padding=2)

    plt.suptitle("Version 1 vs Version 2 vs Version 3 (Dynamic-K/Decay Elo) — Test Set (2024–2025)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "v1_v2_v3_test_comparison.png", dpi=150)
    plt.close(fig)
    return df


def main() -> None:
    logger.info("Building Version 3 splits with Dynamic-K / Inactivity-Decay Elo...")
    splits, latest_dyn_elo = build_v3_splits()
    V3_MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    latest_dyn_elo.to_csv(V3_MODELS_ROOT / "player_dyn_elo.csv", index=False)

    train_v3_logistic_regression(splits)
    train_v3_random_forest(splits)
    train_v3_xgboost(splits)

    comp_df = compare_all_versions()
    print("\n=== VERSION 1 VS VERSION 2 VS VERSION 3 ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
