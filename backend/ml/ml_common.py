"""Shared ML utilities: time-based splitting, preprocessing, metrics, and per-model visualizations."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from .config import (
    MODEL_REPORTS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    TEST_YEARS,
    TRAIN_YEARS,
    VAL_YEARS,
)

logger = logging.getLogger(__name__)

META_COLS = [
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
]

CATEGORICAL_FEATURES = ["surface", "tourney_level"]


@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: pd.Series
    meta_val: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    meta_test: pd.DataFrame
    feature_names: list[str]


def load_and_split_data(
    features_path: Path = PROCESSED_DIR / "match_features.csv",
    feature_subset: list[str] | None = None,
) -> SplitData:
    """Load pre-match features and create strict time-based train/val/test splits."""
    df = pd.read_csv(features_path, low_memory=False)
    df["match_date"] = pd.to_datetime(df["match_date"])

    # One-hot encode low-cardinality match context categoricals
    cat_dummies = pd.get_dummies(df[CATEGORICAL_FEATURES], prefix=CATEGORICAL_FEATURES, dtype=int)

    numeric_cols = [
        c
        for c in df.columns
        if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    X_all = pd.concat([df[numeric_cols], cat_dummies], axis=1)
    if feature_subset is not None:
        missing = [f for f in feature_subset if f not in X_all.columns]
        if missing:
            raise ValueError(f"Requested features not found: {missing}")
        X_all = X_all[feature_subset]
    y_all = df["target"].astype(int)
    meta_all = df[META_COLS].copy()

    train_mask = (df["year"] >= TRAIN_YEARS[0]) & (df["year"] <= TRAIN_YEARS[1])
    val_mask = (df["year"] >= VAL_YEARS[0]) & (df["year"] <= VAL_YEARS[1])
    test_mask = (df["year"] >= TEST_YEARS[0]) & (df["year"] <= TEST_YEARS[1])

    logger.info(
        "Time-based split counts -> Train (%d-%d): %d | Val (%d-%d): %d | Test (%d-%d): %d | Features: %d",
        TRAIN_YEARS[0], TRAIN_YEARS[1], int(train_mask.sum()),
        VAL_YEARS[0], VAL_YEARS[1], int(val_mask.sum()),
        TEST_YEARS[0], TEST_YEARS[1], int(test_mask.sum()),
        X_all.shape[1],
    )

    return SplitData(
        X_train=X_all[train_mask].reset_index(drop=True),
        y_train=y_all[train_mask].reset_index(drop=True),
        meta_train=meta_all[train_mask].reset_index(drop=True),
        X_val=X_all[val_mask].reset_index(drop=True),
        y_val=y_all[val_mask].reset_index(drop=True),
        meta_val=meta_all[val_mask].reset_index(drop=True),
        X_test=X_all[test_mask].reset_index(drop=True),
        y_test=y_all[test_mask].reset_index(drop=True),
        meta_test=meta_all[test_mask].reset_index(drop=True),
        feature_names=X_all.columns.tolist(),
    )


def compute_metrics(y_true: np.ndarray | pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Compute standard binary classification & probability calibration metrics."""
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "n_samples": int(len(y_true)),
    }


def save_model_artifacts(
    model_slug: str,
    model_display_name: str,
    model: object,
    splits: SplitData,
    val_prob: np.ndarray,
    test_prob: np.ndarray,
    feature_importance: pd.DataFrame,
    best_params: dict | None = None,
    models_root: Path = MODELS_DIR,
    reports_root: Path = MODEL_REPORTS_DIR,
) -> dict:
    """Save trained model, predictions, metrics JSON, and model-specific visualizations."""
    model_dir = models_root / model_slug
    report_dir = reports_root / model_slug
    fig_dir = report_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save serialized model & feature list
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "feature_names.json").write_text(
        json.dumps(splits.feature_names, indent=2), encoding="utf-8"
    )

    # 2. Compute & save metrics
    val_metrics = compute_metrics(splits.y_val, val_prob)
    test_metrics = compute_metrics(splits.y_test, test_prob)

    # Surface-level test accuracy
    test_pred = (test_prob >= 0.5).astype(int)
    surface_metrics = {}
    for surf in ("Hard", "Clay", "Grass"):
        mask = (splits.meta_test["surface"] == surf).to_numpy()
        if mask.sum() > 0:
            surface_metrics[surf] = compute_metrics(splits.y_test[mask], test_prob[mask])

    summary = {
        "model_slug": model_slug,
        "model_name": model_display_name,
        "train_years": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}",
        "val_years": f"{VAL_YEARS[0]}-{VAL_YEARS[1]}",
        "test_years": f"{TEST_YEARS[0]}-{TEST_YEARS[1]}",
        "best_params": best_params or {},
        "validation": val_metrics,
        "test": test_metrics,
        "test_by_surface": surface_metrics,
    }
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Save predictions CSVs
    val_out = splits.meta_val.copy()
    val_out["y_prob"] = np.round(val_prob, 5)
    val_out["y_pred"] = (val_prob >= 0.5).astype(int)
    val_out.to_csv(report_dir / "val_predictions.csv", index=False)

    test_out = splits.meta_test.copy()
    test_out["y_prob"] = np.round(test_prob, 5)
    test_out["y_pred"] = test_pred
    test_out.to_csv(report_dir / "test_predictions.csv", index=False)

    # 4. Save feature importance / coefficients
    feature_importance.to_csv(report_dir / "feature_importance.csv", index=False)

    # 5. Generate model-specific visualizations
    sns.set_theme(style="whitegrid", context="notebook")

    # 5a. ROC Curve (Val vs Test)
    fig, ax = plt.subplots(figsize=(7, 6))
    for label, y_t, y_p, color in [
        (f"Validation ({VAL_YEARS[0]}–{VAL_YEARS[1]})", splits.y_val, val_prob, "#dd6b20"),
        (f"Test ({TEST_YEARS[0]}–{TEST_YEARS[1]})", splits.y_test, test_prob, "#2b6cb0"),
    ]:
        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc_val = roc_auc_score(y_t, y_p)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc_val:.4f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title(f"{model_display_name} — ROC Curve", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 5b. Test Confusion Matrix & Calibration Curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cm = confusion_matrix(splits.y_test, test_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred P2 Win (0)", "Pred P1 Win (1)"],
        yticklabels=["True P2 Win (0)", "True P1 Win (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"{model_display_name} — Test Confusion Matrix", fontweight="bold")

    prob_true, prob_pred = calibration_curve(splits.y_test, test_prob, n_bins=10, strategy="uniform")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    axes[1].plot(prob_pred, prob_true, "o-", color="#2b6cb0", linewidth=2, label=model_display_name)
    axes[1].set_title(
        f"{model_display_name} — Test Calibration (Brier={test_metrics['brier_score']:.4f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Fraction of Positives")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "confusion_and_calibration.png", dpi=150)
    plt.close(fig)

    # 5c. Top 20 Feature Importance / Coefficients
    top20 = feature_importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top20["feature"], top20["importance"], color="#38a169")
    ax.set_title(f"{model_display_name} — Top 20 Features", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fig.savefig(fig_dir / "top_features.png", dpi=150)
    plt.close(fig)

    logger.info(
        "[%s] Val Acc=%.4f AUC=%.4f LogLoss=%.4f | Test Acc=%.4f AUC=%.4f LogLoss=%.4f",
        model_display_name,
        val_metrics["accuracy"],
        val_metrics["roc_auc"],
        val_metrics["log_loss"],
        test_metrics["accuracy"],
        test_metrics["roc_auc"],
        test_metrics["log_loss"],
    )
    return summary
