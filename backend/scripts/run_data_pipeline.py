"""End-to-end data preparation, feature engineering, analysis, and visualization runner."""

from __future__ import annotations

import logging
import time

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.analysis_viz import compute_feature_analysis, generate_visualizations
from backend.ml.data_cleaning import run_cleaning_pipeline
from backend.ml.feature_engineering import run_feature_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_data_pipeline")


def main() -> None:
    t0 = time.perf_counter()

    logger.info("Step 1/3: Cleaning raw ATP matches and building player & surface profiles...")
    matches_clean, player_profiles, surface_stats = run_cleaning_pipeline()

    logger.info("Step 2/3: Engineering leakage-free pre-match features (Elo, form, H2H, rolling stats)...")
    features_df, enriched_profiles = run_feature_pipeline(matches_clean, player_profiles)

    logger.info("Step 3/3: Running correlation/feature analysis and generating visualizations...")
    analysis_df = compute_feature_analysis(features_df)
    figures = generate_visualizations(matches_clean, enriched_profiles, features_df, analysis_df)

    elapsed = time.perf_counter() - t0
    logger.info("Pipeline completed in %.2f seconds.", elapsed)
    print("\n=== SUMMARY ===")
    print(f"Cleaned matches:       {len(matches_clean):,}")
    print(f"Player profiles:       {len(enriched_profiles):,}")
    print(f"Surface stat rows:     {len(surface_stats):,}")
    print(f"Pre-match feature rows:{len(features_df):,} x {features_df.shape[1]} cols")
    print(f"Analyzed features:     {len(analysis_df)}")
    print(f"Figures generated:     {len(figures)}")
    print("\nTop 10 Predictive Features (by |Pearson r|):")
    print(
        analysis_df.head(10)[["feature", "pearson_r", "spearman_r", "mutual_info", "missing_pct"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
