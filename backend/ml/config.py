"""Configuration and constants for the tennis match prediction data pipeline."""

import os
from pathlib import Path

# Project roots
BACKEND_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = BACKEND_DIR.parent
WORKSPACE_DIR = PACKAGE_DIR.parent


def load_local_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing env vars."""
    target = env_path or (PACKAGE_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_local_env()

# Data paths (kept in workspace/data as requested)
DATA_DIR = WORKSPACE_DIR / "data"
RAW_ATP_DIR = DATA_DIR / "raw" / "atp"
RAW_MATCHES_DIR = RAW_ATP_DIR / "matches"
RAW_PLAYERS_FILE = RAW_ATP_DIR / "players" / "atp_players.csv"
RAW_RANKINGS_DIR = RAW_ATP_DIR / "rankings"

PROCESSED_DIR = DATA_DIR / "processed"

# Output paths for reports and visualizations
REPORTS_DIR = BACKEND_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = BACKEND_DIR / "models"
MODEL_REPORTS_DIR = REPORTS_DIR / "models"

# Time-based split year boundaries
TRAIN_YEARS = (2010, 2021)
VAL_YEARS = (2022, 2023)
TEST_YEARS = (2024, 2025)

# Match filtering configuration
VALID_SURFACES = ("Hard", "Clay", "Grass")
# Tourney levels: G=Grand Slam, M=Masters 1000, A=ATP 250/500, F=Tour Finals
# Excludes D (Davis Cup team play) and O (Olympics)
VALID_TOURNEY_LEVELS = ("G", "M", "A", "F")

# Deterministic round ordering within a tournament
ROUND_ORDER = {
    "ER": 0,
    "RR": 1,
    "R128": 2,
    "R64": 3,
    "R32": 4,
    "R16": 5,
    "QF": 6,
    "SF": 7,
    "BR": 8,
    "F": 9,
}

# Elo rating parameters
ELO_BASE = 1500.0
ELO_K_OVERALL = 32.0
ELO_K_SURFACE = 28.0
# Tourney level multipliers for K-factor (higher stakes -> slightly larger update)
ELO_LEVEL_MULTIPLIER = {
    "G": 1.25,
    "F": 1.15,
    "M": 1.10,
    "A": 1.00,
}

# Rolling form & statistics windows
RECENT_FORM_WINDOWS = (5, 10, 20)
ROLLING_STATS_WINDOW = 15

# Random seed for deterministic Player A / Player B assignment
RANDOM_SEED = 42
