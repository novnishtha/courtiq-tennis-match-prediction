"""CLI for pre-match tennis outcome prediction + TreeSHAP + LLM analytical explanation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.inference import TennisInferenceEngine
from backend.ml.llm_explainer import explain_prediction


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict an ATP tennis match outcome with SHAP drivers and analytical explanation."
    )
    parser.add_argument("--p1", required=True, help="Player 1 name (e.g. 'Jannik Sinner')")
    parser.add_argument("--p2", required=True, help="Player 2 name (e.g. 'Carlos Alcaraz')")
    parser.add_argument("--surface", default="Hard", choices=["Hard", "Clay", "Grass"])
    parser.add_argument("--level", default="G", choices=["G", "M", "A", "F"], help="Tourney level")
    parser.add_argument("--best-of", type=int, default=5, choices=[3, 5])
    parser.add_argument("--round", default="F", help="Round code (e.g. R32, QF, SF, F)")
    parser.add_argument("--provider", default="auto", choices=["auto", "gemini", "openai", "template"])
    parser.add_argument("--show-json", action="store_true", help="Print the grounded JSON brief")
    args = parser.parse_args()

    engine = TennisInferenceEngine()
    result = engine.predict(
        player_1=args.p1,
        player_2=args.p2,
        surface=args.surface,
        tourney_level=args.level,
        best_of=args.best_of,
        round_name=args.round,
    )
    explanation, backend = explain_prediction(result, provider=args.provider)

    if args.show_json:
        print("=== GROUNDED JSON BRIEF ===")
        print(json.dumps(result.match_brief, indent=2))
        print()

    print(f"=== ANALYTICAL REPORT (explainer={backend}) ===")
    print(explanation)


if __name__ == "__main__":
    main()
