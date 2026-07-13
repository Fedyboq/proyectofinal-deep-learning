"""CLI for the official Overcooked-AI competition evaluator.

Usage:
    python -m src.evaluate_competition --config configs/competition.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.competition_evaluation import evaluate_competition, format_final_score_report
from src.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Show each competition rollout in a pygame window.",
    )
    parser.add_argument(
        "--render-fps",
        type=float,
        default=10,
        help="Frames per second when --render is enabled (default: 10).",
    )
    parser.add_argument(
        "--scenario",
        type=int,
        default=None,
        help="Run only the specified scenario ID.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_yaml(config_path)
    if args.render:
        rendering = dict(config.get("rendering", {}) or {})
        rendering.update({"mode": "window", "fps": args.render_fps})
        config["rendering"] = rendering
    result = evaluate_competition(config, config_path=config_path, scenario_id=args.scenario)
    print(format_final_score_report(result["score_reports"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
