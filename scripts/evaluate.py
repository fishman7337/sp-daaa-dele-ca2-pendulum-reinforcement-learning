"""Reserved entry point for model evaluation workflows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    """Validate evaluation arguments and explain the explicit loading workflow."""
    parser = argparse.ArgumentParser(description="Evaluate a trained Pendulum DQN checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to model weights")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.parse_args()
    raise SystemExit(
        "Evaluation checkpoint loading is intentionally explicit. Use the package "
        "helpers in pendulum_dqn.evaluation after constructing the matching agent."
    )


if __name__ == "__main__":
    raise SystemExit(main())
