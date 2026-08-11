"""Command-line interface for project experiments."""

from __future__ import annotations

import argparse
from pprint import pprint

from pendulum_dqn.agents import build_agent
from pendulum_dqn.config import load_config
from pendulum_dqn.training import train_agent


def build_parser() -> argparse.ArgumentParser:
    """Build the Pendulum experiment command-line parser.

    Returns:
        A parser configured with the supported experiment commands.
    """
    parser = argparse.ArgumentParser(description="Pendulum DQN experiment runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a configured agent")
    train.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    train.add_argument(
        "--dry-run", action="store_true", help="Print resolved config without training"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Pendulum experiment command-line interface.

    Args:
        argv: Command-line arguments without the executable name. Uses
            ``sys.argv`` when omitted.

    Returns:
        A process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        config = load_config(args.config)
        if args.dry_run:
            pprint(config.to_dict())
            return 0
        agent = build_agent(config.environment, config.agent)
        train_agent(agent, config)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
