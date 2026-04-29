"""Plotting helpers kept separate from training logic."""

from __future__ import annotations

from pathlib import Path


def plot_learning_curve(histories: dict[str, list[float]], output_path: str | Path) -> None:
    """Plot one or more reward histories to a PNG file."""

    import matplotlib.pyplot as plt

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, rewards in histories.items():
        ax.plot(range(1, len(rewards) + 1), rewards, label=label)
    ax.set_title("Pendulum DQN Learning Curves")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
