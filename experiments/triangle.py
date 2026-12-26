"""Draw random 3-asset portfolios on a triangle. Run: python3 -m experiments.triangle"""

import matplotlib.pyplot as plt
import numpy as np

from src.polytope import build_polytope
from src.samplers import hit_and_run

CAP = 0.5
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # 100% in asset 1, 2, 3


def draw(ax: plt.Axes, cap: float, title: str) -> None:
    """Scatter 2,000 random valid portfolios inside the triangle."""
    points = hit_and_run(build_polytope(3, cap), 2000, seed=0) @ CORNERS
    ax.fill(*CORNERS.T, facecolor="none", edgecolor="0.3", linewidth=1.2)
    ax.scatter(*points.T, s=5, color="#2a78d6", alpha=0.5, linewidths=0)
    names = ["100% asset 1", "100% asset 2", "100% asset 3"]
    for corner, name, dy in zip(CORNERS, names, (-0.05, -0.05, 0.03), strict=True):
        ax.text(corner[0], corner[1] + dy, name, ha="center", va="center", fontsize=9)
    ax.set_title(title, fontsize=11, pad=14)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    draw(axes[0], 1.0, "No cap")
    draw(axes[1], CAP, f"At most {CAP:.0%} in each asset")
    fig.suptitle("2,000 random valid portfolios of 3 assets")
    fig.tight_layout()
    fig.savefig("figures/triangle.png", dpi=160)


if __name__ == "__main__":
    main()
