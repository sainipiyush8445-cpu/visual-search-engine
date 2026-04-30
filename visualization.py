"""Matplotlib display helper for query + top-k results."""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        return np.zeros((224, 224, 3), dtype=np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def display_results(
    query_path: str,
    result_paths: list,
    result_dists: list,
    top_k: int = 5,
) -> None:
    """
    Render the query image alongside the top_k results in a single
    matplotlib figure, with similarity scores in the titles.
    """
    n_cols = top_k + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
    fig.patch.set_facecolor("#0f0f1a")

    # Query image
    ax = axes[0]
    ax.imshow(_read_rgb(query_path))
    ax.set_title("QUERY", color="#00e5ff", fontsize=13, fontweight="bold", pad=8)
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_edgecolor("#00e5ff")
        spine.set_linewidth(3)

    # Result images
    for rank, (rpath, rdist) in enumerate(zip(result_paths, result_dists), start=1):
        ax = axes[rank]
        ax.imshow(_read_rgb(rpath))
        similarity = max(0.0, 1.0 - rdist / 2.0)
        color = (
            "#00ff88" if similarity > 0.7
            else "#ffaa00" if similarity > 0.4
            else "#ff4444"
        )
        title = (
            f"#{rank}  ({similarity*100:.1f}% match)\n"
            f"{os.path.basename(rpath)[:22]}"
        )
        ax.set_title(title, color=color, fontsize=10, pad=6)
        ax.axis("off")

    plt.suptitle(
        f"Visual Search Engine  |  Top-{top_k} Similar Images",
        color="white", fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.show()
