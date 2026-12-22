"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOURS = ["#2a78d6", "#1baf7a", "#eda100"]


def noise_label(snr) -> str:
    return "clean" if snr == "clean" else f"{snr} dB"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_noise_curves(mean: pd.DataFrame, spread: pd.DataFrame, systems: list[str], path: Path) -> None:
    """Accuracy against noise, one line per system, with a band of one standard deviation."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(mean.columns))
    for system, colour in zip(systems, COLOURS):
        y, s = mean.loc[system].to_numpy(), spread.loc[system].to_numpy()
        ax.plot(x, y, color=colour, marker="o", linewidth=2, label=system)
        ax.fill_between(x, y - s, y + s, color=colour, alpha=0.15, linewidth=0)
    ax.set_xticks(x, mean.columns)
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Babble noise level (louder to the right)", color=MUTED)
    ax.set_ylabel("Letters recognised", color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Accuracy on four unseen talkers", loc="left", color=INK)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    _save(fig, path)


def plot_confusions(matrices: dict[str, np.ndarray], letters: str, path: Path) -> None:
    """One confusion matrix per system: rows are the true letter, as a share of that letter."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.2 * len(matrices), 5.4))
    names = letters.upper()
    for ax, (title, counts) in zip(np.atleast_1d(axes), matrices.items()):
        image = ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("Recognised as", color=MUTED)
        ax.set_title(title, loc="left", color=INK)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Letter spoken", color=MUTED)
    fig.colorbar(image, ax=axes, shrink=0.75, format=lambda v, _: f"{v:.0%}")
    _save(fig, path)


def plot_mouths(rows: dict[str, np.ndarray], path: Path) -> None:
    """Mouth crops over time, one row per talker, to check the crops by eye."""
    columns = min(10, min(len(r) for r in rows.values()))
    fig, axes = plt.subplots(len(rows), columns, figsize=(columns * 1.1, len(rows) * 0.62), squeeze=False)
    for axis_row, (name, mouths) in zip(axes, rows.items()):
        frames = np.linspace(0, len(mouths) - 1, columns).round().astype(int)
        for ax, frame in zip(axis_row, frames):
            ax.imshow(mouths[frame], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axis_row[0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8, color=MUTED)
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    _save(fig, path)
