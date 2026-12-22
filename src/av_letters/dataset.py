"""Load the prepared examples and the babble noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import SAMPLE_RATE


@dataclass
class Examples:
    """Letter examples from one or more talkers, all arrays in the same order."""

    audio: np.ndarray    # (examples, samples), float32, -1 to 1
    mouths: np.ndarray   # (examples, frames, height, width), uint8
    labels: np.ndarray   # (examples,), index into LETTERS
    talkers: np.ndarray  # (examples,), talker number


def load_examples(config: dict, group: str) -> Examples:
    """Every example from one talker group: "train", "val", "tune" or "test"."""
    folder = config["paths"]["data"] / "prepared"
    parts = []
    for talker in config["talkers"][group]:
        with np.load(folder / f"s{talker}.npz") as f:
            parts.append((f["audio"], f["mouths"], f["labels"], np.full(len(f["labels"]), talker)))
    audio, mouths, labels, talkers = (np.concatenate(p) for p in zip(*parts))
    return Examples((audio / 32768).astype(np.float32), mouths, labels.astype(np.int64), talkers)


def load_babble(config: dict, group: str) -> np.ndarray:
    """Babble noise: "babble_dev" or "babble_test". The two share no talkers."""
    return np.load(config["paths"]["data"] / "prepared" / f"{group}.npy")


def make_babble(talkers: list[np.ndarray], seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Mix several talkers into babble. Each entry is one talker's joined-up speech.

    Every talker is scaled to the same power, so no single voice stands out.
    """
    length = int(seconds * SAMPLE_RATE)
    mix = np.zeros(length)
    for speech in talkers:
        start = rng.integers(0, len(speech) - length + 1)
        segment = speech[start : start + length]
        mix += segment / np.sqrt(np.mean(segment**2))
    return (mix / np.abs(mix).max()).astype(np.float32)
