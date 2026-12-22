"""Combine the audio and video models' predictions (late fusion).

Every method scores each letter the same way:

    score = alpha * log P_audio + (1 - alpha) * log P_video

and picks the highest. They differ only in how alpha is chosen:

    equal     alpha = 0.5
    fixed     one alpha, tuned over all noise levels together
    adaptive  a different alpha for each example, lower when the audio model is
              unsure: alpha = sigmoid(a - b * H), where H is the entropy of the
              audio probabilities, from 0 (certain) to 1 (no idea)
"""

from __future__ import annotations

import numpy as np

ALPHAS = np.linspace(0, 1, 41)
A_GRID = np.linspace(-6, 10, 33)
B_GRID = np.linspace(0, 30, 31)

ByNoise = dict  # noise level -> audio log-probabilities (examples, letters)


def accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float((scores.argmax(axis=1) == labels).mean())


def fuse(audio: np.ndarray, video: np.ndarray, alpha) -> np.ndarray:
    """alpha is one number, or one value per example."""
    alpha = np.reshape(alpha, (-1, 1))
    return alpha * audio + (1 - alpha) * video


def entropy(log_p: np.ndarray) -> np.ndarray:
    return -(np.exp(log_p) * log_p).sum(axis=1) / np.log(log_p.shape[1])


def adaptive_alpha(audio: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(b * entropy(audio) - a))


def _middle_of_best(values: np.ndarray, grid: np.ndarray) -> float:
    """The grid point with the highest value, or the middle one if several tie."""
    best = np.flatnonzero(values == values.max())
    return float(grid[best[len(best) // 2]])


def alpha_curve(audio: np.ndarray, video: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Accuracy at each value in ALPHAS."""
    return np.array([accuracy(fuse(audio, video, alpha), labels) for alpha in ALPHAS])


def tune_fixed(audio: ByNoise, video: np.ndarray, labels: np.ndarray) -> float:
    """The alpha with the best accuracy averaged over the noise levels."""
    curves = [alpha_curve(a, video, labels) for a in audio.values()]
    return _middle_of_best(np.mean(curves, axis=0), ALPHAS)


def tune_adaptive(audio: ByNoise, video: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The (a, b) with the best accuracy averaged over the noise levels.

    Ties go to the smaller b, i.e. the simpler rule (b = 0 is a fixed alpha).
    """
    pooled_audio = np.concatenate(list(audio.values()))
    pooled_video = np.tile(video, (len(audio), 1))
    pooled_labels = np.tile(labels, len(audio))

    best_score, best = -1.0, (0.0, 0.0)
    for b in B_GRID:
        scores = np.array(
            [
                accuracy(fuse(pooled_audio, pooled_video, adaptive_alpha(pooled_audio, a, b)), pooled_labels)
                for a in A_GRID
            ]
        )
        if scores.max() > best_score:
            best_score, best = scores.max(), (_middle_of_best(scores, A_GRID), float(b))
    return best
