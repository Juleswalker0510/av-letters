"""Visual features from the mouth crops."""

from __future__ import annotations

import cv2
import numpy as np

from .audio import add_deltas


def pixel_features(mouths: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Shrunken greyscale pixels, 0 to 1: (examples, frames, width * height)."""
    n, frames = mouths.shape[:2]
    images = mouths.reshape(-1, *mouths.shape[2:])
    small = np.stack([cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA) for image in images])
    return small.reshape(n, frames, -1).astype(np.float32) / 255


def dct_features(mouths: np.ndarray, size: tuple[int, int], n: int) -> np.ndarray:
    """Low-frequency 2D DCT coefficients: (examples, frames, n * (n + 1) / 2).

    Coefficients with row + column < n describe the broad shape of the mouth.
    Higher ones describe fine texture, which varies between recordings.
    """
    width, height = size
    rows, cols = np.indices((height, width))
    keep = rows + cols < n
    out = []
    for image in mouths.reshape(-1, *mouths.shape[2:]):
        small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        out.append(cv2.dct(small.astype(np.float32) / 255)[keep])
    return np.stack(out).reshape(*mouths.shape[:2], -1)


class VideoFeatures:
    """Turns mouth crops into model input: (examples, channels, features, frames).

    PCA and scaling are learned from the training talkers by ``fit`` and then
    applied unchanged to everyone else.
    """

    def __init__(self, settings: dict) -> None:
        self.settings = settings

    def _raw(self, mouths: np.ndarray) -> np.ndarray:
        s = self.settings
        if s["feature"] == "dct":
            features = dct_features(mouths, s["size"], s["n"])
        elif s["feature"] == "pixels":
            features = pixel_features(mouths, s["size"])
        else:
            raise ValueError(f"Unknown video feature '{s['feature']}'")
        # Subtracting each clip's average leaves movement, and removes fixed
        # differences in lighting, face and position between talkers.
        return features - features.mean(axis=1, keepdims=True)

    def fit(self, mouths: np.ndarray) -> "VideoFeatures":
        flat = self._raw(mouths)
        flat = flat.reshape(-1, flat.shape[2])
        self.components = None
        if self.settings["pca"]:
            # Eigenvectors of the covariance matrix, largest eigenvalue first.
            _, vectors = np.linalg.eigh(np.cov(flat, rowvar=False))
            self.components = vectors[:, ::-1][:, : self.settings["pca"]]
            flat = flat @ self.components
        self.mean, self.std = flat.mean(axis=0), flat.std(axis=0) + 1e-8
        return self

    def transform(self, mouths: np.ndarray) -> np.ndarray:
        features = self._raw(mouths)
        if self.components is not None:
            features = features @ self.components
        return add_deltas((features - self.mean) / self.std, self.settings["deltas"])
