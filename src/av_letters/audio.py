"""Audio features (MFCCs) and noise mixing."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from .grid import SAMPLE_RATE

ACTIVE_DB = 30  # frames within 30 dB of the loudest count as speech
POWER_FRAME = 400  # 25 ms


def mel_filterbank(fft_size: int, channels: int) -> np.ndarray:
    """Triangular filters, evenly spaced on the mel scale: (channels, frequency bins).

    The mel scale is finer at low frequencies, as human hearing is.
    """
    top = 1125 * np.log(1 + (SAMPLE_RATE / 2) / 700)
    hz = 700 * (np.exp(np.linspace(0, top, channels + 2) / 1125) - 1)
    edges = np.round(hz * fft_size / SAMPLE_RATE).astype(int)
    if np.any(edges[2:] == edges[:-2]):
        raise ValueError("Too many mel channels for this frame length")

    bank = np.zeros((channels, fft_size // 2 + 1))
    for i, (left, peak, right) in enumerate(zip(edges, edges[1:], edges[2:])):
        for k in range(left, right + 1):
            if k == peak:
                bank[i, k] = 1.0
            elif k < peak:
                bank[i, k] = (k - left) / (peak - left)
            else:
                bank[i, k] = (right - k) / (right - peak)
    return bank


def add_deltas(features: np.ndarray, deltas: int) -> np.ndarray:
    """Stack features with their rate of change as separate channels.

    (examples, frames, features) -> (examples, 1 + deltas, features, frames)
    """
    streams = [features]
    for _ in range(deltas):
        padded = np.pad(streams[-1], ((0, 0), (1, 1), (0, 0)), mode="edge")
        streams.append(padded[:, 2:] - padded[:, :-2])
    return np.stack(streams, axis=1).transpose(0, 1, 3, 2).astype(np.float32)


def mfcc(audio: np.ndarray, frame_ms: int, shift_ms: int, channels: int, ceps: int | None) -> np.ndarray:
    """(examples, samples) -> (examples, frames, features).

    Windowed frames -> magnitude spectrum -> mel filterbank -> log -> DCT.
    With ceps=None the DCT is skipped, giving log-mel features.
    """
    frame = SAMPLE_RATE * frame_ms // 1000
    shift = SAMPLE_RATE * shift_ms // 1000
    fft_size = int(2 ** np.ceil(np.log2(frame)))

    windows = np.lib.stride_tricks.sliding_window_view(audio, frame, axis=1)[:, ::shift]
    spectrum = np.abs(np.fft.rfft(windows * np.hamming(frame), n=fft_size))
    features = np.log(spectrum @ mel_filterbank(fft_size, channels).T + 1e-10)
    if ceps is not None:
        features = dct(features, type=2, norm="ortho", axis=2)[:, :, :ceps]
    return features


def audio_features(audio: np.ndarray, settings: dict) -> np.ndarray:
    """Model input: (examples, channels, features, frames).

    Each coefficient is scaled by its own maximum within the example, which
    removes differences in loudness between recordings.
    """
    parts = []
    for chunk in np.array_split(audio, max(1, len(audio) // 500)):  # keeps memory use low
        f = mfcc(
            chunk, settings["frame_ms"], settings["shift_ms"], settings["channels"], settings["ceps"]
        )
        parts.append(f / np.abs(f).max(axis=1, keepdims=True))
    return add_deltas(np.concatenate(parts), settings["deltas"])


def speech_power(speech: np.ndarray) -> float:
    """Mean power of the frames that contain speech.

    Averaging over silence too would underestimate the speech level and make
    every noise condition easier than its label says.
    """
    n = len(speech) // POWER_FRAME
    power = np.mean(speech[: n * POWER_FRAME].reshape(n, POWER_FRAME) ** 2, axis=1)
    return power[power >= power.max() * 10 ** (-ACTIVE_DB / 10)].mean()


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    """Add noise so that 10 * log10(speech power / noise power) = snr."""
    gain = np.sqrt(speech_power(speech) / (np.mean(noise**2) * 10 ** (snr / 10)))
    return speech + gain * noise


def add_noise(audio: np.ndarray, noise: np.ndarray, snr, seed: int) -> np.ndarray:
    """Add a random piece of ``noise`` to every example.

    snr is "clean", a level in dB, or a (low, high) range to draw from. The
    same seed always gives the same noise.
    """
    if snr == "clean":
        return audio
    rng = np.random.default_rng(seed)
    length = audio.shape[1]
    noisy = np.empty_like(audio)
    for i, speech in enumerate(audio):
        start = rng.integers(0, len(noise) - length + 1)
        level = rng.uniform(*snr) if isinstance(snr, (list, tuple)) else snr
        noisy[i] = mix_at_snr(speech, noise[start : start + length], level)
    return noisy
