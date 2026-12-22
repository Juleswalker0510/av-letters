"""Steps shared by the scripts and notebooks: features, training and saved models."""

from __future__ import annotations

import numpy as np

from .audio import add_noise, audio_features
from .dataset import load_babble, load_examples
from .training import load_model, log_probabilities, save_model, train_model
from .video import VideoFeatures

MODELS = {
    "audio_clean": "Audio, trained on clean speech",
    "audio_noisy": "Audio, trained with noise",
    "video": "Video",
}


def training_inputs(name: str, config: dict, train, val, video_features: VideoFeatures):
    """(x, y, x_val) for one of MODELS."""
    if name == "video":
        return video_features.transform(train.mouths), train.labels, video_features.transform(val.mouths)

    settings = config["audio"]
    copies = [audio_features(train.audio, settings)]
    if name == "audio_noisy":
        babble = load_babble(config, "babble_dev")
        for copy in range(1, config["noise"]["noisy_copies"] + 1):
            noisy = add_noise(train.audio, babble, config["noise"]["train_snr"], seed=copy)
            copies.append(audio_features(noisy, settings))
    return np.concatenate(copies), np.tile(train.labels, len(copies)), audio_features(val.audio, settings)


def train_all(config: dict) -> list[dict]:
    """Train every model with every seed, skipping any already saved."""
    train, val = load_examples(config, "train"), load_examples(config, "val")
    video_features = VideoFeatures(config["video"]).fit(train.mouths)
    log = []
    for name in MODELS:
        paths = {seed: config["paths"]["models"] / f"{name}_{seed}.pt" for seed in config["training"]["seeds"]}
        if all(path.exists() for path in paths.values()):
            print(f"{name}: already trained")
            continue
        x, y, x_val = training_inputs(name, config, train, val, video_features)
        for seed, path in paths.items():
            if path.exists():
                continue
            model, history = train_model(x, y, x_val, val.labels, config["training"], seed)
            save_model(model, x.shape[1], path)
            best = max(history, key=lambda row: row["val_accuracy"])
            print(f"{name}, seed {seed}: validation accuracy {best['val_accuracy']:.3f} (epoch {best['epoch']})")
            log += [{"model": name, "seed": seed, **row} for row in history]
    return log


def predict_group(config: dict, group: str, seed: int, examples, video_features: VideoFeatures) -> dict:
    """Log-probabilities from the three models trained with ``seed``.

    {"audio_clean": {noise level: array}, "audio_noisy": {...}, "video": array}
    """
    folder = config["paths"]["models"]
    babble = load_babble(config, "babble_test" if group == "test" else "babble_dev")
    audio_models = {n: load_model(folder / f"{n}_{seed}.pt") for n in MODELS if n != "video"}
    out: dict = {name: {} for name in audio_models}
    for snr in config["noise"]["snrs"]:
        # Seeds from 100 up, so evaluation never repeats a training mix. Every
        # noise level uses the same piece of babble, only louder.
        x = audio_features(add_noise(examples.audio, babble, snr, seed=100 + seed), config["audio"])
        for name, model in audio_models.items():
            out[name][snr] = log_probabilities(model, x)
    video_model = load_model(folder / f"video_{seed}.pt")
    out["video"] = log_probabilities(video_model, video_features.transform(examples.mouths))
    return out
