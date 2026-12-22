import numpy as np
import pytest
import torch

from av_letters.model import LetterCNN, time_shift
from av_letters.training import load_model, log_probabilities, save_model, train_model

SETTINGS = {"epochs": 5, "batch_size": 16, "learning_rate": 0.001}


@pytest.mark.parametrize("shape", [(1, 13, 52), (3, 6, 20), (3, 32, 20)])
def test_audio_and_video_shapes_fit_the_model(shape):
    out = LetterCNN(shape[0])(torch.zeros(4, *shape))
    assert out.shape == (4, 25)


def test_time_shift_only_moves_frames():
    x = torch.arange(20.0).repeat(3, 1, 1, 1)
    shifted = time_shift(x, 0.1)
    assert torch.equal(shifted.sort(dim=-1).values, x)


def easy_data():
    """Two classes that differ in one obvious way."""
    rng = np.random.default_rng(0)
    y = np.arange(64) % 2
    x = rng.normal(0, 0.1, (64, 1, 13, 52)).astype(np.float32)
    x[y == 1, :, :6] += 1
    return x, y.astype(np.int64)


def test_training_learns_and_is_repeatable_after_saving(tmp_path):
    x, y = easy_data()
    model, history = train_model(x, y, x, y, SETTINGS, seed=1)
    assert len(history) == 5
    assert max(row["val_accuracy"] for row in history) > 0.9

    scores = log_probabilities(model, x)
    assert np.exp(scores).sum(axis=1) == pytest.approx(np.ones(64), abs=1e-4)
    save_model(model, 1, tmp_path / "m.pt")
    assert np.allclose(log_probabilities(load_model(tmp_path / "m.pt"), x), scores, atol=1e-5)
