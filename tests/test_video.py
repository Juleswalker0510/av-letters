import numpy as np
import pytest

from av_letters.video import VideoFeatures, dct_features

SETTINGS = {"feature": "dct", "size": [32, 32], "n": 3, "pca": None, "deltas": 2}


@pytest.fixture
def mouths():
    return np.random.default_rng(0).integers(0, 256, (6, 20, 32, 64), dtype=np.uint8)


def test_dct_keeps_the_low_frequency_triangle(mouths):
    assert dct_features(mouths, (32, 32), n=3).shape == (6, 20, 6)


def test_a_flat_image_has_only_the_first_coefficient():
    flat = np.full((1, 1, 32, 64), 255, np.uint8)
    assert dct_features(flat, (32, 32), n=3)[0, 0] == pytest.approx([32, 0, 0, 0, 0, 0], abs=1e-4)


@pytest.mark.parametrize(
    "changes, features",
    [({}, 6), ({"feature": "pixels", "size": [8, 4]}, 32), ({"feature": "pixels", "size": [8, 4], "pca": 10}, 10)],
)
def test_model_input_shape(mouths, changes, features):
    x = VideoFeatures({**SETTINGS, **changes}).fit(mouths).transform(mouths)
    assert x.shape == (6, 3, features, 20)
    assert x.dtype == np.float32


def test_scaling_is_learned_from_the_training_clips_only(mouths):
    features = VideoFeatures(SETTINGS).fit(mouths[:4])
    alone, together = features.transform(mouths[4:5]), features.transform(mouths[4:])
    assert np.allclose(alone[0], together[0])


def test_a_change_in_brightness_is_removed(mouths):
    dark = mouths // 2
    features = VideoFeatures(SETTINGS).fit(dark)
    assert np.allclose(features.transform(dark), features.transform(dark + 50), atol=1e-2)
