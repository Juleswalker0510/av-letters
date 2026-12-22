import numpy as np
import pytest

from av_letters.audio import add_deltas, add_noise, audio_features, mel_filterbank, mix_at_snr, speech_power
from av_letters.dataset import make_babble

SETTINGS = {"frame_ms": 25, "shift_ms": 15, "channels": 20, "ceps": 13, "deltas": 0}


@pytest.fixture
def speech():
    return np.random.default_rng(0).normal(0, 0.1, (4, 12800)).astype(np.float32)


def test_feature_shape_and_range(speech):
    x = audio_features(speech, SETTINGS)
    assert x.shape == (4, 1, 13, 52)  # 1 + (12800 - 400) // 240 frames
    assert np.abs(x).max() == pytest.approx(1)


def test_features_ignore_loudness_for_all_but_the_energy_term(speech):
    quiet, loud = audio_features(speech, SETTINGS), audio_features(speech * 3, SETTINGS)
    assert np.allclose(quiet[:, :, 1:], loud[:, :, 1:], atol=1e-3)


def test_a_tone_excites_the_matching_mel_channel():
    bank = mel_filterbank(512, 20)
    assert bank.shape == (20, 257)
    assert bank.max(axis=1) == pytest.approx(np.ones(20))
    peaks = bank.argmax(axis=1)
    assert (np.diff(peaks) > 0).all()


def test_deltas_measure_change():
    ramp = np.arange(5.0).reshape(1, 5, 1)
    x = add_deltas(ramp, 1)
    assert x.shape == (1, 2, 1, 5)
    assert x[0, 1, 0].tolist() == [1, 2, 2, 2, 1]


def test_mixing_gives_the_requested_snr(speech):
    noise = np.random.default_rng(1).normal(size=12800)
    added = mix_at_snr(speech[0], noise, 5) - speech[0]
    measured = 10 * np.log10(speech_power(speech[0]) / np.mean(added**2))
    assert measured == pytest.approx(5, abs=0.01)


def test_silence_does_not_count_towards_speech_power():
    word = np.random.default_rng(0).normal(size=4000)
    padded = np.concatenate([np.zeros(4000), word, np.zeros(4000)])
    assert speech_power(padded) == pytest.approx(speech_power(word))


def test_noise_is_repeatable_and_clean_is_untouched(speech):
    noise = np.random.default_rng(1).normal(size=50000)
    assert np.array_equal(add_noise(speech, noise, (0, 20), 3), add_noise(speech, noise, (0, 20), 3))
    assert not np.array_equal(add_noise(speech, noise, 0, 3), add_noise(speech, noise, 0, 4))
    assert add_noise(speech, noise, "clean", 3) is speech


def test_babble_gives_every_talker_equal_power():
    rng = np.random.default_rng(0)
    loud, quiet = rng.normal(size=32000) * 100, rng.normal(size=32000)
    babble = make_babble([loud, quiet], 1.0, rng)
    assert len(babble) == 16000
    assert np.abs(babble).max() == pytest.approx(1)
    assert abs(np.corrcoef(babble, loud[:16000])[0, 1]) < 0.9  # not just the loud talker
