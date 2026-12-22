import numpy as np
import pytest

from av_letters import fusion


def log_p(rows):
    return np.log(np.array(rows))


AUDIO = log_p([[0.6, 0.3, 0.1], [0.4, 0.35, 0.25]])
VIDEO = log_p([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])


def test_alpha_moves_between_the_two_streams():
    assert np.array_equal(fusion.fuse(AUDIO, VIDEO, 1.0), AUDIO)
    assert np.array_equal(fusion.fuse(AUDIO, VIDEO, 0.0), VIDEO)


def test_fusion_can_be_right_when_the_streams_disagree():
    assert fusion.fuse(AUDIO, VIDEO, 0.5).argmax(axis=1).tolist() == [1, 2]


def test_entropy_runs_from_certain_to_no_idea():
    h = fusion.entropy(log_p([[1 - 2e-9, 1e-9, 1e-9], [1 / 3, 1 / 3, 1 / 3]]))
    assert h == pytest.approx([0, 1], abs=1e-6)


def test_adaptive_alpha_trusts_uncertain_audio_less():
    sure, unsure = fusion.adaptive_alpha(log_p([[0.98, 0.01, 0.01], [0.4, 0.3, 0.3]]), a=2, b=4)
    assert sure > unsure


def test_tuning_picks_the_stream_that_works():
    labels = VIDEO.argmax(axis=1)
    alpha = fusion.tune_fixed({"clean": AUDIO}, VIDEO, labels)
    a, b = fusion.tune_adaptive({"clean": AUDIO}, VIDEO, labels)
    assert fusion.accuracy(fusion.fuse(AUDIO, VIDEO, alpha), labels) == 1
    assert fusion.accuracy(fusion.fuse(AUDIO, VIDEO, fusion.adaptive_alpha(AUDIO, a, b)), labels) == 1
