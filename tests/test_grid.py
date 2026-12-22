import numpy as np
import pytest

from av_letters import grid

ALIGN = """0 10000 sil
10000 15000 bin
15000 20000 blue
20000 23000 at
23000 28000 f
28000 34000 two
34000 40000 now
40000 74500 sil
"""


def test_label_comes_from_the_clip_name():
    assert grid.LETTERS[grid.letter_label("bbaf2n")] == "f"
    assert len(grid.LETTERS) == 25


@pytest.mark.parametrize("name", ["bbaw2n", "readme", "bbaf2"])
def test_other_names_are_rejected(name):
    with pytest.raises(ValueError):
        grid.letter_label(name)


def test_letter_times_are_in_seconds():
    assert grid.letter_times(ALIGN, "bbaf2n") == pytest.approx((23000 / 25000, 28000 / 25000))


def test_timings_for_another_clip_are_rejected():
    with pytest.raises(ValueError):
        grid.letter_times(ALIGN, "bbag2n")


def test_misfiled_timing_folder_is_found_by_clip_names():
    folders = {"s5": {"a", "b"}, "s6": {"c", "d"}}
    assert grid.best_folder({"c", "d"}, folders) == "s6"
    with pytest.raises(ValueError):
        grid.best_folder({"x", "y"}, folders)


def test_window_is_centred_and_stays_inside_the_clip():
    assert grid.window_start(1.0, 1.4, window=20, total=75) == 20  # centre is frame 30
    assert grid.window_start(0.0, 0.1, window=20, total=75) == 0
    assert grid.window_start(2.9, 3.0, window=20, total=75) == 55


def test_crop_takes_the_box_from_every_frame():
    frames = [np.zeros((100, 200), np.uint8) for _ in range(3)]
    for frame in frames:
        frame[40:60, 80:120] = 255
    crops = grid.crop_mouths(frames, (80, 40, 40, 20))
    assert crops.shape == (3, grid.CROP_SIZE[1], grid.CROP_SIZE[0])
    assert crops.min() == 255
