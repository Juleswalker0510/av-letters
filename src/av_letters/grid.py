"""Read the GRID corpus: clip names, word timings, audio and mouth crops.

Each GRID clip is a six-word sentence such as "bin blue at F two now". This
project uses only the fourth word, the letter, cut out with a little context.
"""

from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

LETTERS = "abcdefghijklmnopqrstuvxyz"  # GRID leaves out W
SAMPLE_RATE = 16000
FPS = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 640 audio samples for each video frame
ALIGN_RATE = 25000  # .align files count time in 25 kHz samples
CROP_SIZE = (64, 32)  # (width, height) of the saved mouth crops

# Command, colour, preposition, letter, digit, adverb: one character each.
CLIP_NAME = re.compile(r"^[blps][bgrw][abiw]([a-vx-z])[z1-9][anps]$")

# Mouth region as fractions of the face box: left, right, top, bottom.
MOUTH = (0.28, 0.72, 0.70, 1.00)
DETECT_EVERY = 10

_local = threading.local()


def letter_label(clip: str) -> int:
    """Class index of the letter spoken in a clip, read from its name."""
    match = CLIP_NAME.match(clip)
    if not match:
        raise ValueError(f"'{clip}' is not a GRID clip name")
    return LETTERS.index(match.group(1))


def letter_times(align_text: str, clip: str) -> tuple[float, float]:
    """(start, end) of the letter in seconds, from the text of an .align file."""
    rows = [line.split() for line in align_text.splitlines() if line.strip()]
    words = [(int(s), int(e), w) for s, e, w in rows if w not in ("sil", "sp")]
    if len(words) != 6 or words[3][2] != LETTERS[letter_label(clip)]:
        raise ValueError(f"The timings do not match clip '{clip}'")
    return words[3][0] / ALIGN_RATE, words[3][1] / ALIGN_RATE


def best_folder(clips: set[str], folders: dict[str, set[str]]) -> str:
    """The timing folder that shares the most clip names with a talker's videos.

    Some timing folders in the download are filed under the wrong talker. The
    talkers read different sentences, so the clip names show which is right.
    """
    name = max(folders, key=lambda f: len(folders[f] & clips))
    if len(folders[name] & clips) < 0.9 * len(clips):
        raise ValueError("No timing folder matches this talker's videos")
    return name


def window_start(start: float, end: float, window: int, total: int) -> int:
    """First video frame of a window centred on the letter, kept inside the clip."""
    centre = round((start + end) / 2 * FPS)
    return min(max(centre - window // 2, 0), total - window)


def read_audio(path: Path) -> np.ndarray:
    """The video's own soundtrack: mono, 16 kHz, 16-bit.

    GRID also has separate audio files, but their silences were trimmed, so
    they are no longer in sync with the video.
    """
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
    ]  # fmt: skip
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16)


def read_frames(path: Path) -> list[np.ndarray]:
    """All frames of a video, in greyscale."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    return frames


def _face_detector():
    """OpenCV's Haar face detector, one per thread because it is not thread-safe."""
    if not hasattr(_local, "detector"):
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        _local.detector = cv2.CascadeClassifier(str(path))
    return _local.detector


def mouth_box(frames: list[np.ndarray]) -> tuple[int, int, int, int] | None:
    """Mouth region (x, y, width, height) for a whole clip, or None if no face is found.

    The median over several frames ignores the odd bad detection, and one fixed
    box means movement in the crop comes from the mouth, not from the box.
    """
    faces = []
    for frame in frames[::DETECT_EVERY]:
        found = _face_detector().detectMultiScale(
            cv2.equalizeHist(frame), scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(found):
            faces.append(max(found, key=lambda f: f[2] * f[3]))
    if not faces:
        return None
    x, y, w, h = np.median(np.array(faces), axis=0)
    left, right, top, bottom = MOUTH
    height, width = frames[0].shape
    x0, x1 = max(0, round(x + left * w)), min(width, round(x + right * w))
    y0, y1 = max(0, round(y + top * h)), min(height, round(y + bottom * h))
    return x0, y0, x1 - x0, y1 - y0


def crop_mouths(frames: list[np.ndarray], box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return np.stack(
        [cv2.resize(f[y : y + h, x : x + w], CROP_SIZE, interpolation=cv2.INTER_AREA) for f in frames]
    )
