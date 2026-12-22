"""Download GRID and cut out the letters. Run once; it can be stopped and restarted.

Talkers are done one at a time: download the videos, save the audio and mouth
crops around each letter, then delete the download. Pass --keep-downloads to
keep it. About 10 GB is downloaded in total.
"""

import argparse
import io
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from av_letters import grid
from av_letters.config import DEFAULT_CONFIG, load_config
from av_letters.dataset import make_babble
from av_letters.plots import plot_mouths

URL = "https://zenodo.org/records/3625687/files/{}?download=1"
BABBLE_SECONDS = 120


def download(name: str, folder: Path) -> Path:
    """Fetch one file, unless it is already there."""
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}")
        # Written under a temporary name, so a stopped download is never
        # mistaken for a finished one.
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(URL.format(name), timeout=120) as response, open(partial, "wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
        partial.replace(path)
    return path


def read_alignments(path: Path) -> dict[str, dict[str, str]]:
    """{folder: {clip: text of its .align file}}"""
    folders: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.suffix == ".align" and "__MACOSX" not in name:
                text = archive.read(name).decode("utf-8")
                folders.setdefault(member.parent.name, {})[member.stem] = text
    return folders


def cut_letter(path: Path, align_text: str, window: int, box=None):
    """(audio, mouth crops, mouth box) around the letter in one clip.

    The box is None if no face was found and none was given.
    """
    start, end = grid.letter_times(align_text, path.stem)
    frames = grid.read_frames(path)
    if len(frames) < window:
        raise ValueError("the video is too short")
    first = grid.window_start(start, end, window, len(frames))
    sound = grid.read_audio(path)[first * grid.SAMPLES_PER_FRAME :][: window * grid.SAMPLES_PER_FRAME]
    if len(sound) < window * grid.SAMPLES_PER_FRAME:
        raise ValueError("the audio is too short")
    box = box or grid.mouth_box(frames)
    mouths = None if box is None else grid.crop_mouths(frames[first : first + window], box)
    return sound, mouths, box


def prepare_talker(talker: int, archive: Path, alignments: dict, window: int, out: Path) -> None:
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        videos = {p.stem: p for p in Path(folder).rglob("*.mpg") if "__MACOSX" not in p.parts}
        videos = {clip: p for clip, p in sorted(videos.items()) if grid.CLIP_NAME.match(clip)}
        if not videos:
            raise SystemExit(f"No .mpg videos found in {archive.name}")
        source = grid.best_folder(set(videos), {k: set(v) for k, v in alignments.items()})

        def work(clip, box=None):
            try:
                return cut_letter(videos[clip], alignments[source][clip], window, box)
            except (KeyError, ValueError, subprocess.CalledProcessError) as error:
                return str(error)  # a few GRID files are damaged: skip and count them

        with ThreadPoolExecutor() as pool:
            results = dict(zip(videos, pool.map(work, videos)))

        skipped = {clip: r for clip, r in results.items() if isinstance(r, str)}
        results = {clip: r for clip, r in results.items() if clip not in skipped}
        boxes = [r[2] for r in results.values() if r[2] is not None]
        if not boxes:
            raise SystemExit(f"No faces found for talker {talker}")
        # Where no face was found, use this talker's usual mouth position.
        usual = tuple(int(v) for v in np.median(boxes, axis=0))
        missed = [clip for clip, r in results.items() if r[2] is None]
        for clip in missed:
            results[clip] = work(clip, usual)

    clips = list(results)
    np.savez(
        out,
        audio=np.stack([results[c][0] for c in clips]),
        mouths=np.stack([results[c][1] for c in clips]),
        labels=np.array([grid.letter_label(c) for c in clips]),
        clips=np.array(clips),
    )
    print(f"Talker {talker}: {len(clips)} letters, {len(skipped)} skipped, {len(missed)} without a detected face")


def joined_speech(archive: zipfile.ZipFile, talker: int, seconds: float) -> np.ndarray:
    """At least ``seconds`` of one talker's speech, joined end to end, at 16 kHz."""
    names = sorted(
        n for n in archive.namelist()
        if n.endswith(".wav") and "__MACOSX" not in n and PurePosixPath(n).parent.name == f"s{talker}"
    )
    pieces, total = [], 0
    for name in names:
        rate, speech = wavfile.read(io.BytesIO(archive.read(name)))
        piece = resample_poly(speech.astype(np.float64), grid.SAMPLE_RATE, rate)
        pieces.append(piece)
        total += len(piece)
        if total >= seconds * grid.SAMPLE_RATE:
            return np.concatenate(pieces)
    raise SystemExit(f"Not enough audio for talker {talker}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--keep-downloads", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    downloads, prepared = config["paths"]["data"] / "downloads", config["paths"]["data"] / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)

    def finished(path: Path) -> None:
        if not args.keep_downloads:
            path.unlink()

    talkers = [t for group in ("train", "val", "tune", "test") for t in config["talkers"][group]]
    alignments = read_alignments(download("alignments.zip", downloads))
    for talker in talkers:
        out = prepared / f"s{talker}.npz"
        if not out.exists():
            archive = download(f"s{talker}.zip", downloads)
            prepare_talker(talker, archive, alignments, config["window_frames"], out)
            finished(archive)

    groups = [g for g in ("babble_dev", "babble_test") if not (prepared / f"{g}.npy").exists()]
    if groups:
        archive = download("audio_25k.zip", downloads)
        with zipfile.ZipFile(archive) as z:
            for i, group in enumerate(groups):
                # A little extra speech, so each talker starts at a random point.
                speech = [joined_speech(z, t, BABBLE_SECONDS * 1.2) for t in config["talkers"][group]]
                babble = make_babble(speech, BABBLE_SECONDS, np.random.default_rng(i))
                np.save(prepared / f"{group}.npy", babble)
        finished(archive)

    rows = {}
    for talker in talkers:
        with np.load(prepared / f"s{talker}.npz") as f:
            rows[f"talker {talker}"] = f["mouths"][0]
    figure = config["paths"]["results"] / "mouth_crops.png"
    plot_mouths(rows, figure)
    print(f"Ready. Check that {figure} shows mouths before training.")


if __name__ == "__main__":
    main()
