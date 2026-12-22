"""Tune the fusion on the tuning talkers, then test every system once on the test talkers.

Writes the scores, the plots and the results table in the README.
"""

import argparse
import json

import numpy as np
import pandas as pd

from av_letters.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from av_letters.dataset import load_examples
from av_letters.fusion import adaptive_alpha, fuse, tune_adaptive, tune_fixed
from av_letters.grid import LETTERS
from av_letters.pipeline import MODELS, predict_group
from av_letters.plots import noise_label, plot_confusions, plot_noise_curves
from av_letters.video import VideoFeatures

README = PROJECT_ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
EQUAL, FIXED, ADAPTIVE = "Audio + video, equal weights", "Audio + video, fixed weight", "Audio + video, adaptive weight"
CONFUSION_SNR = 0


def system_scores(predictions: dict, snr, alpha: float, a: float, b: float) -> dict[str, np.ndarray]:
    """Each system's score for every letter at one noise level."""
    audio, video = predictions["audio_noisy"][snr], predictions["video"]
    return {
        MODELS["audio_clean"]: predictions["audio_clean"][snr],
        MODELS["audio_noisy"]: audio,
        MODELS["video"]: video,
        EQUAL: fuse(audio, video, 0.5),
        FIXED: fuse(audio, video, alpha),
        ADAPTIVE: fuse(audio, video, adaptive_alpha(audio, a, b)),
    }


def to_markdown(mean: pd.DataFrame) -> str:
    """Accuracy in percent, with the best value(s) in each column in bold."""
    percent = (mean * 100).round(1)
    lines = ["| System | " + " | ".join(percent.columns) + " |", "|---|" + "---:|" * len(percent.columns)]
    for system, row in percent.iterrows():
        cells = [f"**{v:.1f}**" if v == percent[c].max() else f"{v:.1f}" for c, v in row.items()]
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(table: str) -> None:
    text = README.read_text(encoding="utf-8")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    README.write_text(f"{before}{START}\n{table}\n{END}{after}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--no-readme", action="store_true", help="leave README.md unchanged")
    args = parser.parse_args()
    config = load_config(args.config)

    video_features = VideoFeatures(config["video"]).fit(load_examples(config, "train").mouths)
    tune, test = load_examples(config, "tune"), load_examples(config, "test")

    rows, weights = [], []
    confusions: dict[str, np.ndarray] = {}
    for seed in config["training"]["seeds"]:
        held_out = predict_group(config, "tune", seed, tune, video_features)
        alpha = tune_fixed(held_out["audio_noisy"], held_out["video"], tune.labels)
        a, b = tune_adaptive(held_out["audio_noisy"], held_out["video"], tune.labels)
        weights.append({"seed": seed, "fixed_alpha": alpha, "adaptive_a": a, "adaptive_b": b})
        print(f"Seed {seed}: fixed alpha = {alpha:.3f}, adaptive a = {a:.2f}, b = {b:.2f}")

        predictions = predict_group(config, "test", seed, test, video_features)
        for snr in config["noise"]["snrs"]:
            for system, scores in system_scores(predictions, snr, alpha, a, b).items():
                guesses = scores.argmax(axis=1)
                for talker in config["talkers"]["test"]:
                    own = test.talkers == talker
                    rows.append(
                        {
                            "system": system,
                            "noise": noise_label(snr),
                            "seed": seed,
                            "talker": talker,
                            "accuracy": (guesses[own] == test.labels[own]).mean(),
                        }
                    )
                if snr == CONFUSION_SNR and system in (MODELS["audio_noisy"], MODELS["video"], ADAPTIVE):
                    counts = confusions.setdefault(system, np.zeros((len(LETTERS), len(LETTERS))))
                    np.add.at(counts, (test.labels, guesses), 1)

    results = pd.DataFrame(rows)
    # Average the four talkers for each seed, then summarise over the seeds.
    by_seed = results.groupby(["system", "noise", "seed"], sort=False)["accuracy"].mean()
    mean = by_seed.groupby(["system", "noise"], sort=False).mean().unstack()
    spread = by_seed.groupby(["system", "noise"], sort=False).std().fillna(0).unstack()
    systems, levels = list(results["system"].unique()), list(results["noise"].unique())
    mean, spread = mean.loc[systems, levels], spread.loc[systems, levels]

    out = config["paths"]["results"]
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "test_accuracy.csv", index=False, float_format="%.4f")
    (out / "fusion_weights.json").write_text(json.dumps(weights, indent=2))
    plot_noise_curves(mean, spread, [MODELS["audio_noisy"], MODELS["video"], ADAPTIVE], out / "noise_curves.png")
    if confusions:
        plot_confusions(confusions, LETTERS, out / "confusions_0dB.png")
    if not args.no_readme:
        update_readme(to_markdown(mean))
    print((mean * 100).round(1).to_string())
    print(f"\nLargest spread between seeds: {spread.to_numpy().max() * 100:.1f} points")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
