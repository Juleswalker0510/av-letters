"""Train the audio and video models. Finished models are kept, so it can be restarted."""

import argparse

import pandas as pd

from av_letters.config import DEFAULT_CONFIG, load_config
from av_letters.pipeline import train_all
from av_letters.training import DEVICE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--retrain", action="store_true", help="replace the saved models")
    args = parser.parse_args()
    config = load_config(args.config)

    print(f"Training on {DEVICE}")
    if args.retrain:
        for path in config["paths"]["models"].glob("*.pt"):
            path.unlink()
    log = train_all(config)
    if log:
        path = config["paths"]["results"] / "training_log.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        # Add to the log when restarting, start again when retraining.
        keep = path.exists() and not args.retrain
        pd.DataFrame(log).to_csv(path, mode="a" if keep else "w", header=not keep, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
