# Audio-Visual Letter Recognition

Recognises spoken letters in noise by combining what a person says with how their lips move.

**In loud background chatter (-5 dB), adding lip-reading doubled accuracy from 21% to 42% on people the system had never seen or heard.**

<!-- results:start -->
| System | clean | 20 dB | 10 dB | 5 dB | 0 dB | -5 dB | -10 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Audio, trained on clean speech | 81.8 | 71.0 | 47.8 | 33.0 | 20.9 | 12.0 | 7.1 |
| Audio, trained with noise | 81.9 | 79.9 | 70.2 | 58.0 | 39.8 | 21.0 | 9.6 |
| Video | 33.1 | 33.1 | 33.1 | 33.1 | 33.1 | 33.1 | 33.1 |
| Audio + video, equal weights | **84.9** | **83.6** | **76.8** | **68.2** | **54.9** | 41.0 | 31.2 |
| Audio + video, fixed weight | 83.7 | 82.6 | 75.7 | 67.1 | 54.2 | **42.0** | **33.2** |
| Audio + video, adaptive weight | 84.1 | 82.9 | 76.0 | 67.3 | 54.1 | **42.0** | **33.2** |
<!-- results:end -->

*Percentage of letters recognised for four people the models never saw or heard in training, averaged over three training runs. Lower dB means louder noise. Guessing at random scores 4%.*

![Accuracy as noise increases](results/noise_curves.png)

## What it does

B and D sound alike in a noisy room but look different on the lips. This project trains one network on sound and another on mouth movements, then combines their predictions. It measures how each copes as background chatter gets louder, and how much lip-reading adds. The audio features, visual features and fusion rules are written from scratch, and the networks are built in PyTorch.

## Approach

- **Data:** 25 spoken letters (GRID leaves out W) cut from sentences in the public GRID corpus, with 0.8 seconds around each letter.
- **Audio:** 13 MFCCs per frame, a compact description of the sound's spectrum.
- **Video:** find the face, crop the mouth, and keep the six lowest-frequency 2D DCT coefficients with their rates of change. These describe the mouth's shape and movement.
- **Classifier:** the same small CNN for both streams, so differences come from the inputs.
- **Noise:** babble made by mixing six talkers. The test babble uses different talkers from the training babble.
- **Fusion:** each letter's score is a weighted sum of the two models' log-probabilities.

| Fusion rule | Weight on audio |
|---|---|
| Equal | Always 0.5 |
| Fixed | One value for all noise levels |
| Adaptive | Lower when the audio model is unsure |

**Keeping the test fair:** talkers are split into separate groups for training, choosing the best epoch and features, tuning the fusion, and testing. The fusion never sees the noise level, because a real system wouldn't know it.

## Results

![Which letters are confused at 0 dB](results/confusions_0dB.png)

**What I learned**

- **Lip-reading helps most when the audio is worst.** It added 2 points on clean speech, 14 at 0 dB and 21 at -5 dB. At -10 dB the audio was so poor that the combined system only matched video alone (33%).
- **Training with noise and adding video solve different problems.** At 10 dB, noise training gained 22 points and video 5.5. At -5 dB, noise training gained 9 and video 21. Noise training cost nothing on clean speech.
- **Tuning the fusion wasn't worth it.** Equal weights did about as well as the tuned and adaptive rules. The people used for tuning were easier to lip-read than the test talkers (45% vs 33%), so the tuned weights didn't fully carry over.
- **The two streams make different mistakes.** In noise, the audio model rarely recognises B and mixes up M and N. Video is much better on B and M, but can't separate P from B, because only the voice differs.

**Limitations:** there are only four test talkers, and results vary between people. The noise is simulated babble added to studio recordings, and the letters come from fixed-format sentences.

## How to run it

Written for Python 3.12. A GPU is recommended for training. The data download is about 10 GB, but each file is deleted once it has been processed.

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
```

For GPU training, first install PyTorch with the command for your system from [pytorch.org](https://pytorch.org/get-started/locally/). Then:

```bash
pip install -r requirements.txt
pip install -e .

python scripts/prepare_data.py      # download GRID and cut out the letters
python scripts/train.py             # three models, three runs each
python scripts/evaluate.py          # test accuracy, plots and the table above
```

Run the tests with `pytest`. All settings are in `configs/default.yaml`. Random seeds are fixed, though GPU training can still vary slightly between runs.

## Project structure

```
├── configs/default.yaml     # every setting, including who is in each group
├── scripts/                 # prepare_data, train, evaluate
├── src/av_letters/
│   ├── grid.py              # read GRID: names, timings, audio, mouth crops
│   ├── dataset.py           # load examples, make babble
│   ├── audio.py             # MFCCs and noise mixing
│   ├── video.py             # DCT and pixel features
│   ├── model.py             # the CNN
│   ├── training.py          # training loop
│   ├── fusion.py            # combining the two models
│   ├── pipeline.py          # steps shared by the scripts and notebooks
│   └── plots.py
├── notebooks/               # experiments on the validation and tuning talkers
├── results/                 # generated scores and plots
└── tests/
```

## Credits

- **Data:** [The GRID audio-visual speech corpus](https://zenodo.org/records/3625687) (Cooke, Barker, Cunningham and Shao, 2006), licensed CC BY 4.0. Mouth crops shown here are adapted from it. The recordings are downloaded by a script and not included.
- **Libraries:** PyTorch, OpenCV, NumPy, SciPy, pandas, Matplotlib, FFmpeg.

This project began as university coursework and was rewritten for a public dataset. The code is under the MIT licence.
