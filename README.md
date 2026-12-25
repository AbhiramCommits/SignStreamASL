# SignStreamASL

SignStreamASL recognizes isolated American Sign Language signs from hand and body landmarks. It covers
landmark extraction with MediaPipe, data cleaning, training, evaluation per signer, decoding of longer
videos, and a FastAPI service running on ONNX Runtime.

On real videos of 98 signs, by people it was not trained on, it names the right sign 82% of the time.

Environment: Apple M3 (8 cores, 16 GB), CPU only, Python 3.11.

## How it works

```text
video -> MediaPipe -> 61 landmarks per frame -> center and scale by shoulders -> 48-frame window
      -> transformer (4 layers, 0.58 M parameters) -> smoothing, threshold, merging -> timed signs
```

## Results on real signing

[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) contains webcam videos by deaf
and hard of hearing signers. I used the 98 signs of the WLASL-100 word list that it covers: 1,468 clips from
32 people for training, 376 from 5 for validation and 1,240 from 11 for the test. No person is in two sets.

| model | top-1 | range over 3 seeds | top-5 |
|---|---:|---:|---:|
| Transformer | **0.823** | 0.815-0.840 | 0.948 |
| BiGRU | 0.809 | 0.802-0.818 | 0.943 |
| Linear probe | 0.535 | one run | 0.785 |

Guessing gives 0.01. The transformer and the BiGRU are too close to rank.

- **It depends on the person.** Over the 11 test signers, the transformer's top-1 runs from 0.70 to 0.96.
  Resampling the signers gives a 95% interval of 0.78 to 0.86 for the average.
- **More labels would probably help.** With 157, 388, 749 and 1,468 training clips, top-1 is 0.35, 0.61,
  0.75 and 0.82 (3 seeds each, same budget of training steps).

All figures: [results/asl_citizen.json](results/asl_citizen.json).

## Results on generated data

These clips are **simulated**: a generator makes 60 "signs" that only share names with real ones. They test the
pipeline, not ASL. The model that the service and the CI check use is trained on them.

| unseen generated signers | top-1 | top-5 |
|---|---:|---:|
| Transformer | 0.754 | 0.962 |
| BiGRU | 0.747 | 0.953 |
| Linear probe | 0.500 | 0.726 |

- One training run each. The only left-handed test signer gets 0.475, the other two 0.88 and 0.89.
- In generated sentences, a model trained on single signs finds 28% of the signs at the default threshold.
- The label audit finds 69 of 76 planted wrong labels and also flags 77 correct ones.

## Speed on real video

One 1080p ASL video from the CDC (public domain), 900 frames, one frame at a time:

| step | median ms | p95 ms |
|---|---:|---:|
| read a frame | 1.7 | 1.8 |
| MediaPipe landmarks | 24.0 | 29.5 |
| normalize (every 8th frame) | 0.2 | 0.3 |
| model, ONNX (every 8th frame) | 0.7 | 0.9 |
| **whole frame** | 25.8 | 31.9 |

That is **38 frames per second** from file to decoded output, and almost all of the time is
MediaPipe. This measures speed only.

## What is checked

- The ONNX model gives the same top answer as PyTorch on all 500 clips compared.
- CI runs lint and the tests, then rebuilds the data and fails if accuracy or the gap between signers
  gets worse on 300 fixed clips. Those clips come from two signers used for nothing else.
- The real-data study checks that no signer is in two sets. CI tests its code, but has no access to the videos.
- Not checked: a live webcam, longer real videos, and several users at once.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,capture]"

make all                                          # data, training, evaluation, ONNX, benchmarks, tests
signstream bench --video clip.mp4                 # time every step on your own video
SIGNSTREAM_BACKEND=onnx signstream serve --port 8000
```

Or `docker compose up --build`. The service has `/predict`, `/predict/batch`, `/predict/video`,
`/health` and `/metrics`; example requests are in
[artifacts/reports/api_examples](artifacts/reports/api_examples).

To repeat the real-data study, accept the ASL Citizen licence and download the dataset. Put `train.csv`,
`val.csv`, `test.csv` and `videos/` in `~/.cache/asl-citizen`, then run:

```bash
python -m signstream.asl_study extract            # landmarks
python -m signstream.asl_study build
python -m signstream.asl_study train              # writes results/asl_citizen.json
```

The licence is for non-commercial research and does not allow sharing the videos or landmarks, so neither is
in this repository, and no model trained on them is either.

## Limitations

- The service still runs the model trained on generated data, so it cannot recognize real ASL.
- 98 common signs, one at a time: no sentences, grammar, facial expressions or translation.
- The left-handed gap was only measured on generated signers. ASL Citizen's test signers were not split by hand.

## What I learned

- Generated data can test a pipeline but not whether it recognizes ASL. The real test needed other people's
  signing, and the average hides a gap of 26 points between signers.
- Augmentation has to change every epoch. The first training loop repeated the same changes each time.
- MediaPipe scales x and y by the frame's width and height, so the same body gets another shape in another
  video format. I now scale both by the width.
- Timing only the model gave "6,639 FPS". Timing every step gave 38, because landmark extraction
  takes most of the time.

## License

MIT, see [LICENSE](LICENSE). To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).
