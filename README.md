# SignStreamASL

SignStreamASL recognizes isolated American Sign Language signs from hand and body landmarks. It covers
landmark extraction with MediaPipe, data cleaning, training, evaluation per signer, decoding of longer
videos, and a FastAPI service running on ONNX Runtime.

**The accuracy results are on generated landmark sequences, not real signing.** The generator makes 60
made-up "signs" named after real ones, so the trained model cannot recognize real ASL.

Results: Apple M3 (8 cores, 16 GB), CPU only, Python 3.11.

## How it works

```text
video -> MediaPipe -> 61 landmarks per frame -> center and scale by shoulders -> 48-frame window
      -> transformer (4 layers, 0.58 M parameters) -> smoothing, threshold, merging -> timed signs
```

The generated set has 60 signs, 14 signers and 6 takes each (5,040 clips), with planted duplicates, wrong
labels, short clips and tracking failures. Cleaning keeps 4,718 clips.

## Results on generated data

| test set | model | top-1 | top-5 | macro F1 |
|---|---|---:|---:|---:|
| random clips | Transformer | 0.860 | 0.997 | 0.854 |
| random clips | BiGRU | 0.894 | 0.995 | 0.888 |
| random clips | Linear probe | 0.840 | 0.980 | 0.837 |
| unseen signers | Transformer | 0.754 | 0.962 | 0.748 |
| unseen signers | BiGRU | 0.747 | 0.953 | 0.746 |
| unseen signers | Linear probe | 0.500 | 0.726 | 0.521 |

Each row is one training run (seed 7). On unseen signers, three more transformer seeds score 0.79 to 0.85,
so the gap between the transformer and the BiGRU is within run-to-run variation.

**Per unseen signer (transformer):**

| signer | main hand | noisy capture | top-1 | clips below the 0.6 threshold |
|---|---|---|---:|---:|
| S12 | right | yes | 0.894 | 15% |
| S13 | left | no | 0.475 | 56% |
| S14 | right | no | 0.875 | 18% |

The left-handed signer does far worse. Only one of the seven training signers (S04) is left-handed.

**Fewer training labels** (transformer, unseen signers, 3 seeds, same schedule for every row):

| labels used | clips | mean top-1 | range |
|---|---:|---:|---:|
| 5% | 120 | 0.098 | 0.059-0.138 |
| 10% | 239 | 0.107 | 0.043-0.159 |
| 25% | 592 | 0.449 | 0.435-0.472 |
| 50% | 1,181 | 0.666 | 0.645-0.691 |
| 100% | 2,368 | 0.810 | 0.792-0.845 |

**Longer sequences** (150 generated sentences, 908 signs):

| threshold | precision | recall | F1 | windows rejected |
|---:|---:|---:|---:|---:|
| 0.3 | 0.309 | 0.663 | 0.422 | 31% |
| 0.5 | 0.449 | 0.412 | 0.430 | 76% |
| 0.6 | 0.523 | 0.279 | 0.364 | 87% |
| 0.7 | 0.568 | 0.133 | 0.216 | 94% |
| 0.8 | 0.575 | 0.046 | 0.086 | 98% |

A model trained on single signs misses most signs in a sequence at the default threshold of 0.6.

**Finding wrong labels:** the audit flags 146 clips and catches 69 of the 76 planted errors
(precision 0.47, recall 0.91).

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
MediaPipe. This measures speed only: the model was not trained on real signing.

## What is checked

- The ONNX model gives the same top answer as PyTorch on all 500 clips compared.
- CI runs lint and the tests, then rebuilds the data and fails if accuracy or the gap between signers
  gets worse on 300 fixed clips. Those clips come from two signers used for nothing else.
- Not checked: accuracy on real signing, a live webcam, and several users at once.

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

To train on your own videos, extract landmarks with `signstream extract-keypoints --videos-dir DIR --out DIR`
and supply the labels yourself.

## Limitations

- There is no training or evaluation on real ASL yet.
- It handles single signs, not grammar, facial expressions or translation.
- The unseen signers are three generated ones, so the left-handed result rests on one signer.

## What I learned

- Generated data can test a pipeline but not whether it recognizes ASL. I now say that first.
- Timing only the model gave "6,639 FPS". Timing every step gave 38, because landmark
  extraction takes most of the time.
- Running a real video found bugs that generated clips could not: a hand that never appears became NaN,
  and one upload blocked the whole server.
- My first label study trained too briefly, so it measured training time more than labels. With the
  same schedule and three seeds, the curve is much clearer.
- The clips behind a regression check need their own signers, or they say little about new people.

## License

MIT, see [LICENSE](LICENSE). To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).
