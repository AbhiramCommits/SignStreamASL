# Evaluation: bigru on `random`

## Headline

| Metric | Value |
|---|---:|
| Test clips | 613 |
| Top-1 accuracy | 0.894 |
| Top-5 accuracy | 0.995 |
| Macro F1 | 0.888 |
| Micro F1 | 0.894 |
| ECE (10 bins) | 0.165 |
| Fairness gap (best - worst signer top-1) | 0.210 |
| HIGH - LOW capture-quality top-1 gap | -0.011 |
| Handedness top-1 gap | 0.112 |

## Per-Signer Fairness

| Signer | Quality | Handedness | N | Top-1 | Top-5 | Abstain | Mean confidence |
|---|---|---|---:|---:|---:|---:|---:|
| S01 | HIGH | right-dominant | 45 | 0.933 | 0.978 | 0.244 | 0.726 |
| S02 | HIGH | right-dominant | 48 | 0.875 | 0.979 | 0.167 | 0.749 |
| S03 | HIGH | right-dominant | 50 | 0.920 | 1.000 | 0.240 | 0.764 |
| S04 | HIGH | left-dominant | 48 | 0.771 | 0.979 | 0.458 | 0.609 |
| S05 | HIGH | right-dominant | 53 | 0.962 | 1.000 | 0.170 | 0.763 |
| S06 | HIGH | right-dominant | 51 | 0.941 | 1.000 | 0.255 | 0.733 |
| S07 | HIGH | right-dominant | 58 | 0.897 | 1.000 | 0.155 | 0.785 |
| S08 | HIGH | right-dominant | 50 | 0.780 | 1.000 | 0.240 | 0.743 |
| S09 | HIGH | right-dominant | 55 | 0.927 | 1.000 | 0.127 | 0.787 |
| S12 | LOW | right-dominant | 52 | 0.904 | 1.000 | 0.154 | 0.763 |
| S13 | HIGH | left-dominant | 52 | 0.827 | 1.000 | 0.596 | 0.574 |
| S14 | HIGH | right-dominant | 51 | 0.980 | 1.000 | 0.235 | 0.753 |

## Capture-Quality Tiers

| Tier | Signers | N | Top-1 |
|---|---|---:|---:|
| HIGH | S01, S02, S03, S04, S05, S06, S07, S08, S09, S13, S14 | 561 | 0.893 |
| LOW | S12 | 52 | 0.904 |

## Calibration

| Confidence bin | Count | Avg confidence | Accuracy | Gap |
|---|---:|---:|---:|---:|
| 0.0-0.1 | 0 | 0.000 | 0.000 | 0.000 |
| 0.1-0.2 | 0 | 0.000 | 0.000 | 0.000 |
| 0.2-0.3 | 2 | 0.279 | 0.000 | 0.279 |
| 0.3-0.4 | 26 | 0.360 | 0.577 | 0.217 |
| 0.4-0.5 | 65 | 0.459 | 0.769 | 0.310 |
| 0.5-0.6 | 61 | 0.545 | 0.705 | 0.160 |
| 0.6-0.7 | 66 | 0.653 | 0.848 | 0.195 |
| 0.7-0.8 | 117 | 0.754 | 0.949 | 0.195 |
| 0.8-0.9 | 168 | 0.850 | 0.982 | 0.132 |
| 0.9-1.0 | 108 | 0.932 | 1.000 | 0.068 |

## Top-20 Confused Gloss Pairs

| True | Predicted | Count |
|---|---|---:|
| HOME | FAMILY | 5 |
| LATER | GO | 5 |
| LEARN | THANK-YOU | 3 |
| YES | NAME | 3 |
| TALK | MOTHER | 3 |
| WHERE | NAME | 3 |
| THANK-YOU | LEARN | 2 |
| FINISH | STOP | 2 |
| GO | NEED | 2 |
| COME | AGAIN | 2 |
| NEED | ANGRY | 2 |
| MOTHER | TALK | 2 |
| WRITE | GOOD | 2 |
| WRITE | MORNING | 2 |
| SAD | ANGRY | 2 |
| SMALL | SORRY | 2 |
| LATER | NEED | 2 |
| EVENING | PLAY | 2 |
| HELP | PLEASE | 1 |
| SORRY | SMALL | 1 |

## Per-Class Metrics

| Gloss | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| HELLO | 1.000 | 1.000 | 1.000 | 11 |
| THANK-YOU | 0.750 | 0.818 | 0.783 | 11 |
| HELP | 0.900 | 0.900 | 0.900 | 10 |
| WATER | 1.000 | 1.000 | 1.000 | 10 |
| NAME | 0.625 | 1.000 | 0.769 | 10 |
| LEARN | 0.800 | 0.727 | 0.762 | 11 |
| YES | 0.875 | 0.700 | 0.778 | 10 |
| NO | 1.000 | 1.000 | 1.000 | 11 |
| PLEASE | 0.917 | 1.000 | 0.957 | 11 |
| SORRY | 0.818 | 0.900 | 0.857 | 10 |
| MORE | 0.909 | 1.000 | 0.952 | 10 |
| FINISH | 1.000 | 0.800 | 0.889 | 10 |
| EAT | 1.000 | 1.000 | 1.000 | 10 |
| DRINK | 1.000 | 0.900 | 0.947 | 10 |
| GO | 0.583 | 0.700 | 0.636 | 10 |
| COME | 0.889 | 0.800 | 0.842 | 10 |
| WANT | 1.000 | 1.000 | 1.000 | 10 |
| NEED | 0.571 | 0.800 | 0.667 | 10 |
| FRIEND | 1.000 | 0.900 | 0.947 | 10 |
| FAMILY | 0.643 | 1.000 | 0.783 | 9 |
| MOTHER | 0.750 | 0.818 | 0.783 | 11 |
| FATHER | 1.000 | 1.000 | 1.000 | 11 |
| BROTHER | 0.889 | 0.889 | 0.889 | 9 |
| SISTER | 1.000 | 1.000 | 1.000 | 10 |
| HOME | 0.800 | 0.400 | 0.533 | 10 |
| SCHOOL | 0.900 | 1.000 | 0.947 | 9 |
| WORK | 0.917 | 1.000 | 0.957 | 11 |
| PLAY | 0.818 | 0.900 | 0.857 | 10 |
| READ | 1.000 | 1.000 | 1.000 | 11 |
| WRITE | 1.000 | 0.600 | 0.750 | 10 |
| TALK | 0.778 | 0.700 | 0.737 | 10 |
| SEE | 1.000 | 1.000 | 1.000 | 11 |
| LOOK | 1.000 | 1.000 | 1.000 | 11 |
| WAIT | 1.000 | 0.800 | 0.889 | 10 |
| STOP | 0.846 | 1.000 | 0.917 | 11 |
| AGAIN | 0.818 | 0.900 | 0.857 | 10 |
| UNDERSTAND | 0.909 | 1.000 | 0.952 | 10 |
| KNOW | 1.000 | 1.000 | 1.000 | 11 |
| THINK | 1.000 | 1.000 | 1.000 | 10 |
| FEEL | 1.000 | 1.000 | 1.000 | 11 |
| HAPPY | 1.000 | 0.900 | 0.947 | 10 |
| SAD | 0.857 | 0.667 | 0.750 | 9 |
| ANGRY | 0.692 | 0.900 | 0.783 | 10 |
| LOVE | 1.000 | 1.000 | 1.000 | 10 |
| LIKE | 1.000 | 1.000 | 1.000 | 10 |
| GOOD | 0.800 | 0.889 | 0.842 | 9 |
| BAD | 1.000 | 1.000 | 1.000 | 9 |
| BIG | 0.909 | 0.909 | 0.909 | 11 |
| SMALL | 0.900 | 0.818 | 0.857 | 11 |
| HOT | 1.000 | 1.000 | 1.000 | 10 |
| COLD | 0.889 | 0.800 | 0.842 | 10 |
| DAY | 0.917 | 1.000 | 0.957 | 11 |
| NIGHT | 1.000 | 1.000 | 1.000 | 10 |
| TIME | 0.917 | 1.000 | 0.957 | 11 |
| NOW | 1.000 | 1.000 | 1.000 | 10 |
| LATER | 0.667 | 0.222 | 0.333 | 9 |
| MORNING | 0.833 | 1.000 | 0.909 | 10 |
| EVENING | 1.000 | 0.818 | 0.900 | 11 |
| WHERE | 1.000 | 0.600 | 0.750 | 10 |
| WHO | 1.000 | 1.000 | 1.000 | 11 |
