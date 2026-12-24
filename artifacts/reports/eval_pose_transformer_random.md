# Evaluation: pose_transformer on `random`

## Headline

| Metric | Value |
|---|---:|
| Test clips | 613 |
| Top-1 accuracy | 0.860 |
| Top-5 accuracy | 0.997 |
| Macro F1 | 0.854 |
| Micro F1 | 0.860 |
| ECE (10 bins) | 0.073 |
| Fairness gap (best - worst signer top-1) | 0.244 |
| HIGH - LOW capture-quality top-1 gap | -0.048 |
| Handedness top-1 gap | 0.167 |

## Per-Signer Fairness

| Signer | Quality | Handedness | N | Top-1 | Top-5 | Abstain | Mean confidence |
|---|---|---|---:|---:|---:|---:|---:|
| S01 | HIGH | right-dominant | 45 | 0.956 | 0.978 | 0.111 | 0.843 |
| S02 | HIGH | right-dominant | 48 | 0.875 | 0.979 | 0.146 | 0.801 |
| S03 | HIGH | right-dominant | 50 | 0.880 | 1.000 | 0.100 | 0.844 |
| S04 | HIGH | left-dominant | 48 | 0.729 | 1.000 | 0.333 | 0.676 |
| S05 | HIGH | right-dominant | 53 | 0.887 | 1.000 | 0.113 | 0.823 |
| S06 | HIGH | right-dominant | 51 | 0.902 | 1.000 | 0.176 | 0.782 |
| S07 | HIGH | right-dominant | 58 | 0.931 | 1.000 | 0.172 | 0.808 |
| S08 | HIGH | right-dominant | 50 | 0.860 | 1.000 | 0.140 | 0.803 |
| S09 | HIGH | right-dominant | 55 | 0.855 | 1.000 | 0.182 | 0.793 |
| S12 | LOW | right-dominant | 52 | 0.904 | 1.000 | 0.077 | 0.843 |
| S13 | HIGH | left-dominant | 52 | 0.712 | 1.000 | 0.327 | 0.674 |
| S14 | HIGH | right-dominant | 51 | 0.824 | 1.000 | 0.196 | 0.797 |

## Capture-Quality Tiers

| Tier | Signers | N | Top-1 |
|---|---|---:|---:|
| HIGH | S01, S02, S03, S04, S05, S06, S07, S08, S09, S13, S14 | 561 | 0.856 |
| LOW | S12 | 52 | 0.904 |

## Calibration

| Confidence bin | Count | Avg confidence | Accuracy | Gap |
|---|---:|---:|---:|---:|
| 0.0-0.1 | 0 | 0.000 | 0.000 | 0.000 |
| 0.1-0.2 | 0 | 0.000 | 0.000 | 0.000 |
| 0.2-0.3 | 1 | 0.265 | 1.000 | 0.735 |
| 0.3-0.4 | 13 | 0.356 | 0.385 | 0.028 |
| 0.4-0.5 | 37 | 0.460 | 0.486 | 0.027 |
| 0.5-0.6 | 55 | 0.549 | 0.527 | 0.022 |
| 0.6-0.7 | 65 | 0.651 | 0.831 | 0.180 |
| 0.7-0.8 | 88 | 0.749 | 0.875 | 0.126 |
| 0.8-0.9 | 117 | 0.855 | 0.932 | 0.077 |
| 0.9-1.0 | 237 | 0.947 | 0.987 | 0.040 |

## Top-20 Confused Gloss Pairs

| True | Predicted | Count |
|---|---|---:|
| TALK | MOTHER | 8 |
| WRITE | MORNING | 7 |
| MORE | WAIT | 5 |
| HOME | FAMILY | 5 |
| ANGRY | NEED | 5 |
| THANK-YOU | LEARN | 4 |
| COME | AGAIN | 4 |
| NEED | ANGRY | 4 |
| FINISH | MOTHER | 3 |
| GO | LATER | 3 |
| FAMILY | HOME | 3 |
| AGAIN | COME | 3 |
| PLEASE | HAPPY | 2 |
| FINISH | STOP | 2 |
| MOTHER | TALK | 2 |
| WORK | WAIT | 2 |
| SAD | NEED | 2 |
| LATER | GO | 2 |
| THANK-YOU | WHO | 1 |
| NAME | YES | 1 |

## Per-Class Metrics

| Gloss | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| HELLO | 1.000 | 1.000 | 1.000 | 11 |
| THANK-YOU | 0.857 | 0.545 | 0.667 | 11 |
| HELP | 1.000 | 1.000 | 1.000 | 10 |
| WATER | 1.000 | 1.000 | 1.000 | 10 |
| NAME | 0.889 | 0.800 | 0.842 | 10 |
| LEARN | 0.714 | 0.909 | 0.800 | 11 |
| YES | 0.833 | 1.000 | 0.909 | 10 |
| NO | 1.000 | 1.000 | 1.000 | 11 |
| PLEASE | 0.900 | 0.818 | 0.857 | 11 |
| SORRY | 0.900 | 0.900 | 0.900 | 10 |
| MORE | 1.000 | 0.500 | 0.667 | 10 |
| FINISH | 1.000 | 0.500 | 0.667 | 10 |
| EAT | 1.000 | 1.000 | 1.000 | 10 |
| DRINK | 1.000 | 1.000 | 1.000 | 10 |
| GO | 0.778 | 0.700 | 0.737 | 10 |
| COME | 0.667 | 0.600 | 0.632 | 10 |
| WANT | 1.000 | 1.000 | 1.000 | 10 |
| NEED | 0.462 | 0.600 | 0.522 | 10 |
| FRIEND | 0.900 | 0.900 | 0.900 | 10 |
| FAMILY | 0.545 | 0.667 | 0.600 | 9 |
| MOTHER | 0.450 | 0.818 | 0.581 | 11 |
| FATHER | 1.000 | 1.000 | 1.000 | 11 |
| BROTHER | 1.000 | 0.889 | 0.941 | 9 |
| SISTER | 1.000 | 1.000 | 1.000 | 10 |
| HOME | 0.625 | 0.500 | 0.556 | 10 |
| SCHOOL | 0.889 | 0.889 | 0.889 | 9 |
| WORK | 1.000 | 0.727 | 0.842 | 11 |
| PLAY | 1.000 | 1.000 | 1.000 | 10 |
| READ | 1.000 | 0.909 | 0.952 | 11 |
| WRITE | 1.000 | 0.300 | 0.462 | 10 |
| TALK | 0.500 | 0.200 | 0.286 | 10 |
| SEE | 1.000 | 1.000 | 1.000 | 11 |
| LOOK | 1.000 | 0.818 | 0.900 | 11 |
| WAIT | 0.556 | 1.000 | 0.714 | 10 |
| STOP | 0.833 | 0.909 | 0.870 | 11 |
| AGAIN | 0.636 | 0.700 | 0.667 | 10 |
| UNDERSTAND | 0.909 | 1.000 | 0.952 | 10 |
| KNOW | 1.000 | 1.000 | 1.000 | 11 |
| THINK | 1.000 | 1.000 | 1.000 | 10 |
| FEEL | 1.000 | 1.000 | 1.000 | 11 |
| HAPPY | 0.833 | 1.000 | 0.909 | 10 |
| SAD | 0.857 | 0.667 | 0.750 | 9 |
| ANGRY | 0.500 | 0.500 | 0.500 | 10 |
| LOVE | 0.909 | 1.000 | 0.952 | 10 |
| LIKE | 1.000 | 1.000 | 1.000 | 10 |
| GOOD | 1.000 | 0.889 | 0.941 | 9 |
| BAD | 0.900 | 1.000 | 0.947 | 9 |
| BIG | 0.846 | 1.000 | 0.917 | 11 |
| SMALL | 0.909 | 0.909 | 0.909 | 11 |
| HOT | 1.000 | 1.000 | 1.000 | 10 |
| COLD | 1.000 | 0.800 | 0.889 | 10 |
| DAY | 1.000 | 1.000 | 1.000 | 11 |
| NIGHT | 1.000 | 1.000 | 1.000 | 10 |
| TIME | 1.000 | 1.000 | 1.000 | 11 |
| NOW | 0.909 | 1.000 | 0.952 | 10 |
| LATER | 0.700 | 0.778 | 0.737 | 9 |
| MORNING | 0.588 | 1.000 | 0.741 | 10 |
| EVENING | 1.000 | 1.000 | 1.000 | 11 |
| WHERE | 0.889 | 0.800 | 0.842 | 10 |
| WHO | 0.917 | 1.000 | 0.957 | 11 |
