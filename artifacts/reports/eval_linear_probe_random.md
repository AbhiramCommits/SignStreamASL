# Evaluation: linear_probe on `random`

## Headline

| Metric | Value |
|---|---:|
| Test clips | 613 |
| Top-1 accuracy | 0.840 |
| Top-5 accuracy | 0.980 |
| Macro F1 | 0.837 |
| Micro F1 | 0.840 |
| ECE (10 bins) | 0.045 |
| Fairness gap (best - worst signer top-1) | 0.268 |
| HIGH - LOW capture-quality top-1 gap | 0.141 |
| Handedness top-1 gap | 0.096 |

## Per-Signer Fairness

| Signer | Quality | Handedness | N | Top-1 | Top-5 | Abstain | Mean confidence |
|---|---|---|---:|---:|---:|---:|---:|
| S01 | HIGH | right-dominant | 45 | 0.956 | 1.000 | 0.089 | 0.891 |
| S02 | HIGH | right-dominant | 48 | 0.792 | 1.000 | 0.208 | 0.792 |
| S03 | HIGH | right-dominant | 50 | 0.900 | 1.000 | 0.120 | 0.845 |
| S04 | HIGH | left-dominant | 48 | 0.688 | 0.938 | 0.271 | 0.778 |
| S05 | HIGH | right-dominant | 53 | 0.868 | 1.000 | 0.170 | 0.817 |
| S06 | HIGH | right-dominant | 51 | 0.765 | 0.961 | 0.235 | 0.764 |
| S07 | HIGH | right-dominant | 58 | 0.914 | 1.000 | 0.138 | 0.831 |
| S08 | HIGH | right-dominant | 50 | 0.800 | 0.980 | 0.300 | 0.754 |
| S09 | HIGH | right-dominant | 55 | 0.909 | 0.982 | 0.127 | 0.853 |
| S12 | LOW | right-dominant | 52 | 0.712 | 0.923 | 0.365 | 0.711 |
| S13 | HIGH | left-dominant | 52 | 0.827 | 0.981 | 0.288 | 0.741 |
| S14 | HIGH | right-dominant | 51 | 0.941 | 1.000 | 0.235 | 0.790 |

## Capture-Quality Tiers

| Tier | Signers | N | Top-1 |
|---|---|---:|---:|
| HIGH | S01, S02, S03, S04, S05, S06, S07, S08, S09, S13, S14 | 561 | 0.852 |
| LOW | S12 | 52 | 0.712 |

## Calibration

| Confidence bin | Count | Avg confidence | Accuracy | Gap |
|---|---:|---:|---:|---:|
| 0.0-0.1 | 0 | 0.000 | 0.000 | 0.000 |
| 0.1-0.2 | 1 | 0.136 | 0.000 | 0.136 |
| 0.2-0.3 | 5 | 0.248 | 0.200 | 0.048 |
| 0.3-0.4 | 34 | 0.352 | 0.353 | 0.001 |
| 0.4-0.5 | 45 | 0.455 | 0.578 | 0.123 |
| 0.5-0.6 | 45 | 0.557 | 0.667 | 0.110 |
| 0.6-0.7 | 42 | 0.643 | 0.786 | 0.142 |
| 0.7-0.8 | 62 | 0.750 | 0.823 | 0.073 |
| 0.8-0.9 | 89 | 0.856 | 0.921 | 0.065 |
| 0.9-1.0 | 290 | 0.966 | 0.966 | 0.000 |

## Top-20 Confused Gloss Pairs

| True | Predicted | Count |
|---|---|---:|
| NAME | WHERE | 6 |
| COLD | WORK | 6 |
| BIG | WORK | 5 |
| TALK | LOVE | 4 |
| PLEASE | TIME | 3 |
| WRITE | UNDERSTAND | 3 |
| WRITE | EVENING | 3 |
| LOOK | FEEL | 3 |
| SMALL | SORRY | 3 |
| HELP | PLEASE | 2 |
| FINISH | STOP | 2 |
| FRIEND | MORE | 2 |
| READ | SISTER | 2 |
| SEE | FEEL | 2 |
| AGAIN | WORK | 2 |
| AGAIN | UNDERSTAND | 2 |
| UNDERSTAND | WORK | 2 |
| HOT | SEE | 2 |
| EVENING | SORRY | 2 |
| HELLO | WORK | 1 |

## Per-Class Metrics

| Gloss | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| HELLO | 1.000 | 0.727 | 0.842 | 11 |
| THANK-YOU | 1.000 | 1.000 | 1.000 | 11 |
| HELP | 1.000 | 0.800 | 0.889 | 10 |
| WATER | 1.000 | 1.000 | 1.000 | 10 |
| NAME | 1.000 | 0.300 | 0.462 | 10 |
| LEARN | 0.833 | 0.909 | 0.870 | 11 |
| YES | 0.833 | 1.000 | 0.909 | 10 |
| NO | 1.000 | 0.909 | 0.952 | 11 |
| PLEASE | 0.700 | 0.636 | 0.667 | 11 |
| SORRY | 0.588 | 1.000 | 0.741 | 10 |
| MORE | 0.769 | 1.000 | 0.870 | 10 |
| FINISH | 0.875 | 0.700 | 0.778 | 10 |
| EAT | 1.000 | 0.800 | 0.889 | 10 |
| DRINK | 0.900 | 0.900 | 0.900 | 10 |
| GO | 1.000 | 1.000 | 1.000 | 10 |
| COME | 0.900 | 0.900 | 0.900 | 10 |
| WANT | 1.000 | 1.000 | 1.000 | 10 |
| NEED | 1.000 | 0.900 | 0.947 | 10 |
| FRIEND | 1.000 | 0.300 | 0.462 | 10 |
| FAMILY | 1.000 | 1.000 | 1.000 | 9 |
| MOTHER | 0.909 | 0.909 | 0.909 | 11 |
| FATHER | 1.000 | 0.909 | 0.952 | 11 |
| BROTHER | 0.800 | 0.889 | 0.842 | 9 |
| SISTER | 0.769 | 1.000 | 0.870 | 10 |
| HOME | 1.000 | 0.900 | 0.947 | 10 |
| SCHOOL | 0.778 | 0.778 | 0.778 | 9 |
| WORK | 0.379 | 1.000 | 0.550 | 11 |
| PLAY | 0.909 | 1.000 | 0.952 | 10 |
| READ | 0.889 | 0.727 | 0.800 | 11 |
| WRITE | 0.750 | 0.300 | 0.429 | 10 |
| TALK | 1.000 | 0.600 | 0.750 | 10 |
| SEE | 0.667 | 0.727 | 0.696 | 11 |
| LOOK | 1.000 | 0.545 | 0.706 | 11 |
| WAIT | 1.000 | 0.900 | 0.947 | 10 |
| STOP | 0.846 | 1.000 | 0.917 | 11 |
| AGAIN | 1.000 | 0.400 | 0.571 | 10 |
| UNDERSTAND | 0.471 | 0.800 | 0.593 | 10 |
| KNOW | 1.000 | 0.909 | 0.952 | 11 |
| THINK | 0.909 | 1.000 | 0.952 | 10 |
| FEEL | 0.688 | 1.000 | 0.815 | 11 |
| HAPPY | 1.000 | 1.000 | 1.000 | 10 |
| SAD | 0.818 | 1.000 | 0.900 | 9 |
| ANGRY | 1.000 | 0.700 | 0.824 | 10 |
| LOVE | 0.625 | 1.000 | 0.769 | 10 |
| LIKE | 1.000 | 1.000 | 1.000 | 10 |
| GOOD | 1.000 | 1.000 | 1.000 | 9 |
| BAD | 1.000 | 1.000 | 1.000 | 9 |
| BIG | 1.000 | 0.455 | 0.625 | 11 |
| SMALL | 1.000 | 0.727 | 0.842 | 11 |
| HOT | 1.000 | 0.800 | 0.889 | 10 |
| COLD | 1.000 | 0.300 | 0.462 | 10 |
| DAY | 0.909 | 0.909 | 0.909 | 11 |
| NIGHT | 1.000 | 1.000 | 1.000 | 10 |
| TIME | 0.733 | 1.000 | 0.846 | 11 |
| NOW | 0.714 | 1.000 | 0.833 | 10 |
| LATER | 1.000 | 1.000 | 1.000 | 9 |
| MORNING | 0.909 | 1.000 | 0.952 | 10 |
| EVENING | 0.700 | 0.636 | 0.667 | 11 |
| WHERE | 0.588 | 1.000 | 0.741 | 10 |
| WHO | 1.000 | 0.909 | 0.952 | 11 |
