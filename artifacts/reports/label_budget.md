# Label-Budget Study

At most 60 epochs for every run, stopping after 4 epochs without a better validation top-1. Mean ± standard deviation over the seeds.

| Label fraction | Training clips | Seeds | Stopped early | Test top-1 | Test top-5 |
|---:|---:|---:|---:|---:|---:|
| 5% | 120 | 3 | 3 | 0.098 ± 0.039 | 0.237 ± 0.102 |
| 10% | 239 | 3 | 3 | 0.107 ± 0.059 | 0.291 ± 0.139 |
| 25% | 592 | 3 | 3 | 0.449 ± 0.020 | 0.797 ± 0.036 |
| 50% | 1181 | 3 | 3 | 0.666 ± 0.023 | 0.932 ± 0.004 |
| 100% | 2368 | 3 | 3 | 0.810 ± 0.030 | 0.969 ± 0.015 |
