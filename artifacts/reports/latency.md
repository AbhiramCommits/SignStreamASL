# Latency Benchmarks

50 warmup + 300 timed iterations per configuration.

| Backend | Batch | p50 ms | p95 ms | p99 ms | Clips/s | Per-clip ms |
|---|---:|---:|---:|---:|---:|---:|
| torch | 1 | 0.714 | 0.761 | 0.829 | 1400.1 | 0.714 |
| torch | 8 | 1.934 | 2.068 | 2.435 | 4135.7 | 0.242 |
| torch | 32 | 4.892 | 5.348 | 5.748 | 6541.1 | 0.153 |
| onnx | 1 | 0.688 | 1.127 | 2.051 | 1453.7 | 0.688 |
| onnx | 8 | 3.388 | 5.503 | 7.679 | 2361.2 | 0.424 |
| onnx | 32 | 11.807 | 18.238 | 25.051 | 2710.3 | 0.369 |

## Streaming (48-frame window, stride 8)

- p50 per window: **0.690 ms**
- p95 per window: **1.343 ms**

This is the model alone. For the whole video path, see `video_latency.json`.
