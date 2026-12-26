# Benchmarks

Python + PyTorch baseline on the RX 6700 XT (`rocm/pytorch:rocm7.2.3`, torch 2.9.1+rocm,
GigaAM v4 RNNT, 11.29 s WAV, 160 ms streaming context, 8 CPU threads):

| Metric | CPU | GPU cold | GPU warm |
| --- | --- | --- | --- |
| stream first delta | 0.230 s | 1.224 s | 0.101 s |
| stream total | 4.466 s | 2.960 s | 1.841 s |
| batch 11 s | 0.379 s | 7.03 s | 0.162 s |
| batch 71 s | 3.10 s | 5.55 s | 0.451 s |

Spike acceptance for the ONNX Runtime ROCm path:

- warm first delta <= 0.15 s;
- warm stream total <= 2.0 s;
- the graph includes the mel frontend, the RNNT decoder and the streaming state.

The Python warm GPU numbers are the reference. A run above the thresholds is a failed spike,
not a tuning target.
