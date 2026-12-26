# Verification

## Spike

1. Export the streaming graph with `tools/export_onnx.py`.
2. Load it with ONNX Runtime and select `ROCMExecutionProvider` on the RX 6700 XT.
3. Run the 11.29 s WAV twice: the first stream is cold, the second warm.
4. Record the first non-empty delta, the total, the provider actually selected and the memory.
5. Repeat through the Rust `ort` crate and compare with the Python numbers in
   `docs/benchmarks.md`.

The spike is failed if the ROCm provider falls back to CPU, if the graph cannot represent the
streaming state, or if the warm thresholds are missed.

## Gate

`make gate` = `fmt-check nextest clippy`. Every command runs against the locked manifest.
