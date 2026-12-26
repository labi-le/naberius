# Architecture

## Crates

`gigaam` owns the model. `Model` holds the ONNX Runtime environment, the four
encoder/decoder sessions, both tokenizers and the allocators, plus one
`Mutex<Sessions>` that serializes every inference. `StreamingSession` is created
per stream and owns only per-stream state: the mel carry, pending frames, the
frontend state, the encoder caches and the two decoder states. `Model` is
`Send + Sync`, so the HTTP layer holds an `Arc<Model>` and runs inference in
`spawn_blocking`.

`naberius` is the binary: axum routes, the bearer check, the multipart WAV
decode, the WebSocket loop and the bounded queue.

## Runtime

ONNX Runtime is loaded dynamically (`ort` 2.0.0-rc.15 with `load-dynamic`,
`rocm`, `api-22`). The `api-22` feature is mandatory: the crate's default
`api-31` calls `GetApi(31)` against a 1.22/1.23 runtime and fails its version
gate with `LoadError::BadVersion`.

Measured on the server 2026-12-12: the ROCm execution provider on gfx1031
returns twice the CPU sum for reductions and NaN softmax from the first encoder
chunk, so the deployed unit uses `NABERIUS_EXECUTION_PROVIDER=cpu` with ONNX
Runtime 1.23.2. The ROCm selection stays in the code for a supported card.

The single inference mutex means a long batch delays stream packets; the queue
(2 permits by default) turns that into visible 429s instead of unbounded
latency. Warmup runs one synthetic stream through the full graph before the
listener starts, so the first real request does not pay session and kernel
setup.

## Model files

The ONNX graph is exported from the Python GigaAM v4 RNNT streaming wrapper;
the export script and the input/output contract live in `tools/export_onnx.py`
and `docs/verification.md`. The service reads `v4_rnnt_dynamic_stream_frontend.onnx`,
`v4_rnnt_dynamic_stream_step.onnx` and the per-head decoder/joint/tokenizer
files from `NABERIUS_MODEL_DIR`.

## Deployment

The NixOS host imports `modules/naberius` from the Nix repo: a systemd unit
with the model directory, the bearer key from agenix, the ONNX Runtime dylib
path, the queue and the CPU provider. nginx publishes the HTTP endpoint and
guards the WebSocket upgrade through litellm's `auth_request`; litellm exposes
the model as `naberius-gigaam` with `mode: audio_transcription`.
