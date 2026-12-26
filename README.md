# naberius

Rust ASR service for GigaAM v4 RNNT over ONNX Runtime with the ROCm execution provider.

The service is a streaming and batch speech-to-text backend for the internal
LLM gateway. It replaces the Python FastAPI service that currently runs the
model on CPU.

## Status

Live on `server` as `naberius.service` behind the internal LLM gateway, model
`naberius-gigaam` in litellm. Runtime is the CPU execution provider: the ROCm
provider returns wrong reductions on gfx1031 (the RX 6700 XT), see
`docs/service.md`.

## Quick start

```sh
nix develop .
cargo build --release -p naberius
NABERIUS_MODEL_DIR=/path/to/onnx NABERIUS_API_KEY=dev \
  ORT_DYLIB_PATH=/path/to/libonnxruntime.so ./target/release/naberius
curl -s -H 'Authorization: Bearer dev' -F file=@sample.wav \
  http://127.0.0.1:8098/v1/audio/transcriptions
```

## Documentation

| Document | Contents |
| --- | --- |
| `docs/service.md` | endpoints, environment, streaming protocol, numbers, verify |
| `docs/architecture.md` | crate split, model and stream state, inference lock |
| `docs/benchmarks.md` | Python baseline and the spike acceptance thresholds |
| `docs/verification.md` | ONNX export, ROCm EP, Rust `ort` and the comparison |
| `docs/building.md` | toolchain, model files, ONNX export |
| `RUST_GUIDELINES.md` | the code rules this tree follows |
| `AGENTS.md` | invariants and working agreements |

## Licence

GPL-3.0-only.
