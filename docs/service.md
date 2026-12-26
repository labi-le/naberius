# Service contract

The `naberius` binary serves the `gigaam` library. The NixOS unit, key and nginx
wiring live in the Nix repo (`modules/naberius`, `docs/naberius.md`).

## Endpoints

| Method | Path | Auth | Answer |
| --- | --- | --- | --- |
| GET | `/health` | none | `{"status","provider","available_slots"}` |
| POST | `/v1/audio/transcriptions` | bearer | OpenAI JSON `{"text"}` |
| GET | `/v1/audio/stream` | nginx | WebSocket, s16le 16 kHz mono PCM |

The transcription endpoint reads a multipart field named `file` and decodes a
WAV (PCM s16le, any sample rate header, resampling is not implemented; feed
16 kHz). Missing or wrong `Authorization` gives 401, a full queue gives 429 and
the body is `{"error":{"message","type"}}` in both cases.

The streaming socket accepts binary frames of raw little-endian s16 PCM at
16 kHz. Each push answers `{"text": <accumulated>, "delta": <new>}`; a text
frame `flush` answers `{"text": <final>, "final": true}` and closes. The nginx
`auth_request` protects the upgrade against the litellm key, so the socket
itself does not read `Authorization`.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `NABERIUS_MODEL_DIR` | `/var/lib/naberius/onnx` | directory with the ONNX graphs and tokenizers |
| `NABERIUS_BIND_ADDR` | `127.0.0.1:8098` | listener address |
| `NABERIUS_EXECUTION_PROVIDER` | `cpu` | `cpu` or `rocm` (`rocm` is numerically broken on gfx1031) |
| `NABERIUS_API_KEY` | required | bearer key for the batch endpoint |
| `NABERIUS_QUEUE` | `2` | concurrent inference permits; excess requests get 429 |

`ORT_DYLIB_PATH` must point at a dynamically loadable `libonnxruntime.so` and
`LD_LIBRARY_PATH` at its `capi` directory (both are set by the Nix module).

## Litellm

The Nix repo exposes the model as `naberius-gigaam` with
`model: openai/naberius`, `mode: audio_transcription` and
`api_base http://host.docker.internal:8098/v1`; litellm forwards the file and
the bearer key. Batch transcription and stream packets share one inference
mutex, so a long batch delays stream packets and the queue makes that delay
visible.

## Gotchas

- The RX 6700 XT is gfx1031, outside ROCm's supported gfx1030 set. With
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` the ONNX Runtime ROCm reductions return
  twice the CPU sum and the softmax turns into NaN from the first encoder
  chunk. The CPU execution provider is the only correct runtime here.
- `onnxruntime-rocm 1.22.2` exposes no `GetEpDevices` entries, so ort 2.0.0-rc.15
  cannot create CPU-only sessions against it. The CPU runtime needs ONNX Runtime
  1.23 or newer; the ROCm wheel and the CPU pipe differ, so one process cannot
  mix them.
- `Tensor::to(AllocationDevice::HIP, ..)` goes through a crate-internal identity
  session that hardcodes `GraphOptimizationLevel::Level3`; ORT 1.22 rejects that
  enum value under `api-22`. Bind CPU tensors with `IoBinding::bind_input` and
  let the execution provider queue the copy.
- The two 900 MB encoder graphs stay resident; the service needs about 3 GB and
  the model directory must be readable by the dynamic user.

## Numbers

Measured 2026-12-12 on the server, CPU provider, ONNX Runtime 1.23.2, the 11.29 s
sample:

| Path | First delta | Total |
| --- | --- | --- |
| Python streaming baseline | 0.101 s warm | 1.841 s warm |
| Rust batch `/v1/audio/transcriptions` | n/a | 4.3 s cold, includes model warmup |
| Rust streaming, 2560-sample packets | 0.24 s cold | 4.0 s |

The spike numbers use the same sa

mple and chunking; the Rust total still pays for two heads and per-packet
tokenizer decode, so treat 4.0 s as the current ceiling.

## Verify

```sh
curl -s http://127.0.0.1:8098/health
# {"available_slots":2,"provider":"CPUExecutionProvider","status":"ok"}
# provider saying ROCMExecutionProvider here means the broken path is selected

curl -s -H 'Authorization: Bearer <key>' -F file=@sample.wav \
  http://127.0.0.1:8098/v1/audio/transcriptions
# {"text":"..."}; an empty text or a 401 means the wrong key

websocat ws://127.0.0.1:8098/v1/audio/stream < pcm.raw
# {"text":...,"delta":...} frames while streaming, then {"text":...,"final":true}
```
