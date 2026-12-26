# Building

## Toolchain

`nix develop .` provides the Rust toolchain and the lint/test helpers. CI pins 1.97.1.

## Model files

- weights: `/var/lib/gigaam/v4_rnnt.ckpt`
- tokenizers: `/var/lib/gigaam/v4_rnnt_e2e_tokenizer.model` and
  `/var/lib/gigaam/v4_rnnt_raw_tokenizer.model`
- VAD: `/var/lib/gigaam/.cache/gigaam/vad.ckpt`

## ONNX export

The export runs against the Python GigaAM source and the weights. It needs `torch`, `onnx` and
the GigaAM package:

```sh
python tools/export_onnx.py
```

The exported files land in `./onnx` and are not committed.
