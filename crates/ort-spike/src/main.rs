use std::{io::Write, path::Path, sync::Arc, time::Instant};

use anyhow::{Result, bail};
use gigaam::{Config, Head, Model, PACKET_SAMPLES};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("stream") => stream(
            args.get(2).map_or("/tmp/nix/onnx", String::as_str),
            args.get(3)
                .map_or("/tmp/nix/gigaam/example.wav", String::as_str),
            args.get(4).is_some_and(|mode| mode == "cpu"),
        ),
        Some(other) => bail!("unknown command {other}; expected stream"),
        None => usage(),
    }
}

fn usage() -> Result<()> {
    let current = std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| {
        String::from("unset (ort loads libonnxruntime.so from the default loader paths)")
    });
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "ort-spike: streaming encoder + RNNT decoder through the gigaam library"
    )?;
    writeln!(out, "usage: ort-spike stream [model-dir] [audio.wav] [cpu]")?;
    writeln!(out, "default model dir: /tmp/nix/onnx")?;
    writeln!(
        out,
        "export ORT_DYLIB_PATH=<onnxruntime-rocm>/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.22.2"
    )?;
    writeln!(
        out,
        "export LD_LIBRARY_PATH=<onnxruntime-rocm>/lib/python3.12/site-packages/onnxruntime/capi:/opt/rocm/lib"
    )?;
    writeln!(out, "current ORT_DYLIB_PATH: {current}")?;
    Ok(())
}

fn stream(model_dir: &str, audio: &str, cpu_only: bool) -> Result<()> {
    let model = Arc::new(Model::load(&Config {
        model_dir: model_dir.into(),
        cpu_only,
    })?);
    let pcm = gigaam::read_wav(Path::new(audio))?;
    let mut session = model.stream();
    let mut first_delta: Option<f64> = None;
    let started = Instant::now();
    let mut out = std::io::stdout().lock();
    writeln!(out, "provider: {}", model.provider())?;
    for packet in pcm.chunks(PACKET_SAMPLES) {
        let partial = session.push(packet)?;
        if first_delta.is_none() && !partial.text.is_empty() {
            first_delta = Some(started.elapsed().as_secs_f64());
        }
    }
    let transcription = session.flush()?;
    let raw = session.hypothesis(Head::Raw)?;
    let total = started.elapsed().as_secs_f64();
    writeln!(
        out,
        "first delta: {}",
        first_delta.map_or_else(|| String::from("none"), |value| format!("{value:.4} s"))
    )?;
    writeln!(out, "total: {total:.4} s")?;
    writeln!(out, "raw: {}", raw.text)?;
    writeln!(out, "e2e: {}", transcription.text)?;
    Ok(())
}
