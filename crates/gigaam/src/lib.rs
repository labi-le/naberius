#![allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]

mod decode;
mod encoder;

use std::{
    fmt::Display,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
};

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use sentencepiece::SentencePieceProcessor;

pub const SAMPLE_RATE: u32 = 16_000;
pub const PACKET_SAMPLES: usize = 2_560;

const RAW: &str = "raw";
const E2E: &str = "e2e";
const SILENCE: [i16; PACKET_SAMPLES] = [0; PACKET_SAMPLES];
const WARMUP_PACKETS: usize = 2;

#[must_use]
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub model_dir: PathBuf,
    pub cpu_only: bool,
}

impl Config {
    #[must_use]
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            cpu_only: false,
        }
    }

    #[must_use]
    pub const fn cpu_only(mut self, cpu_only: bool) -> Self {
        self.cpu_only = cpu_only;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    Raw,
    E2e,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcription {
    pub text: String,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partial {
    pub text: String,
    pub delta: String,
}

#[derive(Debug)]
struct Sessions {
    encoder: encoder::Sessions,
    raw: decode::Head,
    e2e: decode::Head,
}

impl Sessions {
    fn decode(
        &mut self,
        raw: &mut decode::DecoderState,
        e2e: &mut decode::DecoderState,
        encoded: &decode::Encoded,
    ) -> Result<()> {
        self.raw.decode(raw, encoded)?;
        self.e2e.decode(e2e, encoded)
    }
}

pub struct Model {
    _environment: Environment,
    inference: Mutex<Sessions>,
    raw_tokenizer: SentencePieceProcessor,
    e2e_tokenizer: SentencePieceProcessor,
    provider: &'static str,
    device_caches: bool,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Model")
            .field("provider", &self.provider)
            .field("device_caches", &self.device_caches)
            .finish_non_exhaustive()
    }
}

impl Model {
    pub fn load(config: &Config) -> Result<Self> {
        let environment = ort::init()
            .with_name("gigaam")
            .build()
            .map_err(ort_error)
            .context("creating the ONNX Runtime environment; check ORT_DYLIB_PATH")?;
        let encoder = encoder::Sessions::new(&environment, config)?;
        let raw = decode::Head::load(&environment, &config.model_dir, RAW)?;
        let e2e = decode::Head::load(&environment, &config.model_dir, E2E)?;
        let raw_tokenizer = decode::tokenizer(&config.model_dir, RAW)?;
        let e2e_tokenizer = decode::tokenizer(&config.model_dir, E2E)?;
        let provider = encoder.provider();
        let device_caches = encoder.device_caches();
        Ok(Self {
            _environment: environment,
            inference: Mutex::new(Sessions { encoder, raw, e2e }),
            raw_tokenizer,
            e2e_tokenizer,
            provider,
            device_caches,
        })
    }

    #[must_use]
    pub const fn provider(&self) -> &'static str {
        self.provider
    }

    #[must_use]
    pub const fn device_caches(&self) -> bool {
        self.device_caches
    }

    #[must_use]
    pub fn stream(self: &Arc<Self>) -> StreamingSession {
        StreamingSession {
            model: Arc::clone(self),
            track: encoder::Track::new(),
            raw: decode::DecoderState::new(),
            e2e: decode::DecoderState::new(),
            text: String::new(),
        }
    }

    pub fn warmup(self: &Arc<Self>) -> Result<()> {
        let mut session = self.stream();
        for _ in 0..WARMUP_PACKETS {
            session.feed(&SILENCE, false)?;
        }
        session.flush()?;
        Ok(())
    }

    pub fn transcribe(self: &Arc<Self>, pcm: &[i16]) -> Result<Transcription> {
        let mut session = self.stream();
        {
            let mut sessions = self.lock()?;
            for packet in pcm.chunks(PACKET_SAMPLES) {
                session.feed_locked(&mut sessions, packet, false)?;
            }
            session.feed_locked(&mut sessions, &[], true)?;
        }
        session.hypothesis(Head::E2e)
    }

    fn lock(&self) -> Result<MutexGuard<'_, Sessions>> {
        self.inference
            .lock()
            .map_err(|_| anyhow!("the gigaam inference lock is poisoned"))
    }
}

#[derive(Debug)]
pub struct StreamingSession {
    model: Arc<Model>,
    track: encoder::Track,
    raw: decode::DecoderState,
    e2e: decode::DecoderState,
    text: String,
}

impl StreamingSession {
    pub fn push(&mut self, pcm: &[i16]) -> Result<Partial> {
        self.feed(pcm, false)?;
        let text = decode_tokens(&self.model.e2e_tokenizer, self.e2e.tokens())?;
        let delta = text
            .strip_prefix(self.text.as_str())
            .map_or_else(|| text.clone(), str::to_owned);
        self.text.clone_from(&text);
        Ok(Partial { text, delta })
    }

    pub fn flush(&mut self) -> Result<Transcription> {
        self.feed(&[], true)?;
        self.hypothesis(Head::E2e)
    }

    pub fn hypothesis(&self, head: Head) -> Result<Transcription> {
        let (tokenizer, state) = self.select(head);
        let text = decode_tokens(tokenizer, state.tokens())?;
        Ok(Transcription {
            text,
            tokens: state.tokens().to_vec(),
        })
    }

    fn select(&self, head: Head) -> (&SentencePieceProcessor, &decode::DecoderState) {
        match head {
            Head::Raw => (&self.model.raw_tokenizer, &self.raw),
            Head::E2e => (&self.model.e2e_tokenizer, &self.e2e),
        }
    }

    fn feed(&mut self, pcm: &[i16], final_packet: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let mut sessions = model.lock()?;
        self.feed_locked(&mut sessions, pcm, final_packet)
    }

    fn feed_locked(
        &mut self,
        sessions: &mut Sessions,
        pcm: &[i16],
        final_packet: bool,
    ) -> Result<()> {
        let chunk = sessions.encoder.push(&mut self.track, pcm, final_packet)?;
        if chunk.frames == 0 {
            return Ok(());
        }
        let encoded = decode::Encoded::new(chunk.frames, chunk.encoded);
        sessions.decode(&mut self.raw, &mut self.e2e, &encoded)
    }
}

fn decode_tokens(tokenizer: &SentencePieceProcessor, tokens: &[u32]) -> Result<String> {
    tokenizer
        .decode_piece_ids(tokens)
        .context("decoding the emitted token ids with sentencepiece")
}

pub fn read_wav(path: &Path) -> Result<Vec<i16>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode_wav(&bytes).with_context(|| format!("decoding {}", path.display()))
}

pub fn decode_wav(bytes: &[u8]) -> Result<Vec<i16>> {
    if !bytes.starts_with(b"RIFF") || bytes.get(8..12) != Some(b"WAVE".as_slice()) {
        bail!("the audio is not a RIFF/WAVE file");
    }
    let mut format = 0_u16;
    let mut channels = 1_u16;
    let mut sample_rate = 0_u32;
    let mut bits = 0_u16;
    let mut data: Option<&[u8]> = None;
    let mut offset = 12_usize;
    while offset + 8 <= bytes.len() {
        let id = bytes
            .get(offset..offset + 4)
            .context("truncated WAV chunk header")?;
        let size = usize::try_from(u32_at(bytes, offset + 4).context("truncated WAV chunk size")?)
            .context("oversized WAV chunk")?;
        let start = offset + 8;
        let end = start
            .checked_add(size)
            .filter(|end| *end <= bytes.len())
            .with_context(|| format!("truncated WAV chunk at {offset}"))?;
        if id == b"fmt ".as_slice() {
            format = u16_at(bytes, start).context("truncated WAV format chunk")?;
            channels = u16_at(bytes, start + 2).context("truncated WAV format chunk")?;
            sample_rate = u32_at(bytes, start + 4).context("truncated WAV format chunk")?;
            bits = u16_at(bytes, start + 14).context("truncated WAV format chunk")?;
        } else if id == b"data".as_slice() {
            data = bytes.get(start..end);
        }
        offset = end + (size & 1);
    }
    if format != 1 || channels != 1 || bits != 16 || sample_rate != SAMPLE_RATE {
        bail!(
            "the audio is format {format}, {channels} channel(s), {bits} bit, {sample_rate} Hz; expected mono 16 bit {SAMPLE_RATE} Hz PCM"
        );
    }
    let data = data.context("the audio has no data chunk")?;
    let mut pcm = Vec::with_capacity(data.len() / 2);
    for pair in data.chunks_exact(2) {
        let array: [u8; 2] = pair
            .try_into()
            .context("the audio has a truncated sample")?;
        pcm.push(i16::from_le_bytes(array));
    }
    Ok(pcm)
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    bytes
        .get(offset..(offset.checked_add(2)?))?
        .try_into()
        .ok()
        .map(u16::from_le_bytes)
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    bytes
        .get(offset..(offset.checked_add(4)?))?
        .try_into()
        .ok()
        .map(u32::from_le_bytes)
}

pub(crate) fn ort_error(error: impl Display) -> anyhow::Error {
    anyhow!("{error}")
}
