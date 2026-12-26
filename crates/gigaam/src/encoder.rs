#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::module_name_repetitions,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::suboptimal_flops
)]

use std::{fmt, io::Write as _, path::Path, sync::Arc};

use anyhow::{Context, Result};
use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider},
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::Session,
    value::Tensor,
};
use rustfft::{FftPlanner, num_complex::Complex};

use crate::{Config, SAMPLE_RATE, ort_error};

const MEL_BINS: usize = 64;
const ENCODER_DIM: usize = 768;
const MEL_CHUNK: usize = 16;
const N_FFT: usize = 320;
const HOP: usize = 160;
const WIN: usize = 320;
const FFT_BINS: usize = N_FFT / 2 + 1;
const SUBSAMPLING: usize = 4;
const CHUNK_FRAMES: usize = 4;
const FRONTEND_MODEL: &str = "v4_rnnt_dynamic_stream_frontend.onnx";
const STEP_MODEL: &str = "v4_rnnt_dynamic_stream_step.onnx";
const FRONTEND_STATES: [[usize; 4]; 4] = [
    [1, 1, 2, 64],
    [1, 16, 1, 64],
    [1, 32, 1, 31],
    [1, 64, 2, 15],
];
const CACHE_SHAPES: [[usize; 3]; 54] = [
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 16, 1024],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
    [1, 32, 768],
    [1, 32, 768],
    [1, 32, 768],
    [1, 768, 2],
];

pub(crate) struct Chunk {
    pub(crate) encoded: Vec<f32>,
    pub(crate) frames: usize,
}

#[derive(Debug)]
enum Caches {
    Host(Vec<Vec<f32>>),
    Device(Vec<Tensor<f32>>),
}

struct FrontendOutput {
    pre_encoded: Vec<f32>,
    frames: usize,
    valid: i64,
}

#[derive(Debug)]
pub(crate) struct Sessions {
    frontend: Session,
    step: Session,
    out_alloc: Allocator,
    cache_alloc: Option<Allocator>,
    rocm: bool,
}

impl Sessions {
    pub(crate) fn new(environment: &Environment, config: &Config) -> Result<Self> {
        let frontend_path = config.model_dir.join(FRONTEND_MODEL);
        let step_path = config.model_dir.join(STEP_MODEL);
        let rocm = !config.cpu_only && ep::ROCm::is_available().unwrap_or(false);
        let (frontend, step) = if rocm {
            (
                rocm_session(environment, &frontend_path)?,
                rocm_session(environment, &step_path)?,
            )
        } else {
            (
                cpu_session(environment, &frontend_path)?,
                cpu_session(environment, &step_path)?,
            )
        };
        let (out_alloc, cache_alloc) = if rocm {
            let out_alloc = Allocator::new(
                &step,
                MemoryInfo::new(
                    AllocationDevice::HIP_PINNED,
                    0,
                    AllocatorType::Device,
                    MemoryType::CPUOutput,
                )
                .map_err(ort_error)?,
            )
            .map_err(ort_error)
            .context("creating the HIP pinned output allocator")?;
            let cache_alloc = Allocator::new(
                &step,
                MemoryInfo::new(
                    AllocationDevice::HIP,
                    0,
                    AllocatorType::Device,
                    MemoryType::Default,
                )
                .map_err(ort_error)?,
            );
            match cache_alloc {
                Ok(allocator) => (out_alloc, Some(allocator)),
                Err(error) => {
                    warn(&format!(
                        "HIP device cache allocator unavailable ({error}); the encoder caches will stay in host memory"
                    ));
                    (out_alloc, None)
                }
            }
        } else {
            (Allocator::default(), None)
        };
        Ok(Self {
            frontend,
            step,
            out_alloc,
            cache_alloc,
            rocm,
        })
    }

    pub(crate) const fn provider(&self) -> &'static str {
        if self.rocm {
            ep::ROCm::NAME
        } else {
            <ep::CPU as ExecutionProvider>::NAME
        }
    }

    pub(crate) const fn device_caches(&self) -> bool {
        self.cache_alloc.is_some()
    }

    pub(crate) fn push(
        &mut self,
        track: &mut Track,
        pcm: &[i16],
        final_packet: bool,
    ) -> Result<Chunk> {
        let packet = track.mel.push(pcm);
        let (rows, ready_mel) = track.take_ready(&packet, final_packet);
        if ready_mel == 0 {
            return Ok(Chunk {
                encoded: Vec::new(),
                frames: 0,
            });
        }
        let physical = ready_mel.div_ceil(MEL_CHUNK) * MEL_CHUNK;
        let mut features = vec![0.0_f32; MEL_BINS * physical];
        for (target, row) in features.chunks_exact_mut(physical).zip(&rows) {
            for (slot, value) in target.iter_mut().zip(row) {
                *slot = *value;
            }
        }
        let frontend = self.run_frontend(track, features, physical, i64::try_from(ready_mel)?)?;
        self.run_step(track, frontend.pre_encoded, frontend.frames, frontend.valid)
    }

    fn run_frontend(
        &mut self,
        track: &mut Track,
        features: Vec<f32>,
        physical: usize,
        count: i64,
    ) -> Result<FrontendOutput> {
        let mut binding = self.frontend.create_binding().map_err(ort_error)?;
        let input =
            Tensor::from_array(([1_usize, MEL_BINS, physical], features.into_boxed_slice()))
                .map_err(ort_error)?;
        binding.bind_input("features", &input).map_err(ort_error)?;
        let lengths =
            Tensor::from_array(([1_usize], vec![count].into_boxed_slice())).map_err(ort_error)?;
        binding
            .bind_input("feature_lengths", &lengths)
            .map_err(ort_error)?;
        let front = FRONTEND_STATES
            .iter()
            .zip(&track.front)
            .map(|(shape, state)| {
                Tensor::from_array((*shape, state.clone().into_boxed_slice())).map_err(ort_error)
            })
            .collect::<Result<Vec<_>>>()?;
        for (index, state) in front.iter().enumerate() {
            binding
                .bind_input(format!("front_{index}"), state)
                .map_err(ort_error)?;
        }
        let frames = physical / SUBSAMPLING;
        let mut pre = Tensor::<f32>::new(&self.out_alloc, [1_usize, frames, ENCODER_DIM])
            .map_err(ort_error)?;
        let mut valid = Tensor::<i64>::new(&self.out_alloc, [1_usize]).map_err(ort_error)?;
        let mut next = FRONTEND_STATES
            .iter()
            .map(|shape| Tensor::<f32>::new(&self.out_alloc, *shape).map_err(ort_error))
            .collect::<Result<Vec<_>>>()?;
        binding
            .bind_output("pre_encoded", &mut pre)
            .map_err(ort_error)?;
        binding
            .bind_output("encoded_lengths", &mut valid)
            .map_err(ort_error)?;
        for (index, state) in next.iter_mut().enumerate() {
            binding
                .bind_output(format!("next_front_{index}"), state)
                .map_err(ort_error)?;
        }
        binding.synchronize_inputs().map_err(ort_error)?;
        let _outputs = self.frontend.run_binding(&binding).map_err(ort_error)?;
        binding.synchronize().map_err(ort_error)?;
        let states = next
            .iter()
            .map(|state| state.extract_tensor().1.to_vec())
            .collect::<Vec<_>>();
        let pre_encoded = pre.extract_tensor().1.to_vec();
        let valid = *valid
            .extract_tensor()
            .1
            .first()
            .context("the frontend returned no encoded length")?;
        track.front = states;
        Ok(FrontendOutput {
            pre_encoded,
            frames,
            valid,
        })
    }

    fn run_step(
        &mut self,
        track: &mut Track,
        features: Vec<f32>,
        frames: usize,
        lengths: i64,
    ) -> Result<Chunk> {
        let mut binding = self.step.create_binding().map_err(ort_error)?;
        let input =
            Tensor::from_array(([1_usize, frames, ENCODER_DIM], features.into_boxed_slice()))
                .map_err(ort_error)?;
        binding.bind_input("features", &input).map_err(ort_error)?;
        let lengths =
            Tensor::from_array(([1_usize], vec![lengths].into_boxed_slice())).map_err(ort_error)?;
        binding
            .bind_input("feature_lengths", &lengths)
            .map_err(ort_error)?;
        let context = Tensor::from_array(([1_usize], vec![CHUNK_FRAMES as i64].into_boxed_slice()))
            .map_err(ort_error)?;
        binding
            .bind_input("context_frames", &context)
            .map_err(ort_error)?;
        let position = Tensor::from_array(([1_usize], vec![track.position].into_boxed_slice()))
            .map_err(ort_error)?;
        binding
            .bind_input("position", &position)
            .map_err(ort_error)?;
        let cache_valid =
            Tensor::from_array(([1_usize], vec![track.cache_valid].into_boxed_slice()))
                .map_err(ort_error)?;
        binding
            .bind_input("cache_valid", &cache_valid)
            .map_err(ort_error)?;
        match &track.caches {
            Caches::Host(rows) => {
                let tensors = rows
                    .iter()
                    .zip(CACHE_SHAPES.iter())
                    .map(|(value, shape)| {
                        Tensor::from_array((*shape, value.clone().into_boxed_slice()))
                            .map_err(ort_error)
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (index, tensor) in tensors.iter().enumerate() {
                    binding
                        .bind_input(format!("cache_{index}"), tensor)
                        .map_err(ort_error)?;
                }
            }
            Caches::Device(tensors) => {
                for (index, tensor) in tensors.iter().enumerate() {
                    binding
                        .bind_input(format!("cache_{index}"), tensor)
                        .map_err(ort_error)?;
                }
            }
        }
        let mut encoded = Tensor::<f32>::new(&self.out_alloc, [1_usize, ENCODER_DIM, frames])
            .map_err(ort_error)?;
        let mut encoded_lengths =
            Tensor::<i64>::new(&self.out_alloc, [1_usize]).map_err(ort_error)?;
        let mut next_position =
            Tensor::<i64>::new(&self.out_alloc, [1_usize]).map_err(ort_error)?;
        let mut next_cache_valid =
            Tensor::<i64>::new(&self.out_alloc, [1_usize]).map_err(ort_error)?;
        binding
            .bind_output("encoded", &mut encoded)
            .map_err(ort_error)?;
        binding
            .bind_output("encoded_lengths", &mut encoded_lengths)
            .map_err(ort_error)?;
        binding
            .bind_output("next_position", &mut next_position)
            .map_err(ort_error)?;
        binding
            .bind_output("next_cache_valid", &mut next_cache_valid)
            .map_err(ort_error)?;
        let mut next_host: Vec<Tensor<f32>> = Vec::new();
        let mut next_device: Vec<Tensor<f32>> = Vec::new();
        match &self.cache_alloc {
            Some(allocator) => {
                next_device = CACHE_SHAPES
                    .iter()
                    .map(|shape| Tensor::<f32>::new(allocator, *shape).map_err(ort_error))
                    .collect::<Result<Vec<_>>>()?;
                for (index, tensor) in next_device.iter_mut().enumerate() {
                    binding
                        .bind_output(format!("next_cache_{index}"), tensor)
                        .map_err(ort_error)?;
                }
            }
            None => {
                next_host = CACHE_SHAPES
                    .iter()
                    .map(|shape| Tensor::<f32>::new(&self.out_alloc, *shape).map_err(ort_error))
                    .collect::<Result<Vec<_>>>()?;
                for (index, tensor) in next_host.iter_mut().enumerate() {
                    binding
                        .bind_output(format!("next_cache_{index}"), tensor)
                        .map_err(ort_error)?;
                }
            }
        }
        binding.synchronize_inputs().map_err(ort_error)?;
        let _outputs = self.step.run_binding(&binding).map_err(ort_error)?;
        binding.synchronize().map_err(ort_error)?;
        let valid = *encoded_lengths
            .extract_tensor()
            .1
            .first()
            .context("the encoder returned no encoded length")?;
        let position = *next_position
            .extract_tensor()
            .1
            .first()
            .context("the encoder returned no position")?;
        let cache_valid = *next_cache_valid
            .extract_tensor()
            .1
            .first()
            .context("the encoder returned no cache length")?;
        let valid_frames = usize::try_from(valid).context("negative encoded length")?;
        let encoded_data = encoded.extract_tensor().1;
        let mut output = vec![0.0_f32; ENCODER_DIM * valid_frames];
        if valid_frames > 0 {
            for (target, source) in output
                .chunks_exact_mut(valid_frames)
                .zip(encoded_data.chunks_exact(frames))
            {
                for (slot, value) in target.iter_mut().zip(source) {
                    *slot = *value;
                }
            }
        }
        track.caches = if self.cache_alloc.is_some() {
            Caches::Device(next_device)
        } else {
            Caches::Host(
                next_host
                    .iter()
                    .map(|tensor| tensor.extract_tensor().1.to_vec())
                    .collect(),
            )
        };
        track.position = position;
        track.cache_valid = cache_valid;
        Ok(Chunk {
            encoded: output,
            frames: valid_frames,
        })
    }
}

#[derive(Debug)]
pub(crate) struct Track {
    mel: LogMel,
    pending: Vec<Vec<f32>>,
    position: i64,
    cache_valid: i64,
    front: Vec<Vec<f32>>,
    caches: Caches,
}

impl Track {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            mel: LogMel::new(),
            pending: empty_rows(),
            position: 0,
            cache_valid: 0,
            front: FRONTEND_STATES
                .iter()
                .map(|shape| vec![0.0_f32; shape.iter().product()])
                .collect(),
            caches: Caches::Host(
                CACHE_SHAPES
                    .iter()
                    .map(|shape| vec![0.0_f32; shape.iter().product()])
                    .collect(),
            ),
        }
    }

    fn take_ready(&mut self, packet: &[Vec<f32>], final_packet: bool) -> (Vec<Vec<f32>>, usize) {
        for (pending, extra) in self.pending.iter_mut().zip(packet) {
            pending.extend_from_slice(extra);
        }
        let total = self.pending.first().map_or(0, Vec::len);
        let count = if final_packet {
            total
        } else {
            total / MEL_CHUNK * MEL_CHUNK
        };
        let mut ready = Vec::with_capacity(MEL_BINS);
        for row in &mut self.pending {
            ready.push(row.drain(..count).collect());
        }
        (ready, count)
    }
}

impl Default for Track {
    fn default() -> Self {
        Self::new()
    }
}

struct LogMel {
    wave: Vec<f32>,
    window: Vec<f32>,
    fbank: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    fft: Arc<dyn rustfft::Fft<f32>>,
}

impl fmt::Debug for LogMel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("LogMel").finish_non_exhaustive()
    }
}

impl LogMel {
    fn new() -> Self {
        let window = (0..WIN)
            .map(|index| {
                ((-0.5_f64).mul_add(
                    (2.0 * std::f64::consts::PI * index as f64 / WIN as f64).cos(),
                    0.5,
                )) as f32
            })
            .collect();
        Self {
            wave: Vec::new(),
            window,
            fbank: mel_filterbank(),
            spectrum: vec![Complex::default(); N_FFT],
            fft: FftPlanner::<f32>::new().plan_fft_forward(N_FFT),
        }
    }

    fn push(&mut self, pcm: &[i16]) -> Vec<Vec<f32>> {
        self.wave
            .extend(pcm.iter().map(|sample| f32::from(*sample) / 32768.0));
        if self.wave.len() < N_FFT {
            return empty_rows();
        }
        let frames = (self.wave.len() - N_FFT) / HOP + 1;
        let output = self.compute(frames);
        self.wave.drain(..frames * HOP);
        output
    }

    fn compute(&mut self, frames: usize) -> Vec<Vec<f32>> {
        let mut power = vec![0.0_f32; frames * FFT_BINS];
        for (window, bucket) in self
            .wave
            .windows(WIN)
            .step_by(HOP)
            .take(frames)
            .zip(power.chunks_exact_mut(FFT_BINS))
        {
            for (slot, (sample, weight)) in self
                .spectrum
                .iter_mut()
                .zip(window.iter().zip(self.window.iter()))
            {
                *slot = Complex {
                    re: sample * weight,
                    im: 0.0,
                };
            }
            self.fft.process(&mut self.spectrum);
            for (slot, bin) in bucket.iter_mut().zip(self.spectrum.iter()) {
                *slot = bin.re.mul_add(bin.re, bin.im * bin.im);
            }
        }
        let mut output = vec![vec![0.0_f32; frames]; MEL_BINS];
        for (row, weights) in output.iter_mut().zip(self.fbank.chunks_exact(FFT_BINS)) {
            for (slot, bucket) in row.iter_mut().zip(power.chunks_exact(FFT_BINS)) {
                let sum = bucket
                    .iter()
                    .zip(weights)
                    .map(|(value, weight)| value * weight)
                    .sum::<f32>();
                *slot = sum.clamp(1e-9, 1e9).ln();
            }
        }
        output
    }
}

fn empty_rows() -> Vec<Vec<f32>> {
    (0..MEL_BINS).map(|_| Vec::new()).collect()
}

fn mel_filterbank() -> Vec<f32> {
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
    let nyquist = f64::from(SAMPLE_RATE) / 2.0;
    let freqs: Vec<f64> = (0..FFT_BINS)
        .map(|bin| bin as f64 * nyquist / (FFT_BINS - 1) as f64)
        .collect();
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(8000.0);
    let points = MEL_BINS + 2;
    let edges: Vec<f64> = (0..points)
        .map(|index| mel_to_hz(low + (high - low) * index as f64 / (points - 1) as f64))
        .collect();
    let mut filterbank = Vec::with_capacity(MEL_BINS * FFT_BINS);
    for ((left, centre), right) in edges
        .iter()
        .zip(edges.iter().skip(1))
        .zip(edges.iter().skip(2))
    {
        for freq in &freqs {
            let lower = (freq - left) / (centre - left);
            let upper = (right - freq) / (right - centre);
            filterbank.push(lower.min(upper).max(0.0) as f32);
        }
    }
    filterbank
}

fn rocm_session(environment: &Environment, path: &Path) -> Result<Session> {
    Session::builder(environment)
        .map_err(ort_error)?
        .with_execution_providers([ep::ROCm::default().with_device_id(0).build()])
        .map_err(ort_error)?
        .commit_from_file(path)
        .map_err(ort_error)
        .with_context(|| format!("loading {} with ROCmExecutionProvider", path.display()))
}

fn cpu_session(environment: &Environment, path: &Path) -> Result<Session> {
    Session::builder(environment)
        .map_err(ort_error)?
        .commit_from_file(path)
        .map_err(ort_error)
        .with_context(|| format!("loading {} with CPUExecutionProvider", path.display()))
}

fn warn(message: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{message}");
}
