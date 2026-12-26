#![allow(clippy::redundant_pub_crate)]

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ort::{
    environment::Environment,
    ep,
    session::{Session, builder::AutoDevicePolicy},
    value::Tensor,
};
use sentencepiece::SentencePieceProcessor;

use crate::ort_error;

const ENCODER_DIM: usize = 768;
const PRED_HIDDEN: usize = 320;
const NUM_CLASSES: usize = 1025;
const BLANK_ID: u32 = 1024;
const MAX_SYMBOLS_PER_STEP: usize = 10;

#[derive(Debug)]
pub(crate) struct Encoded {
    pub(crate) frames: usize,
    dim: usize,
    data: Vec<f32>,
}

impl Encoded {
    pub(crate) fn new(frames: usize, data: Vec<f32>) -> Self {
        Self {
            frames,
            dim: ENCODER_DIM,
            data,
        }
    }

    fn frame(&self, index: usize) -> Option<Vec<f32>> {
        if index >= self.frames {
            return None;
        }
        (0..self.dim)
            .map(|dim| self.data.get(dim * self.frames + index).copied())
            .collect()
    }
}

#[derive(Debug)]
pub(crate) struct Head {
    decoder: Session,
    joint: Session,
}

impl Head {
    pub(crate) fn load(environment: &Environment, model_dir: &Path, name: &str) -> Result<Self> {
        let decoder = cpu_graph(
            environment,
            &model_dir.join(format!("v4_rnnt_dynamic_{name}_decoder.onnx")),
            name,
        )?;
        let joint = cpu_graph(
            environment,
            &model_dir.join(format!("v4_rnnt_dynamic_{name}_joint.onnx")),
            name,
        )?;
        Ok(Self { decoder, joint })
    }

    pub(crate) fn decode(&mut self, state: &mut DecoderState, encoded: &Encoded) -> Result<()> {
        state.decode_chunk(&mut self.decoder, &mut self.joint, encoded)
    }
}

pub(crate) fn tokenizer(model_dir: &Path, name: &str) -> Result<SentencePieceProcessor> {
    let path = model_dir.join(format!("v4_rnnt_dynamic_{name}_tokenizer.model"));
    SentencePieceProcessor::open(&path)
        .with_context(|| format!("loading the {name} tokenizer from {}", path.display()))
}

fn cpu_graph(environment: &Environment, path: &Path, name: &str) -> Result<Session> {
    Session::builder(environment)
        .map_err(ort_error)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(ort_error)?
        .with_execution_providers([ep::CPU::default().build()])
        .map_err(ort_error)?
        .commit_from_file(path)
        .map_err(ort_error)
        .with_context(|| format!("loading the {name} graph from {}", path.display()))
}

#[derive(Debug)]
pub(crate) struct DecoderState {
    last_label: Option<i64>,
    hidden_h: Vec<f32>,
    hidden_c: Vec<f32>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<(Vec<f32>, Vec<f32>)>,
    repeats: usize,
    position: usize,
    tokens: Vec<u32>,
}

impl DecoderState {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            last_label: None,
            hidden_h: vec![0.0_f32; PRED_HIDDEN],
            hidden_c: vec![0.0_f32; PRED_HIDDEN],
            prediction: None,
            prediction_hidden: None,
            repeats: 0,
            position: 0,
            tokens: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn decode_chunk(
        &mut self,
        decoder: &mut Session,
        joint: &mut Session,
        encoded: &Encoded,
    ) -> Result<()> {
        let base = self.position;
        while self.position - base < encoded.frames {
            let frame = self.position - base;
            if self.prediction.is_none() {
                let (label, h, c) = self.last_label.map_or_else(
                    || {
                        (
                            i64::from(BLANK_ID),
                            vec![0.0_f32; PRED_HIDDEN],
                            vec![0.0_f32; PRED_HIDDEN],
                        )
                    },
                    |label| (label, self.hidden_h.clone(), self.hidden_c.clone()),
                );
                let (decoded, next_h, next_c) = predict(decoder, label, &h, &c)?;
                self.prediction = Some(decoded);
                self.prediction_hidden = Some((next_h, next_c));
            }
            let current = self
                .prediction
                .as_deref()
                .ok_or_else(|| anyhow!("the predictor produced no output"))?;
            let token = joint_frame(joint, encoded, frame, current)?;

            if token == BLANK_ID {
                self.position += 1;
                self.repeats = 0;
                continue;
            }

            self.tokens.push(token);
            self.last_label = Some(i64::from(token));
            let (next_h, next_c) = self
                .prediction_hidden
                .take()
                .ok_or_else(|| anyhow!("the emitted token has no predictor state"))?;
            self.hidden_h = next_h;
            self.hidden_c = next_c;
            self.prediction = None;
            self.repeats += 1;
            if self.repeats >= MAX_SYMBOLS_PER_STEP {
                self.position += 1;
                self.repeats = 0;
            }
        }
        Ok(())
    }
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

fn predict(
    decoder: &mut Session,
    label: i64,
    hidden_h: &[f32],
    hidden_c: &[f32],
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let label = Tensor::from_array(([1_usize, 1], vec![label])).map_err(ort_error)?;
    let h = Tensor::from_array((
        [1_usize, 1, PRED_HIDDEN],
        hidden_h.to_vec().into_boxed_slice(),
    ))
    .map_err(ort_error)?;
    let c = Tensor::from_array((
        [1_usize, 1, PRED_HIDDEN],
        hidden_c.to_vec().into_boxed_slice(),
    ))
    .map_err(ort_error)?;
    let outputs = decoder
        .run(ort::inputs!["x" => label, "hi" => h, "ci" => c])
        .map_err(ort_error)
        .context("running the predictor network")?;
    let prediction_out = outputs
        .get("dec")
        .ok_or_else(|| anyhow!("the predictor did not return dec"))?
        .try_extract_tensor::<f32>()
        .map_err(ort_error)?
        .1
        .to_vec();
    let next_h = outputs
        .get("ho")
        .ok_or_else(|| anyhow!("the predictor did not return ho"))?
        .try_extract_tensor::<f32>()
        .map_err(ort_error)?
        .1
        .to_vec();
    let next_c = outputs
        .get("co")
        .ok_or_else(|| anyhow!("the predictor did not return co"))?
        .try_extract_tensor::<f32>()
        .map_err(ort_error)?
        .1
        .to_vec();
    Ok((prediction_out, next_h, next_c))
}

fn joint_frame(
    joint: &mut Session,
    encoded: &Encoded,
    frame: usize,
    prediction: &[f32],
) -> Result<u32> {
    let features = encoded
        .frame(frame)
        .ok_or_else(|| anyhow!("encoder frame {frame} is out of range"))?;
    let enc = Tensor::from_array(([1_usize, ENCODER_DIM, 1], features.into_boxed_slice()))
        .map_err(ort_error)?;
    let dec = Tensor::from_array((
        [1_usize, PRED_HIDDEN, 1],
        prediction.to_vec().into_boxed_slice(),
    ))
    .map_err(ort_error)?;
    let outputs = joint
        .run(ort::inputs!["enc" => enc, "dec" => dec])
        .map_err(ort_error)
        .context("running the joint network")?;
    let logits = outputs
        .get("joint")
        .ok_or_else(|| anyhow!("the joint network did not return joint"))?
        .try_extract_tensor::<f32>()
        .map_err(ort_error)?
        .1;
    let row = logits
        .get(..NUM_CLASSES)
        .ok_or_else(|| anyhow!("the joint produced only {} logits", logits.len()))?;
    argmax(row)
}

fn argmax(values: &[f32]) -> Result<u32> {
    let (index, _) = values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .ok_or_else(|| anyhow!("cannot take the argmax of an empty slice"))?;
    u32::try_from(index).map_err(|error| anyhow!("{error}"))
}
