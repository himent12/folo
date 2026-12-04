//! Token lookup ([`Embedding`]) and sinusoidal timestep ([`SinusoidalTimeEmbedding`]) embeddings.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};

use crate::init;
use crate::module::{Forward, Module, TensorKind};
use crate::{Error, Result};

/// Standard deviation used by [`Embedding::new`] (`N(0, 0.02²)`).
pub const EMBEDDING_INIT_STD: f64 = 0.02;
/// Default maximum period for [`SinusoidalTimeEmbedding`] (`10_000.0`).
pub const DEFAULT_MAX_PERIOD: f32 = 10_000.0;

/// Discrete lookup table mapping integer indices (`I64` or `U32`) of shape `[...]` to `[..., embedding_dim]`.
///
/// Tensor name: `weight`.
pub struct Embedding {
    /// Lookup table of shape `[num_embeddings, embedding_dim]`.
    pub weight: Tensor,
}

impl Embedding {
    /// Create a table of `num_embeddings` vectors of length `embedding_dim`, initialised from
    /// `N(0, 0.02²)` ([`EMBEDDING_INIT_STD`]).
    pub fn new(num_embeddings: usize, embedding_dim: usize, rng: &mut Rng) -> Result<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(Error::Invalid(format!(
                "Embedding: num_embeddings ({num_embeddings}) and embedding_dim ({embedding_dim}) must be > 0"
            )));
        }
        let weight = init::normal([num_embeddings, embedding_dim], EMBEDDING_INIT_STD, rng).requires_grad_();
        Ok(Self { weight })
    }

    /// Wrap an existing `[num_embeddings, embedding_dim]` floating-point weight tensor.
    pub fn from_tensor(weight: Tensor) -> Result<Self> {
        let (v, d) = weight.dims2().map_err(|_| {
            Error::Invalid(format!(
                "Embedding: weight must be [num_embeddings, embedding_dim], got {:?}",
                weight.dims()
            ))
        })?;
        if v == 0 || d == 0 {
            return Err(Error::Invalid(format!("Embedding: weight dims [{v}, {d}] must be non-zero")));
        }
        if !weight.dtype().is_float() {
            return Err(Error::Invalid(format!(
                "Embedding: weight must be floating-point, got {}",
                weight.dtype()
            )));
        }
        Ok(Self { weight })
    }

    /// Number of entries in the table (`V`).
    pub fn num_embeddings(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Output vector dimension (`D`).
    pub fn embedding_dim(&self) -> usize {
        self.weight.dims()[1]
    }
}

impl Module for Embedding {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("weight", &self.weight, TensorKind::Parameter);
    }
}

impl Forward for Embedding {
    fn forward(&self, indices: &Tensor) -> Result<Tensor> {
        if !matches!(indices.dtype(), DType::I64 | DType::U32) {
            return Err(Error::Invalid(format!(
                "Embedding: indices must be I64 or U32, got {}",
                indices.dtype()
            )));
        }
        let mut out_shape = indices.dims().to_vec();
        out_shape.push(self.embedding_dim());
        let flat = indices.reshape([indices.numel()])?;
        // `index_select_backward` requires F32 gradients on both CPU and GPU; gather through F32 when
        // differentiating a trainable F16 table and cast the result back to F16.
        let selected = if self.weight.dtype() == DType::F16
            && self.weight.requires_grad()
            && folo_core::is_grad_enabled()
        {
            self.weight.to_dtype(DType::F32)?.index_select(0, &flat)?.to_dtype(DType::F16)?
        } else {
            self.weight.index_select(0, &flat)?
        };
        Ok(selected.reshape(out_shape)?)
    }
}

fn build_sinusoidal_freqs(dim: usize, max_period: f32) -> Result<Tensor> {
    let half = dim / 2;
    let log_period = (max_period as f64).ln();
    let freqs: Vec<f32> =
        (0..half).map(|i| (-log_period * (i as f64) / (half as f64)).exp() as f32).collect();
    Ok(Tensor::from_vec(freqs, [half])?)
}

/// Sinusoidal timestep / scalar conditioning embedding (`[B]` or `[B, 1]` -> `[B, dim]`).
///
/// Precomputes inverse frequencies `freqs[i] = exp(-ln(max_period) * i / (dim / 2))` as a registered
/// `TensorKind::Buffer` (`"freqs"`) so moving the module to GPU performs zero host-to-device uploads during
/// [`Forward::forward`].
pub struct SinusoidalTimeEmbedding {
    /// Precomputed inverse frequencies of shape `[dim / 2]` (registered buffer `"freqs"`).
    pub freqs: Tensor,
    dim: usize,
    max_period: f32,
}

impl SinusoidalTimeEmbedding {
    /// Sinusoidal embedding of even output dimension `dim >= 2` with `max_period = 10_000.0`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim < 2 || !dim.is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "SinusoidalTimeEmbedding: dim must be even and >= 2, got {dim}"
            )));
        }
        let freqs = build_sinusoidal_freqs(dim, DEFAULT_MAX_PERIOD)?;
        Ok(Self { freqs, dim, max_period: DEFAULT_MAX_PERIOD })
    }

    /// Set the maximum period (`max_period > 0` and finite), recomputing `freqs`.
    pub fn max_period(mut self, max_period: f32) -> Result<Self> {
        if !max_period.is_finite() || max_period <= 0.0 {
            return Err(Error::Invalid(format!(
                "SinusoidalTimeEmbedding: max_period must be finite and > 0, got {max_period}"
            )));
        }
        let dev = self.freqs.device();
        let dt = self.freqs.dtype();
        let mut freqs = build_sinusoidal_freqs(self.dim, max_period)?;
        if dt != freqs.dtype() {
            freqs = freqs.to_dtype(dt)?;
        }
        if dev != freqs.device() {
            freqs = freqs.to_device(dev)?;
        }
        self.freqs = freqs;
        self.max_period = max_period;
        Ok(self)
    }

    /// Output embedding dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured maximum period.
    pub fn max_period_value(&self) -> f32 {
        self.max_period
    }
}

impl Module for SinusoidalTimeEmbedding {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("freqs", &self.freqs, TensorKind::Buffer);
    }
}

impl Forward for SinusoidalTimeEmbedding {
    fn forward(&self, t: &Tensor) -> Result<Tensor> {
        if !t.dtype().is_float() {
            return Err(Error::Invalid(format!(
                "SinusoidalTimeEmbedding: input must be floating-point, got {}",
                t.dtype()
            )));
        }
        let b = match t.dims() {
            [b] => *b,
            [b, 1] => *b,
            dims => {
                return Err(Error::Invalid(format!(
                    "SinusoidalTimeEmbedding: expected shape [B] or [B, 1], got {dims:?}"
                )));
            }
        };
        let half = self.dim / 2;
        let t_col = t.reshape([b, 1])?;
        let freqs_row = self.freqs.reshape([1, half])?;
        // Always evaluate phase multiplication and trig in F32 to preserve accuracy at large timesteps
        // (and support CPU F16 inputs where elementwise trig kernels require F32).
        let (t_in, freqs_in, out_dtype) = if t_col.dtype() == DType::F32 && freqs_row.dtype() == DType::F32 {
            (t_col, freqs_row, None)
        } else {
            let dt = t_col.dtype();
            (t_col.to_dtype(DType::F32)?, freqs_row.to_dtype(DType::F32)?, Some(dt))
        };
        let angles = t_in.mul(&freqs_in)?;
        let emb = Tensor::cat(&[angles.cos()?, angles.sin()?], 1)?;
        Ok(match out_dtype {
            Some(dt) => emb.to_dtype(dt)?,
            None => emb,
        })
    }
}
