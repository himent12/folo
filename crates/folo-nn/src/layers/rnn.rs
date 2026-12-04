//! Recurrent cells for RSSM / state-space world models ([`GRUCell`], [`NormGRUCell`]).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};

use crate::layers::norm::LayerNorm;
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

/// Default update-gate bias for [`NormGRUCell`] (`-1.0`, DreamerV3 convention favouring state retention).
pub const DEFAULT_NORM_GRU_UPDATE_BIAS: f32 = -1.0;

fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

fn resolve_hidden(op: &str, x: &Tensor, h: Option<&Tensor>, batch: usize, hidden: usize) -> Result<Tensor> {
    match h {
        Some(h) => {
            let (bh, dh) = h.dims2().map_err(|_| {
                Error::Invalid(format!("{op}: hidden state must be [B, hidden_size], got {:?}", h.dims()))
            })?;
            if bh != batch || dh != hidden {
                return Err(Error::Invalid(format!(
                    "{op}: hidden state {:?} does not match [{batch}, {hidden}]",
                    h.dims()
                )));
            }
            if h.device() != x.device() {
                return Err(Error::Invalid(format!(
                    "{op}: hidden state device {:?} does not match input device {:?}",
                    h.device(),
                    x.device()
                )));
            }
            Ok(h.clone())
        }
        None => Ok(Tensor::zeros_with([batch, hidden], x.dtype(), x.device())?),
    }
}

/// Standard Gated Recurrent Unit cell (`step(&x, h) -> h_next`).
///
/// Follows PyTorch's `GRUCell` equations:
/// `r = sigmoid(ih_r + hh_r)`, `z = sigmoid(ih_z + hh_z)`, `n = tanh(ih_n + r * hh_n)`,
/// `h' = (1 - z) * n + z * h`.
///
/// Tensor names: `ih.weight`, `ih.bias`, `hh.weight`, `hh.bias`.
pub struct GRUCell {
    /// Input-to-hidden projection `input_size -> 3 * hidden_size`.
    pub ih: Linear,
    /// Hidden-to-hidden projection `hidden_size -> 3 * hidden_size`.
    pub hh: Linear,
    input_size: usize,
    hidden_size: usize,
}

impl GRUCell {
    /// Create a [`GRUCell`] with input dimension `input_size` and state dimension `hidden_size`.
    pub fn new(input_size: usize, hidden_size: usize, rng: &mut Rng) -> Result<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(Error::Invalid(format!(
                "GRUCell: input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        let gates = hidden_size
            .checked_mul(3)
            .ok_or_else(|| Error::Invalid("GRUCell: 3 * hidden_size overflow".into()))?;
        let ih = Linear::new(input_size, gates, true, rng);
        let hh = Linear::new(hidden_size, gates, true, rng);
        Ok(Self { ih, hh, input_size, hidden_size })
    }

    /// Construct from explicit `ih` and `hh` linear projections.
    pub fn from_linears(ih: Linear, hh: Linear) -> Result<Self> {
        let (ih_out, input_size) = ih.weight.dims2()?;
        let (hh_out, hidden_size) = hh.weight.dims2()?;
        let gates = hidden_size
            .checked_mul(3)
            .ok_or_else(|| Error::Invalid("GRUCell: 3 * hidden_size overflow".into()))?;
        if input_size == 0 || hidden_size == 0 || ih_out != gates || hh_out != gates {
            return Err(Error::Invalid(format!(
                "GRUCell: incompatible linear shapes ih={:?}, hh={:?}",
                ih.weight.dims(),
                hh.weight.dims()
            )));
        }
        Ok(Self { ih, hh, input_size, hidden_size })
    }

    /// Input feature dimension.
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    /// Hidden state dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Advance the GRU cell by one step for `x` (`[B, input_size]`) and optional `h` (`[B, hidden_size]`).
    /// When `h` is `None`, the initial state defaults to zeros matching `x`'s dtype and device.
    pub fn step(&self, x: &Tensor, h: Option<&Tensor>) -> Result<Tensor> {
        let (b, inp) = x.dims2().map_err(|_| {
            Error::Invalid(format!("GRUCell::step: input must be [B, input_size], got {:?}", x.dims()))
        })?;
        if inp != self.input_size {
            return Err(Error::Invalid(format!(
                "GRUCell::step: input has dim {inp}, expected {}",
                self.input_size
            )));
        }
        let h_cur = resolve_hidden("GRUCell::step", x, h, b, self.hidden_size)?;
        let hs = self.hidden_size;

        let gi = self.ih.forward(x)?;
        let h_in = match_dtype(&h_cur, x.dtype())?;
        let gh = self.hh.forward(&h_in)?;
        let dt = gi.dtype();
        let gh = match_dtype(&gh, dt)?;

        let ir = gi.narrow(1, 0, hs)?;
        let iz = gi.narrow(1, hs, hs)?;
        let in_ = gi.narrow(1, 2 * hs, hs)?;

        let hr = gh.narrow(1, 0, hs)?;
        let hz = gh.narrow(1, hs, hs)?;
        let hn = gh.narrow(1, 2 * hs, hs)?;

        let r = ir.add(&hr)?.sigmoid()?;
        let z = iz.add(&hz)?.sigmoid()?;
        let n = in_.add(&r.mul(&hn)?)?.tanh()?;

        let h_matched = match_dtype(&h_cur, dt)?;
        Ok(z.rsub_scalar(1.0)?.mul(&n)?.add(&z.mul(&h_matched)?)?)
    }
}

impl Module for GRUCell {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("ih", &self.ih);
        f("hh", &self.hh);
    }
}

/// DreamerV3-style `LayerNorm`-stabilised GRU cell (`step(&x, h) -> h_next`).
///
/// Concatenates `[x, h]`, projects via bias-free `Linear(input_size + hidden_size, 3 * hidden_size)`, applies
/// [`LayerNorm`] to the gate pre-activations, and computes:
/// `r = sigmoid(reset)`, `cand = tanh(r * cand_pre)`, `u = sigmoid(update + update_bias)`,
/// `h' = u * cand + (1 - u) * h`.
///
/// Tensor names: `proj.weight`, `norm.weight`, `norm.bias`.
pub struct NormGRUCell {
    /// Bias-free joint projection `(input_size + hidden_size) -> 3 * hidden_size`.
    pub proj: Linear,
    /// `LayerNorm` over the `3 * hidden_size` gate pre-activations.
    pub norm: LayerNorm,
    /// Additive bias on the update gate before sigmoid (default `-1.0`).
    pub update_bias: f32,
    input_size: usize,
    hidden_size: usize,
}

impl NormGRUCell {
    /// Create a [`NormGRUCell`] with DreamerV3's default `update_bias = -1.0`.
    pub fn new(input_size: usize, hidden_size: usize, rng: &mut Rng) -> Result<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(Error::Invalid(format!(
                "NormGRUCell: input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        let in_total = input_size
            .checked_add(hidden_size)
            .ok_or_else(|| Error::Invalid("NormGRUCell: input_size + hidden_size overflow".into()))?;
        let gates = hidden_size
            .checked_mul(3)
            .ok_or_else(|| Error::Invalid("NormGRUCell: 3 * hidden_size overflow".into()))?;
        let proj = Linear::new(in_total, gates, false, rng);
        let norm = LayerNorm::new(gates)?;
        Ok(Self { proj, norm, update_bias: DEFAULT_NORM_GRU_UPDATE_BIAS, input_size, hidden_size })
    }

    /// Set the update-gate additive bias (must be finite).
    pub fn update_bias(mut self, bias: f32) -> Result<Self> {
        if !bias.is_finite() {
            return Err(Error::Invalid(format!("NormGRUCell: update_bias must be finite, got {bias}")));
        }
        self.update_bias = bias;
        Ok(self)
    }

    /// Construct from explicit `proj` and `norm` sub-layers.
    pub fn from_parts(
        input_size: usize,
        hidden_size: usize,
        proj: Linear,
        norm: LayerNorm,
        update_bias: f32,
    ) -> Result<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(Error::Invalid(format!(
                "NormGRUCell: input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        if !update_bias.is_finite() {
            return Err(Error::Invalid(format!(
                "NormGRUCell: update_bias must be finite, got {update_bias}"
            )));
        }
        let in_total = input_size
            .checked_add(hidden_size)
            .ok_or_else(|| Error::Invalid("NormGRUCell: input_size + hidden_size overflow".into()))?;
        let gates = hidden_size
            .checked_mul(3)
            .ok_or_else(|| Error::Invalid("NormGRUCell: 3 * hidden_size overflow".into()))?;
        if proj.weight.dims() != [gates, in_total] {
            return Err(Error::Invalid(format!(
                "NormGRUCell: proj weight {:?} does not match [{gates}, {in_total}]",
                proj.weight.dims()
            )));
        }
        if norm.dim() != gates {
            return Err(Error::Invalid(format!("NormGRUCell: norm dim {} != {gates}", norm.dim())));
        }
        Ok(Self { proj, norm, update_bias, input_size, hidden_size })
    }

    /// Input feature dimension.
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    /// Hidden state dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Advance the normalised GRU cell by one step for `x` (`[B, input_size]`) and optional `h`
    /// (`[B, hidden_size]`).
    pub fn step(&self, x: &Tensor, h: Option<&Tensor>) -> Result<Tensor> {
        let (b, inp) = x.dims2().map_err(|_| {
            Error::Invalid(format!("NormGRUCell::step: input must be [B, input_size], got {:?}", x.dims()))
        })?;
        if inp != self.input_size {
            return Err(Error::Invalid(format!(
                "NormGRUCell::step: input has dim {inp}, expected {}",
                self.input_size
            )));
        }
        let h_cur = resolve_hidden("NormGRUCell::step", x, h, b, self.hidden_size)?;
        let hs = self.hidden_size;

        let h_for_cat = match_dtype(&h_cur, x.dtype())?;
        let xh = Tensor::cat(&[x, &h_for_cat], 1)?;
        let gates = self.norm.forward(&self.proj.forward(&xh)?)?;
        let dt = gates.dtype();

        let r_pre = gates.narrow(1, 0, hs)?;
        let c_pre = gates.narrow(1, hs, hs)?;
        let u_pre = gates.narrow(1, 2 * hs, hs)?;

        let r = r_pre.sigmoid()?;
        let c = r.mul(&c_pre)?.tanh()?;
        let u = if self.update_bias == 0.0 {
            u_pre.sigmoid()?
        } else {
            u_pre.add_scalar(self.update_bias)?.sigmoid()?
        };

        let h_matched = match_dtype(&h_cur, dt)?;
        Ok(u.mul(&c)?.add(&u.rsub_scalar(1.0)?.mul(&h_matched)?)?)
    }
}

impl Module for NormGRUCell {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
        f("norm", &self.norm);
    }
}
