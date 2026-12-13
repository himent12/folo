//! Recurrent cells for RSSM / state-space world models ([`GRUCell`], [`NormGRUCell`]).

use folo_core::Tensor;
use folo_core::rng::Rng;

use crate::layers::match_dtype;
use crate::layers::norm::LayerNorm;
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

/// Default update-gate bias for [`NormGRUCell`] (`-1.0`, DreamerV3 convention favouring state retention).
pub const DEFAULT_NORM_GRU_UPDATE_BIAS: f32 = -1.0;

fn check_gru_dims(op: &str, input_size: usize, hidden_size: usize) -> Result<usize> {
    if input_size == 0 || hidden_size == 0 {
        return Err(Error::Invalid(format!(
            "{op}: input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
        )));
    }
    hidden_size.checked_mul(3).ok_or_else(|| Error::Invalid(format!("{op}: 3 * hidden_size overflow")))
}

fn prepare_step(
    op: &str,
    x: &Tensor,
    h: Option<&Tensor>,
    input_size: usize,
    hidden_size: usize,
) -> Result<Tensor> {
    let (batch, inp) = x
        .dims2()
        .map_err(|_| Error::Invalid(format!("{op}: input must be [B, input_size], got {:?}", x.dims())))?;
    if inp != input_size {
        return Err(Error::Invalid(format!("{op}: input has dim {inp}, expected {input_size}")));
    }
    match h {
        Some(h) => {
            let (bh, dh) = h.dims2().map_err(|_| {
                Error::Invalid(format!("{op}: hidden state must be [B, hidden_size], got {:?}", h.dims()))
            })?;
            if bh != batch || dh != hidden_size {
                return Err(Error::Invalid(format!(
                    "{op}: hidden state {:?} does not match [{batch}, {hidden_size}]",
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
        None => Ok(Tensor::zeros_with([batch, hidden_size], x.dtype(), x.device())?),
    }
}

fn split3(t: &Tensor, hs: usize) -> Result<(Tensor, Tensor, Tensor)> {
    Ok((t.narrow(1, 0, hs)?, t.narrow(1, hs, hs)?, t.narrow(1, 2 * hs, hs)?))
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
        let gates = check_gru_dims("GRUCell", input_size, hidden_size)?;
        Ok(Self {
            ih: Linear::new(input_size, gates, true, rng),
            hh: Linear::new(hidden_size, gates, true, rng),
            input_size,
            hidden_size,
        })
    }

    /// Construct from explicit `ih` and `hh` linear projections.
    pub fn from_linears(ih: Linear, hh: Linear) -> Result<Self> {
        let ((ih_out, input_size), (hh_out, hidden_size)) = (ih.weight.dims2()?, hh.weight.dims2()?);
        let gates = check_gru_dims("GRUCell", input_size, hidden_size)?;
        if ih_out != gates || hh_out != gates {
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
        let h_cur = prepare_step("GRUCell::step", x, h, self.input_size, self.hidden_size)?;
        let gi = self.ih.forward(x)?;
        let dt = gi.dtype();
        let gh = match_dtype(&self.hh.forward(&match_dtype(&h_cur, x.dtype())?)?, dt)?;
        let ((ir, iz, in_), (hr, hz, hn)) = (split3(&gi, self.hidden_size)?, split3(&gh, self.hidden_size)?);
        let r = ir.add(&hr)?.sigmoid()?;
        let z = iz.add(&hz)?.sigmoid()?;
        let n = in_.add(&r.mul(&hn)?)?.tanh()?;
        Ok(z.rsub_scalar(1.0)?.mul(&n)?.add(&z.mul(&match_dtype(&h_cur, dt)?)?)?)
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
    fn check_dims(input_size: usize, hidden_size: usize) -> Result<(usize, usize)> {
        let gates = check_gru_dims("NormGRUCell", input_size, hidden_size)?;
        let in_total = input_size
            .checked_add(hidden_size)
            .ok_or_else(|| Error::Invalid("NormGRUCell: input_size + hidden_size overflow".into()))?;
        Ok((in_total, gates))
    }

    /// Create a [`NormGRUCell`] with DreamerV3's default `update_bias = -1.0`.
    pub fn new(input_size: usize, hidden_size: usize, rng: &mut Rng) -> Result<Self> {
        let (in_total, gates) = Self::check_dims(input_size, hidden_size)?;
        Ok(Self {
            proj: Linear::new(in_total, gates, false, rng),
            norm: LayerNorm::new(gates)?,
            update_bias: DEFAULT_NORM_GRU_UPDATE_BIAS,
            input_size,
            hidden_size,
        })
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
        let (in_total, gates) = Self::check_dims(input_size, hidden_size)?;
        if !update_bias.is_finite() {
            return Err(Error::Invalid(format!(
                "NormGRUCell: update_bias must be finite, got {update_bias}"
            )));
        }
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
        let h_cur = prepare_step("NormGRUCell::step", x, h, self.input_size, self.hidden_size)?;
        let xh = Tensor::cat(&[x, &match_dtype(&h_cur, x.dtype())?], 1)?;
        let gates = self.norm.forward(&self.proj.forward(&xh)?)?;
        let (r_pre, c_pre, u_pre) = split3(&gates, self.hidden_size)?;
        let r = r_pre.sigmoid()?;
        let c = r.mul(&c_pre)?.tanh()?;
        let u = if self.update_bias == 0.0 {
            u_pre.sigmoid()?
        } else {
            u_pre.add_scalar(self.update_bias)?.sigmoid()?
        };
        Ok(u.mul(&c)?.add(&u.rsub_scalar(1.0)?.mul(&match_dtype(&h_cur, gates.dtype())?)?)?)
    }
}

impl Module for NormGRUCell {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
        f("norm", &self.norm);
    }
}
