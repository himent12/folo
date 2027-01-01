//! The quantised forward of FOLO v1 (layers 0–22) and FOLO v2-Iso (backbone + SPD-PAN neck, docs/MODEL.md
//! §9.6), written once over an executor so calibration, the fake-quant reference and the int8 plan run the same
//! graph with the same boundaries.
//!
//! Every tensor an [`Exec`] holds as an activation (`E::A`) is a quantised one: the output of a conv's epilogue
//! (activation, then the optional residual add), the stem's output, the input of each attention / hyper-context
//! output projection, and the channel slices, max pools, space-to-depth parts, and upsamples of those, which
//! keep their source's grid. What stays `f32`: the network input (unless the direct `u8` stem runs), attention
//! `qkv` / `HyperContext` `av_proj` outputs and their matmuls/softmax/FFN/`pe`, any `f32_convs` subgraph
//! (including int8 producers whose sole consumer runs in `f32`, writing `QOut::F32` directly), relocated
//! `FullPadGate` head modulation, and the head (P3, P4 and P5 are dequantised for it).

mod v2;

pub use v2::features_v2;

use std::fmt::Write as _;

use folo_core::Tensor;
use folo_nn::{ConvBnAct, Forward, Result};

use crate::model::FoloModel;
use crate::model::blocks::{Attention, Bottleneck, C2Psa, C3k, C3k2, C3k2Block, PsaBlock, Sppf};
use crate::model::v2::{
    AifiBlock, AreaAttentionBlock, BirkhoffNeckMix, FullPadGate, HyperContext, StemV2, WsQARepConv3x3,
};

/// The ops of the quantised graph. Names are the conv's `.folo` prefix (`backbone.stage2.cv1`), or that of the
/// `proj` conv plus `.in` for its quantised input; they identify a boundary's range in a [`super::Calibration`].
pub trait Exec {
    /// A quantised activation.
    type A;

    /// The stem: an `f32` or direct `u8` conv of the network input, quantised in its epilogue.
    fn stem(&mut self, name: &str, conv: &ConvBnAct, x: &Tensor) -> Result<Self::A>;
    /// FOLO v2 stem (`SPD(2×2) + Conv1×1(12 → c0)` or `Conv3×3 s=2`).
    fn stem_v2(&mut self, name: &str, stem: &StemV2, x: &Tensor) -> Result<Self::A> {
        if !stem.spd {
            self.stem(name, &stem.conv, x)
        } else {
            let s = crate::model::v2::space_to_depth_2x2(x)?;
            self.stem(name, &stem.conv, &s)
        }
    }
    /// `q(act(conv(cat(parts))) + residual)`: a conv over the channel concatenation of `parts`, each part on its
    /// own grid, with the residual (on its own grid) added after the activation.
    fn conv(
        &mut self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&Self::A],
        res: Option<&Self::A>,
    ) -> Result<Self::A>;
    /// Like [`Exec::conv`], when every downstream consumer of this conv's output already runs in `f32`: an int8
    /// conv may write `f32` directly (`QOut::F32`) instead of requantising to `u8` and immediately dequantising.
    fn conv_f32_out(
        &mut self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&Self::A],
        res: Option<&Self::A>,
    ) -> Result<Self::A> {
        self.conv(name, conv, parts, res)
    }
    /// FOLO v2 `WS-QARepConv3x3`: runs as a fused dense `3×3` int8 conv when fused and eligible (or in `f32`
    /// otherwise), writing `QOut::F32` directly when `out_f32` is true.
    fn rep_conv(&mut self, name: &str, rep: &WsQARepConv3x3, x: &Self::A, _out_f32: bool) -> Result<Self::A> {
        let xf = self.dequantize(x)?;
        let y = rep.forward(&xf)?;
        self.quantize(name, &y)
    }
    /// `act(conv(x))` dequantised: `qkv` / `av_proj`, whose output stays `f32`.
    fn conv_f32(&mut self, name: &str, conv: &ConvBnAct, x: &Self::A) -> Result<Tensor>;
    /// Attention matmuls + positional encoding (`o + pe(v)` from `qkv`). Symbolic executors override this to
    /// avoid running `pe` (which would mutate BatchNorm running stats on unfused training-mode models).
    fn attend_and_pe(&mut self, a: &Attention, qkv: &Tensor, b: usize, h: usize, w: usize) -> Result<Tensor> {
        a.attend_and_pe(qkv, b, h, w)
    }
    /// Attention matmuls + positional encoding (`o + pe(v)` from `qkv`) directly quantised onto boundary
    /// `pin_name` when `a.proj` will actually run in int8 (`!out_f32` and matching residual dims `res_dims`);
    /// default falls back to [`Exec::attend_and_pe`] + [`Exec::quantize`].
    #[allow(clippy::too_many_arguments)]
    fn attend_and_pe_q(
        &mut self,
        a: &Attention,
        qkv: &Tensor,
        res_dims: [usize; 4],
        pin_name: &str,
        _out_f32: bool,
    ) -> Result<Self::A> {
        let [b, _, h, w] = res_dims;
        let attn_out = self.attend_and_pe(a, qkv, b, h, w)?;
        self.quantize(pin_name, &attn_out)
    }
    /// FOLO v2 `HyperContext` gather + FFN + scene pooling + broadcast from `av`. Symbolic executors override
    /// this to avoid running tensor ops during sensitivity analysis.
    fn hyper_attend_and_scene(
        &mut self,
        h_ctx: &HyperContext,
        av: &Tensor,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, Tensor)> {
        h_ctx.attend_and_scene(av, b, h, w)
    }
    /// FOLO v2 `HyperContext` gather + FFN + scene pooling + broadcast directly quantised onto boundary
    /// `pin_name` when `h_ctx.out_proj` will actually run in int8 (`!out_f32` and matching residual dims
    /// `res_dims`); default falls back to [`Exec::hyper_attend_and_scene`] + [`Exec::quantize`].
    #[allow(clippy::too_many_arguments)]
    fn hyper_attend_and_scene_q(
        &mut self,
        h_ctx: &HyperContext,
        av: &Tensor,
        res_dims: [usize; 4],
        pin_name: &str,
        _out_f32: bool,
    ) -> Result<(Self::A, Tensor)> {
        let [b, _, h, w] = res_dims;
        let (y_ctx, g_scene) = self.hyper_attend_and_scene(h_ctx, av, b, h, w)?;
        let pin = self.quantize(pin_name, &y_ctx)?;
        Ok((pin, g_scene))
    }
    /// FOLO v2 P4 `AreaAttentionBlock` executed in `f32`, re-quantised onto `boundary`.
    fn area_attn_f32(&mut self, block: &AreaAttentionBlock, x: &Self::A, boundary: &str) -> Result<Self::A> {
        let xf = self.dequantize(x)?;
        let y = block.forward(&xf)?;
        self.quantize(boundary, &y)
    }
    /// FOLO v2 P5 `AifiBlock` stack executed in `f32`, re-quantised onto `boundary`.
    fn aifi_f32(&mut self, blocks: &[AifiBlock], x: &Self::A, boundary: &str) -> Result<Self::A> {
        let mut t = self.dequantize(x)?;
        for blk in blocks {
            t = blk.forward(&t)?;
        }
        self.quantize(boundary, &t)
    }
    /// FOLO v2 relocated `FullPadGate` modulation on `f32` head inputs (`P3_head`/`P4_head`).
    fn fullpad_gate(&mut self, gate: &FullPadGate, feat: &Tensor, g_scene: &Tensor) -> Result<Tensor> {
        gate.forward(feat, g_scene)
    }
    /// Fused dequantisation + relocated `FullPadGate` modulation (`P3_head`/`P4_head`): avoids allocating and
    /// writing an intermediate un-modulated `f32` feature tensor when `x` is materialised `u8` C4.
    fn dequantize_fullpad_gate(
        &mut self,
        x: &Self::A,
        gate: &FullPadGate,
        g_scene: &Tensor,
    ) -> Result<Tensor> {
        let raw = self.dequantize(x)?;
        self.fullpad_gate(gate, &raw, g_scene)
    }
    /// Fused `FullPadGate × BirkhoffNeckMix` dequantisation over raw `[out3_raw, out4_raw]` and `f32` `out5`:
    /// folds `g_pad * g_mhc` directly into per-channel C4 dequantisation scales with zero extra memory pass.
    #[allow(clippy::too_many_arguments)]
    fn finalize_v2_head_inputs(
        &mut self,
        out3_raw: &Self::A,
        out4_raw: &Self::A,
        out5: Tensor,
        pad_p3: Option<&FullPadGate>,
        pad_p4: Option<&FullPadGate>,
        mhc_mix: &BirkhoffNeckMix,
        g_scene: &Tensor,
    ) -> Result<[Tensor; 3]> {
        let p3 = match pad_p3 {
            Some(gate) => self.dequantize_fullpad_gate(out3_raw, gate, g_scene)?,
            None => self.dequantize(out3_raw)?,
        };
        let p4 = match pad_p4 {
            Some(gate) => self.dequantize_fullpad_gate(out4_raw, gate, g_scene)?,
            None => self.dequantize(out4_raw)?,
        };
        mhc_mix.forward([p3, p4, out5])
    }
    /// `act(conv(cat(parts)))` directly as `f32`: used for the head-only P5 output (`neck.out5.cv2`) so an int8
    /// conv writes `f32` directly without a `u8` round-trip, and an `f32` conv skips requantisation.
    fn conv_out_f32(&mut self, name: &str, conv: &ConvBnAct, parts: &[&Self::A]) -> Result<Tensor> {
        let y = self.conv(name, conv, parts, None)?;
        self.dequantize(&y)
    }
    /// Hint that `x` will be consumed in `f32` more than once (e.g. a residual bottleneck whose `cv1` and
    /// `cv2` both run in `f32`). Executors backed by quantised storage may return an `f32`-backed activation so
    /// the shared input is dequantised once rather than twice.
    fn materialize_f32(&mut self, _x: &Self::A) -> Result<Option<Self::A>> {
        Ok(None)
    }
    /// Quantise an `f32` tensor onto the grid of `name` (may be deferred until an int8 consumer reads it).
    fn quantize(&mut self, name: &str, x: &Tensor) -> Result<Self::A>;
    /// The `f32` values of an activation.
    fn dequantize(&mut self, x: &Self::A) -> Result<Tensor>;
    /// Channels `start..start + len` (same grid).
    fn narrow(&mut self, x: &Self::A, start: usize, len: usize) -> Result<Self::A>;
    /// `k × k` max pool, stride 1, padding `k / 2` (same grid).
    fn max_pool(&mut self, x: &Self::A, k: usize) -> Result<Self::A>;
    /// Three chained `k × k` max pools for `SPPF` (`y1 = pool(y0)`, `y2 = pool(y1)`, `y3 = pool(y2)`),
    /// keeping the same grid; executors may fuse all three stages per C4 group in L1 cache.
    fn sppf_pools(&mut self, y0: &Self::A, k: usize) -> Result<[Self::A; 3]> {
        let y1 = self.max_pool(y0, k)?;
        let y2 = self.max_pool(&y1, k)?;
        let y3 = self.max_pool(&y2, k)?;
        Ok([y1, y2, y3])
    }
    /// Nearest-neighbour upsample by 2 (same grid).
    fn upsample2(&mut self, x: &Self::A) -> Result<Self::A>;
    /// Nearest-neighbour upsample by 2 with a hint of whether the downstream consumer runs in `f32`: when
    /// `consumer_is_f32` is `false` and `x` is deferred `f32`, an executor may quantise `x` at `(h, w)` first
    /// (4× less quantisation work and exact bit-for-bit codes) before running `q8::upsample2`.
    fn upsample2_for(&mut self, x: &Self::A, _consumer_is_f32: bool) -> Result<Self::A> {
        self.upsample2(x)
    }
    /// Lossless `2×2` space-to-depth split into its 4 spatial phase parts `[tl, tr, bl, br]` (`[N, C, H/2, W/2]`
    /// each, keeping `x`'s exact per-channel grids), with a hint of whether the downstream `p2_proj` runs in
    /// `f32`.
    fn space_to_depth2_parts(&mut self, x: &Self::A, _consumer_is_f32: bool) -> Result<[Self::A; 4]> {
        let _ = x;
        Err(folo_nn::Error::Invalid("space_to_depth2_parts not implemented for this Exec".into()))
    }
    /// Hint to materialise a deferred `f32` activation to `u8` once before multiple int8 consumers (such as
    /// `narrow` + `cv2`, or `SPPF`'s 3 chained `max_pool`s) read it, avoiding redundant quantisation passes.
    fn ensure_u8(&mut self, _x: &Self::A) -> Result<()> {
        Ok(())
    }
    /// Whether `conv` named `name` will execute in `f32` (either listed in `f32_convs` or statically ineligible
    /// for the int8 kernel). Used to avoid redundant `u8 <-> f32` round-trips at int8-to-f32 boundaries.
    fn wants_f32(&self, _name: &str, _conv: &ConvBnAct) -> bool {
        false
    }
    /// Whether `rep` (`WsQARepConv3x3`) named `name` will execute in `f32`.
    fn wants_f32_rep(&self, _name: &str, _rep: &WsQARepConv3x3) -> bool {
        false
    }
    /// `[N, C, H, W]` of an activation.
    fn dims(&self, x: &Self::A) -> [usize; 4];
}

/// Reusable dotted path buffer (`backbone.stage4.block0.block1.cv2`, ≤ 48 bytes) eliminating ~75 `format!`
/// heap allocations per forward pass.
pub(super) struct NameBuf(String);

impl NameBuf {
    pub(super) fn new() -> Self {
        Self(String::with_capacity(64))
    }

    #[inline]
    pub(super) fn set(&mut self, s: &str) {
        self.0.clear();
        self.0.push_str(s);
    }

    #[inline]
    pub(super) fn with_field<R>(&mut self, field: &str, f: impl FnOnce(&mut Self) -> R) -> R {
        let len = self.0.len();
        self.0.push('.');
        self.0.push_str(field);
        let r = f(self);
        self.0.truncate(len);
        r
    }

    #[inline]
    fn with_indexed<R>(&mut self, prefix: &str, idx: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        let len = self.0.len();
        let _ = write!(self.0, "{prefix}{idx}");
        let r = f(self);
        self.0.truncate(len);
        r
    }

    #[inline]
    pub(super) fn with_block<R>(&mut self, idx: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        self.with_indexed(".block", idx, f)
    }

    #[inline]
    pub(super) fn with_rep<R>(&mut self, idx: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        self.with_indexed(".rep", idx, f)
    }

    #[inline]
    pub(super) fn wants_f32_field<E: Exec>(&mut self, e: &E, field: &str, conv: &ConvBnAct) -> bool {
        self.with_field(field, |nb| e.wants_f32(&nb.0, conv))
    }

    #[inline]
    pub(super) fn run_conv_field<E: Exec>(
        &mut self,
        e: &mut E,
        field: &str,
        conv: &ConvBnAct,
        parts: &[&E::A],
        res: Option<&E::A>,
        out_f32: bool,
    ) -> Result<E::A> {
        self.with_field(field, |nb| run_conv(e, &nb.0, conv, parts, res, out_f32))
    }

    #[inline]
    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// Stack-backed container for `C3k2` inner-block outputs (`<= 8` blocks covers every standard FOLO scale
/// `n/s/m/l/x` with zero heap allocation; falls back to `Vec` for deeper custom graphs).
enum BlockOuts<A> {
    Inline { items: [Option<A>; 8], len: usize },
    Heap(Vec<A>),
}

impl<A> BlockOuts<A> {
    fn with_capacity(cap: usize) -> Self {
        if cap <= 8 {
            BlockOuts::Inline { items: [const { None }; 8], len: 0 }
        } else {
            BlockOuts::Heap(Vec::with_capacity(cap))
        }
    }

    fn push(&mut self, val: A) {
        match self {
            BlockOuts::Inline { items, len } => {
                items[*len] = Some(val);
                *len += 1;
            }
            BlockOuts::Heap(v) => v.push(val),
        }
    }

    fn last(&self) -> Option<&A> {
        match self {
            BlockOuts::Inline { items, len } => (*len > 0).then(|| items[*len - 1].as_ref()).flatten(),
            BlockOuts::Heap(v) => v.last(),
        }
    }

    fn len(&self) -> usize {
        match self {
            BlockOuts::Inline { len, .. } => *len,
            BlockOuts::Heap(v) => v.len(),
        }
    }

    fn get(&self, idx: usize) -> &A {
        match self {
            BlockOuts::Inline { items, .. } => items[idx].as_ref().expect("inline block out"),
            BlockOuts::Heap(v) => &v[idx],
        }
    }
}

/// Dispatch `conv` or `conv_f32_out` depending on whether every consumer of its output runs in `f32`.
#[inline]
pub(super) fn run_conv<E: Exec>(
    e: &mut E,
    name: &str,
    conv: &ConvBnAct,
    parts: &[&E::A],
    res: Option<&E::A>,
    out_f32: bool,
) -> Result<E::A> {
    if out_f32 { e.conv_f32_out(name, conv, parts, res) } else { e.conv(name, conv, parts, res) }
}

/// Whether all entry consumers of `bt` (at current `nb` prefix) run in `f32`.
fn bottleneck_entry_is_f32<E: Exec>(e: &E, nb: &mut NameBuf, bt: &Bottleneck) -> bool {
    nb.wants_f32_field(e, "cv1", &bt.cv1) && (!bt.residual || nb.wants_f32_field(e, "cv2", &bt.cv2))
}

/// Whether all entry consumers of `blk` (at current `nb` prefix) run in `f32`.
fn block_entry_is_f32<E: Exec>(e: &E, nb: &mut NameBuf, blk: &C3k2Block) -> bool {
    match blk {
        C3k2Block::Bottleneck(bt) => bottleneck_entry_is_f32(e, nb, bt),
        C3k2Block::C3k(ck) => nb.wants_f32_field(e, "cv1", &ck.cv1) && nb.wants_f32_field(e, "cv2", &ck.cv2),
    }
}

fn bottleneck<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &Bottleneck, x: &E::A, out_f32: bool) -> Result<E::A> {
    let cv1_f32 = nb.wants_f32_field(e, "cv1", &b.cv1);
    let cv2_f32 = nb.wants_f32_field(e, "cv2", &b.cv2);
    let cached = if b.residual && cv1_f32 && cv2_f32 { e.materialize_f32(x)? } else { None };
    let x_ref = cached.as_ref().unwrap_or(x);
    let y = nb.run_conv_field(e, "cv1", &b.cv1, &[x_ref], None, cv2_f32)?;
    nb.run_conv_field(e, "cv2", &b.cv2, &[&y], b.residual.then_some(x_ref), out_f32)
}

fn c3k<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &C3k, x: &E::A, out_f32: bool) -> Result<E::A> {
    let cv3_f32 = nb.wants_f32_field(e, "cv3", &b.cv3);
    let cv1_out_f32 = b
        .blocks
        .items()
        .first()
        .map_or(cv3_f32, |first| nb.with_block(0, |nb| bottleneck_entry_is_f32(e, nb, first)));
    let mut a = nb.run_conv_field(e, "cv1", &b.cv1, &[x], None, cv1_out_f32)?;

    let n_blocks = b.blocks.len();
    for (j, blk) in b.blocks.iter().enumerate() {
        let next_f32 = if j + 1 < n_blocks {
            nb.with_block(j + 1, |nb| bottleneck_entry_is_f32(e, nb, &b.blocks.items()[j + 1]))
        } else {
            cv3_f32
        };
        a = nb.with_block(j, |nb| bottleneck(e, nb, blk, &a, next_f32))?;
    }

    let c = nb.run_conv_field(e, "cv2", &b.cv2, &[x], None, cv3_f32)?;
    nb.run_conv_field(e, "cv3", &b.cv3, &[&a, &c], None, out_f32)
}

fn c3k2_with_cv2<E: Exec, R>(
    e: &mut E,
    nb: &mut NameBuf,
    b: &C3k2,
    xs: &[&E::A],
    run_cv2: impl FnOnce(&mut E, &str, &[&E::A]) -> Result<R>,
) -> Result<R> {
    csp_with_cv2(e, nb, (&b.cv1, &b.cv2), b.blocks.items(), xs, run_cv2)
}

/// A stage whose `blocks` run in a chain on the second half of `cv1`'s output. `cv2` reads that output and every block's.
pub(super) fn csp_with_cv2<E: Exec, R>(
    e: &mut E,
    nb: &mut NameBuf,
    (cv1, cv2): (&ConvBnAct, &ConvBnAct),
    blocks: &[C3k2Block],
    xs: &[&E::A],
    run_cv2: impl FnOnce(&mut E, &str, &[&E::A]) -> Result<R>,
) -> Result<R> {
    let cv2_f32 = nb.wants_f32_field(e, "cv2", cv2);
    let first_blk_f32 =
        blocks.first().is_none_or(|first| nb.with_block(0, |nb| block_entry_is_f32(e, nb, first)));

    let y = nb.run_conv_field(e, "cv1", cv1, xs, None, cv2_f32 && first_blk_f32)?;
    if !cv2_f32 {
        e.ensure_u8(&y)?;
    }

    let c = cv1.conv.config().out_channels / 2;
    let n_blocks = blocks.len();
    let mut outs = BlockOuts::with_capacity(n_blocks);
    for (j, blk) in blocks.iter().enumerate() {
        let next_f32 = cv2_f32
            && (j + 1 >= n_blocks || nb.with_block(j + 1, |nb| block_entry_is_f32(e, nb, &blocks[j + 1])));
        let first;
        let src = match outs.last() {
            Some(prev) => prev,
            None => {
                first = e.narrow(&y, c, c)?;
                &first
            }
        };
        let next = nb.with_block(j, |nb| match blk {
            C3k2Block::Bottleneck(bt) => bottleneck(e, nb, bt, src, next_f32),
            C3k2Block::C3k(ck) => c3k(e, nb, ck, src, next_f32),
        })?;
        outs.push(next);
    }

    nb.with_field("cv2", |nb| {
        if outs.len() <= 8 {
            let mut arr = [&y; 9];
            for i in 0..outs.len() {
                arr[1 + i] = outs.get(i);
            }
            run_cv2(e, nb.as_str(), &arr[..1 + outs.len()])
        } else {
            let mut parts: Vec<&E::A> = Vec::with_capacity(1 + outs.len());
            parts.push(&y);
            for i in 0..outs.len() {
                parts.push(outs.get(i));
            }
            run_cv2(e, nb.as_str(), &parts)
        }
    })
}

fn c3k2<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &C3k2, xs: &[&E::A], out_f32: bool) -> Result<E::A> {
    c3k2_with_cv2(e, nb, b, xs, |e, name, parts| run_conv(e, name, &b.cv2, parts, None, out_f32))
}

fn c3k2_f32<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &C3k2, xs: &[&E::A]) -> Result<Tensor> {
    c3k2_with_cv2(e, nb, b, xs, |e, name, parts| e.conv_out_f32(name, &b.cv2, parts))
}

pub(super) fn sppf<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &Sppf, x: &E::A, out_f32: bool) -> Result<E::A> {
    let cv2_f32 = nb.wants_f32_field(e, "cv2", &b.cv2);
    let y0 = nb.run_conv_field(e, "cv1", &b.cv1, &[x], None, cv2_f32)?;
    if !cv2_f32 {
        e.ensure_u8(&y0)?;
    }
    let [y1, y2, y3] = e.sppf_pools(&y0, b.k)?;
    nb.run_conv_field(e, "cv2", &b.cv2, &[&y0, &y1, &y2, &y3], None, out_f32)
}

fn attention<E: Exec>(e: &mut E, nb: &mut NameBuf, a: &Attention, x: &E::A, out_f32: bool) -> Result<E::A> {
    let res_dims = e.dims(x);
    let qkv = nb.with_field("qkv", |nb| e.conv_f32(nb.as_str(), &a.qkv, x))?;
    let proj_f32 = nb.wants_f32_field(e, "proj", &a.proj);
    let pin = nb.with_field("proj.in", |nb| e.attend_and_pe_q(a, &qkv, res_dims, nb.as_str(), proj_f32))?;
    nb.run_conv_field(e, "proj", &a.proj, &[&pin], Some(x), out_f32)
}

fn psa_entry_is_f32<E: Exec>(e: &E, nb: &mut NameBuf, b: &PsaBlock) -> bool {
    nb.with_field("attn", |nb| {
        nb.wants_f32_field(e, "qkv", &b.attn.qkv) && nb.wants_f32_field(e, "proj", &b.attn.proj)
    })
}

fn psa_block<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &PsaBlock, x: &E::A, out_f32: bool) -> Result<E::A> {
    let ffn1_f32 = nb.wants_f32_field(e, "ffn1", &b.ffn1);
    let ffn2_f32 = nb.wants_f32_field(e, "ffn2", &b.ffn2);
    let x1 = nb.with_field("attn", |nb| attention(e, nb, &b.attn, x, ffn1_f32 && ffn2_f32))?;
    let f = nb.run_conv_field(e, "ffn1", &b.ffn1, &[&x1], None, ffn2_f32)?;
    nb.run_conv_field(e, "ffn2", &b.ffn2, &[&f], Some(&x1), out_f32)
}

fn c2psa<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &C2Psa, x: &E::A, out_f32: bool) -> Result<E::A> {
    let cv2_f32 = nb.wants_f32_field(e, "cv2", &b.cv2);
    let first_blk_f32 =
        b.blocks.items().first().is_none_or(|first| nb.with_block(0, |nb| psa_entry_is_f32(e, nb, first)));
    let y = nb.run_conv_field(e, "cv1", &b.cv1, &[x], None, cv2_f32 && first_blk_f32)?;
    if !cv2_f32 {
        e.ensure_u8(&y)?;
    }

    let c = b.cv1.conv.config().out_channels / 2;
    let a = e.narrow(&y, 0, c)?;
    let mut t = e.narrow(&y, c, c)?;
    drop(y);

    let n_blocks = b.blocks.len();
    for (j, blk) in b.blocks.iter().enumerate() {
        let next_f32 = if j + 1 < n_blocks {
            nb.with_block(j + 1, |nb| psa_entry_is_f32(e, nb, &b.blocks.items()[j + 1]))
        } else {
            cv2_f32
        };
        t = nb.with_block(j, |nb| psa_block(e, nb, blk, &t, next_f32))?;
    }

    nb.run_conv_field(e, "cv2", &b.cv2, &[&a, &t], None, out_f32)
}

/// Layers 0–22 of `model` on `x` (`[B, 3, H, W]`, `f32`, already checked) through `e`: the head's three
/// inputs, dequantised. The same graph as `FoloModel::features`.
pub fn features<E: Exec>(model: &FoloModel, e: &mut E, x: &Tensor) -> Result<[Tensor; 3]> {
    let (bb, nk) = (&model.backbone, &model.neck);
    let mut nb = NameBuf::new();
    let down = |e: &mut E, name, conv, inp: &E::A, next_f32| run_conv(e, name, conv, &[inp], None, next_f32);
    let stage = |e: &mut E, nb: &mut NameBuf, name, blk, xs: &[&E::A], next_f32| {
        nb.set(name);
        c3k2(e, nb, blk, xs, next_f32)
    };

    let mut y = e.stem("backbone.stem", &bb.stem, x)?;
    y = down(e, "backbone.down2", &bb.down2, &y, e.wants_f32("backbone.stage2.cv1", &bb.stage2.cv1))?;
    y = stage(e, &mut nb, "backbone.stage2", &bb.stage2, &[&y], e.wants_f32("backbone.down3", &bb.down3))?;
    y = down(e, "backbone.down3", &bb.down3, &y, e.wants_f32("backbone.stage3.cv1", &bb.stage3.cv1))?;

    let x4_f32 = e.wants_f32("backbone.down4", &bb.down4) && e.wants_f32("neck.out3.cv1", &nk.out3.cv1);
    let x4 = stage(e, &mut nb, "backbone.stage3", &bb.stage3, &[&y], x4_f32)?;
    y = down(e, "backbone.down4", &bb.down4, &x4, e.wants_f32("backbone.stage4.cv1", &bb.stage4.cv1))?;

    let x6_f32 = e.wants_f32("backbone.down5", &bb.down5) && e.wants_f32("neck.td4.cv1", &nk.td4.cv1);
    let x6 = stage(e, &mut nb, "backbone.stage4", &bb.stage4, &[&y], x6_f32)?;
    y = down(e, "backbone.down5", &bb.down5, &x6, e.wants_f32("backbone.stage5.cv1", &bb.stage5.cv1))?;
    y = stage(
        e,
        &mut nb,
        "backbone.stage5",
        &bb.stage5,
        &[&y],
        e.wants_f32("backbone.sppf.cv1", &bb.sppf.cv1),
    )?;

    nb.set("backbone.sppf");
    y = sppf(e, &mut nb, &bb.sppf, &y, e.wants_f32("backbone.psa.cv1", &bb.psa.cv1))?;

    let (td4_f32, out5_f32) =
        (e.wants_f32("neck.td4.cv1", &nk.td4.cv1), e.wants_f32("neck.out5.cv1", &nk.out5.cv1));
    nb.set("backbone.psa");
    let x10 = c2psa(e, &mut nb, &bb.psa, &y, td4_f32 && out5_f32)?;
    y = e.upsample2_for(&x10, td4_f32)?;

    let (out3_f32, out4_f32) =
        (e.wants_f32("neck.out3.cv1", &nk.out3.cv1), e.wants_f32("neck.out4.cv1", &nk.out4.cv1));
    let x13 = stage(e, &mut nb, "neck.td4", &nk.td4, &[&y, &x6], out3_f32 && out4_f32)?;
    drop(x6);
    y = e.upsample2_for(&x13, out3_f32)?;

    let x16 = stage(e, &mut nb, "neck.out3", &nk.out3, &[&y, &x4], e.wants_f32("neck.down3", &nk.down3))?;
    drop(x4);
    y = down(e, "neck.down3", &nk.down3, &x16, out4_f32)?;
    // Dequantise P3 while `x16` is hot in L2 cache and release its C4 buffer before P4/P5 run.
    let p3 = e.dequantize(&x16)?;
    drop(x16);

    let x19 = stage(e, &mut nb, "neck.out4", &nk.out4, &[&y, &x13], e.wants_f32("neck.down4", &nk.down4))?;
    drop(x13);
    y = down(e, "neck.down4", &nk.down4, &x19, out5_f32)?;
    let p4 = e.dequantize(&x19)?;
    drop(x19);

    nb.set("neck.out5");
    let p5 = c3k2_f32(e, &mut nb, &nk.out5, &[&y, &x10])?;
    drop(x10);
    Ok([p3, p4, p5])
}
