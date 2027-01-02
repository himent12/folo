//! The int8 executor (docs/MODEL.md §9.6): the quantised v1/v2 graphs ([`walk`]) on folo-core's int8 kernels
//! ([`folo_core::cpu::q8`]).
//!
//! Activations live in reusable C4 `u32` scratch buffers ([`super::pool::ScratchPool`]) checked out once per
//! forward pass from [`Int8Plan`], eliminating per-layer `Arc` heap allocations and small-buffer `malloc`/`free`
//! churn. Per-channel boundary grids (`version: 2`, or lazily cached uniform grids for `version: 1`) are stored in
//! a single FNV-1a table with precomputed half-split hashes and per-part max scales; each conv's packed weights
//! (and direct `u8` stem) are kept with its weight tensor ([`Tensor::derived_f32`]) until written.

mod act;
mod plan;
mod v2;

pub use act::QAct;
pub use plan::Int8Plan;
pub use v2::{features_v2, features_v2_rgb0_u8};

use std::cell::{Cell, OnceCell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use folo_core::Tensor;
use folo_core::cpu::q8::{self, C4, Grid, QConv, QOut, QStem};
use folo_nn::{ConvBnAct, Error, Result};
use rayon::prelude::*;

use self::act::{QActF32, QActRepr, QActU8};
use self::plan::GridOwner;
use super::cache::{ConvLiveness, PartKeyRef, load_qconv_view, load_qstem};
use super::calib::conv_f32;
use super::pool::{ScratchPool, SlotHandle};
use super::walk::{self, Exec};
use super::{ConvView, VERSION_V2, int8_able, static_int8_able, static_int8_able_rep, stem_int8_able};
use crate::model::blocks::Attention;
use crate::model::v2::{BirkhoffNeckMix, FullPadGate, HyperContext, StemV2, WsQARepConv3x3};
use crate::model::{FoloModel, attn_simd};

/// The int8 executor of one forward pass.
struct Int8<'a> {
    plan: &'a Int8Plan,
    /// Optional pre-packed `[n, h, w]` `[R, G, B, 0]` input from `Letterbox::apply_rgb0_u8`.
    rgb0_input: Option<(&'a [u32], [usize; 3])>,
    /// Per-forward reusable C4 scratch buffer pool and per-step packed-weight cache.
    pool: Rc<RefCell<ScratchPool>>,
    conv_step: Cell<usize>,
    boundary_step: Cell<usize>,
}

/// Map `parts` into a stack array (`<= 8`) or `Vec` (`> 8`) and pass the slice to `f`, avoiding heap allocations
/// on every standard FOLO concat (`<= 4` parts).
#[inline]
fn map_parts_try<A, T: Copy, R>(
    parts: &[A],
    mut map: impl FnMut(&A) -> Result<T>,
    f: impl FnOnce(&[T]) -> Result<R>,
) -> Result<R> {
    if parts.len() <= 8 {
        let first = map(&parts[0])?;
        let mut arr = [first; 8];
        for (slot, a) in arr[1..parts.len()].iter_mut().zip(&parts[1..]) {
            *slot = map(a)?;
        }
        f(&arr[..parts.len()])
    } else {
        let v: Vec<T> = parts.iter().map(map).collect::<Result<_>>()?;
        f(&v)
    }
}

impl<'a> Int8<'a> {
    /// Cached per-step boundary lookup: hits `plan.boundary_list[slot]` in O(1) without FNV hashing on steady-state
    /// forwards, falling back to `plan.boundary_for_slot` on miss.
    fn boundary_for(&self, name: &str, c: usize) -> Result<(GridOwner<'a>, bool)> {
        let step = self.boundary_step.get();
        self.boundary_step.set(step + 1);
        if let Some(slot) = self.pool.borrow().boundary_slot(step)
            && let Some(hit) = self.plan.boundary_at_slot(slot, name, c)
        {
            return Ok(hit);
        }
        let (bg, is_f32, slot) = self.plan.boundary_for_slot(name, c)?;
        if let Some(slot) = slot {
            self.pool.borrow_mut().store_boundary_slot(step, slot);
        }
        Ok((bg, is_f32))
    }

    /// `conv`'s packed weights for inputs `parts` (cached on `conv.conv.weight`).
    #[cfg(test)]
    fn qconv_view(
        &self,
        conv: ConvView<'_>,
        parts: &[&QActU8<'a>],
    ) -> Result<(Arc<QConv>, Option<ConvLiveness>)> {
        let allow_decouple = self.plan.cal.version >= VERSION_V2;
        map_parts_try(
            parts,
            |a| {
                Ok(PartKeyRef {
                    grids_arc: &a.m.bg.as_ref().grids,
                    grid_offset: a.m.grid_offset,
                    channels: a.m.dims[1],
                    grids_hash: a.m.grids_hash,
                    max_scale: a.m.max_scale,
                })
            },
            |pk| load_qconv_view(conv, pk, allow_decouple),
        )
    }

    #[cfg(test)]
    fn qconv(&self, conv: &ConvBnAct, parts: &[&QActU8<'a>]) -> Result<Arc<QConv>> {
        Ok(self.qconv_view(ConvView::from_cba(conv), parts)?.0)
    }

    pub(super) fn input_dims(&self, x: &Tensor) -> Result<(usize, usize, usize, usize)> {
        match self.rgb0_input {
            Some((_, [n, h, w])) => Ok((n, 3, h, w)),
            None => Ok(x.dims4()?),
        }
    }

    fn conv_int8_hw(
        conv: &ConvBnAct,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
        is_f32: bool,
    ) -> Option<(usize, usize, usize, usize)> {
        let [n, _, h, w] = parts[0].dims();
        let c = parts.iter().map(|a| a.dims()[1]).sum();
        let o = conv.conv.config().out_channels;
        (!is_f32 && parts.iter().all(|a| a.dims()[1].is_multiple_of(4)))
            .then(|| int8_able(conv, [n, c, h, w], res.map(QAct::dims)))
            .flatten()
            .map(|(oh, ow)| (n, o, oh, ow))
    }

    /// Run `conv_f32` over `parts` without heap `Vec` allocations for `parts.len() <= 8`.
    fn run_conv_f32_parts(conv: &ConvBnAct, parts: &[&QAct<'a>], res: Option<&QAct<'a>>) -> Result<Tensor> {
        let r = res.map(QAct::to_f32).transpose()?;
        if parts.len() <= 8 {
            let mut ts: [Option<Tensor>; 8] = [const { None }; 8];
            for (slot, a) in ts.iter_mut().zip(parts) {
                *slot = Some(a.to_f32()?);
            }
            let first = ts[0].as_ref().expect("non-empty parts");
            let mut refs = [first; 8];
            for (slot, t) in refs[1..parts.len()].iter_mut().zip(&ts[1..parts.len()]) {
                *slot = t.as_ref().expect("initialized part");
            }
            conv_f32(conv, &refs[..parts.len()], r.as_ref())
        } else {
            let ts = parts.iter().map(|a| a.to_f32()).collect::<Result<Vec<_>>>()?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            conv_f32(conv, &refs, r.as_ref())
        }
    }

    fn max_pool_u8(&mut self, u: &QActU8<'a>, k: usize) -> QAct<'a> {
        let [n, c, h, w] = u.m.dims;
        let mut out = self.pool.borrow_mut().take_buf(n, c, h * w);
        {
            let pool = self.pool.borrow();
            q8::max_pool(u.view(&pool), n, h, w, k, &mut out);
        }
        u.with_new_buf(&self.pool, out, u.m.dims)
    }

    /// Fused 3-stage `SPPF` C4 max pooling (`y0 -> y1 -> y2 -> y3`) running all 3 stages per C4 group in L1
    /// cache across Rayon workers, keeping worker threads warm for `sppf.cv2` and staying bit-exact with 3×
    /// `q8::max_pool`.
    fn sppf_pools_u8(&mut self, u: &QActU8<'a>, k: usize) -> [QAct<'a>; 3] {
        let [n, c, h, w] = u.m.dims;
        let (hw, groups, r) = (h * w, c / 4, k / 2);
        let total = n * groups * hw;
        let (mut out1, mut out2, mut out3) = {
            let mut pool = self.pool.borrow_mut();
            (pool.take_buf(n, c, hw), pool.take_buf(n, c, hw), pool.take_buf(n, c, hw))
        };
        if total > 0 {
            let pool = self.pool.borrow();
            let src_data = pool.slice(u.buf.slot());
            let (u_offset, u_img_stride) = (u.offset, u.img_stride);
            let run_plane = |tmp: &mut [u32], ig: usize, o1: &mut [u32], o2: &mut [u32], o3: &mut [u32]| {
                let src = &src_data[u_offset + (ig / groups) * u_img_stride + (ig % groups) * hw..][..hw];
                attn_simd::max_pool_c4_plane(src, h, w, r, tmp, o1);
                attn_simd::max_pool_c4_plane(o1, h, w, r, tmp, o2);
                attn_simd::max_pool_c4_plane(o2, h, w, r, tmp, o3);
            };
            if n * groups >= 8 && hw > 0 {
                out1[..total]
                    .par_chunks_exact_mut(hw)
                    .zip(out2[..total].par_chunks_exact_mut(hw))
                    .zip(out3[..total].par_chunks_exact_mut(hw))
                    .enumerate()
                    .for_each_init(
                        || (hw > 1024).then(|| vec![0u32; hw]),
                        |heap, (ig, ((o1, o2), o3))| match heap {
                            Some(tmp) => run_plane(tmp, ig, o1, o2, o3),
                            None => {
                                let mut stack = [0u32; 1024];
                                run_plane(&mut stack[..hw], ig, o1, o2, o3);
                            }
                        },
                    );
            } else {
                attn_simd::with_stack_or_heap::<u32, 1024, _>(hw, 0, |tmp| {
                    out1[..total]
                        .chunks_exact_mut(hw)
                        .zip(out2[..total].chunks_exact_mut(hw))
                        .zip(out3[..total].chunks_exact_mut(hw))
                        .enumerate()
                        .for_each(|(ig, ((o1, o2), o3))| run_plane(tmp, ig, o1, o2, o3));
                });
            }
        }
        [
            u.with_new_buf(&self.pool, out1, u.m.dims),
            u.with_new_buf(&self.pool, out2, u.m.dims),
            u.with_new_buf(&self.pool, out3, u.m.dims),
        ]
    }

    /// Look up or pack `conv` for step `conv_step` in `self.pool`, returning `Some(qc)` only on the rare
    /// hash-collision fallback (which callers must not store in the step cache).
    #[inline]
    pub(super) fn resolve_step_conv(
        &self,
        conv: ConvView<'_>,
        pkeys: &[(&Arc<[Grid]>, usize, usize)],
        allow_decouple: bool,
        pack: impl FnOnce() -> Result<(Arc<QConv>, Option<ConvLiveness>)>,
    ) -> Result<(usize, Option<Arc<QConv>>)> {
        let step = self.conv_step.get();
        self.conv_step.set(step + 1);
        if self.pool.borrow().conv_hit(step, conv, pkeys, allow_decouple) {
            return Ok((step, None));
        }
        let (qc, liveness) = pack()?;
        if let Some(live) = liveness {
            self.pool.borrow_mut().store_conv(step, conv, pkeys, allow_decouple, live, qc);
            Ok((step, None))
        } else {
            Ok((step, Some(qc)))
        }
    }

    fn run_view(
        &self,
        name: &str,
        conv: ConvView<'_>,
        parts: &[&QActU8<'a>],
        res: Option<&QActU8<'a>>,
        out: QOut<'_>,
    ) -> Result<[usize; 4]> {
        let [n, _, h, w] = parts[0].m.dims;
        if parts.iter().any(|a| a.m.dims[0] != n || a.m.dims[2] != h || a.m.dims[3] != w) {
            return Err(Error::Invalid(format!("int8 {name}: parts of different shapes")));
        }
        let allow_decouple = self.plan.cal.version >= VERSION_V2;
        let (step, uncached) = map_parts_try(
            parts,
            |a| Ok((&a.m.bg.as_ref().grids, a.m.grid_offset, a.m.dims[1])),
            |pkeys| {
                self.resolve_step_conv(conv, pkeys, allow_decouple, || {
                    map_parts_try(
                        parts,
                        |a| {
                            Ok(PartKeyRef {
                                grids_arc: &a.m.bg.as_ref().grids,
                                grid_offset: a.m.grid_offset,
                                channels: a.m.dims[1],
                                grids_hash: a.m.grids_hash,
                                max_scale: a.m.max_scale,
                            })
                        },
                        |pk| load_qconv_view(conv, pk, allow_decouple),
                    )
                })
            },
        )?;
        let pool = self.pool.borrow();
        let qc: &QConv = uncached.as_deref().unwrap_or_else(|| pool.conv_at(step));
        let (oh, ow) = qc.out_hw(h, w);
        let res = res.map(|r| (r.view(&pool), r.m.grids()));
        if parts.len() <= 8 {
            let mut v_arr = [parts[0].view(&pool); 8];
            let mut z_arr: [&[u8]; 8] = [&[]; 8];
            for (i, a) in parts.iter().enumerate() {
                (v_arr[i], z_arr[i]) = (a.view(&pool), a.m.zeros());
            }
            q8::conv_per_channel(&v_arr[..parts.len()], &z_arr[..parts.len()], n, h, w, qc, res, out);
        } else {
            let (views, zeros): (Vec<C4<'_>>, Vec<&[u8]>) =
                parts.iter().map(|a| (a.view(&pool), a.m.zeros())).unzip();
            q8::conv_per_channel(&views, &zeros, n, h, w, qc, res, out);
        }
        Ok([n, qc.out_channels(), oh, ow])
    }

    pub(super) fn run_parts_into(
        &self,
        name: &str,
        conv: ConvView<'_>,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
        out: QOut<'_>,
    ) -> Result<[usize; 4]> {
        let u8_res = res.map(|r| r.as_u8(&self.pool)).transpose()?;
        map_parts_try(
            parts,
            |a| a.as_u8(&self.pool),
            |u8_parts| self.run_view(name, conv, u8_parts, u8_res, out),
        )
    }

    pub(super) fn run_pooled_u8(
        &self,
        n: usize,
        o: usize,
        hw: usize,
        bg: GridOwner<'a>,
        f: impl FnOnce(&mut [u32], &[Grid]) -> Result<[usize; 4]>,
    ) -> Result<QAct<'a>> {
        let mut out = self.pool.borrow_mut().take_buf(n, o, hw);
        match f(&mut out, &bg.as_ref().grids) {
            Ok(dims) => Ok(QAct::new(&self.pool, out, dims, bg)),
            Err(e) => {
                self.pool.borrow_mut().return_buf(out);
                Err(e)
            }
        }
    }

    /// Execute an int8-eligible conv into either a pooled C4 `QAct` (`out_f32 == false`) or a lazy `f32` `QAct`
    /// (`out_f32 == true`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qconv_act(
        &self,
        name: &str,
        conv: ConvView<'_>,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
        n: usize,
        o: usize,
        oh: usize,
        ow: usize,
        bg: GridOwner<'a>,
        out_f32: bool,
    ) -> Result<QAct<'a>> {
        if out_f32 {
            let mut out = folo_core::cpu::take_buffer(n * o * oh * ow);
            let dims = self.run_parts_into(name, conv, parts, res, QOut::F32 { data: &mut out })?;
            return QAct::from_f32_lazy(Tensor::from_vec(out, dims.to_vec())?, bg);
        }
        self.run_pooled_u8(n, o, oh * ow, bg, |data, grids| {
            self.run_parts_into(name, conv, parts, res, QOut::U8PerChannel { data, grids })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_c4_or_fallback<R>(
        &mut self,
        proj: &ConvBnAct,
        res_dims: [usize; 4],
        c: usize,
        pin_name: &str,
        out_f32: bool,
        try_c4: impl FnOnce(&[Grid], &mut [u32]) -> Result<Option<R>>,
        fallback: impl FnOnce(&mut Self) -> Result<(Tensor, R)>,
    ) -> Result<(QAct<'a>, R)> {
        let [b, _, h, w] = res_dims;
        let proj_runs_int8 =
            !out_f32 && c.is_multiple_of(4) && int8_able(proj, [b, c, h, w], Some(res_dims)).is_some();
        let mut cached_bg = None;
        if proj_runs_int8 {
            let (bg, _) = self.boundary_for(pin_name, c)?;
            let mut out = self.pool.borrow_mut().take_buf(b, c, h * w);
            match try_c4(&bg.as_ref().grids, &mut out) {
                Ok(Some(extra)) => return Ok((QAct::new(&self.pool, out, [b, c, h, w], bg), extra)),
                Ok(None) => {
                    self.pool.borrow_mut().return_buf(out);
                    cached_bg = Some(bg);
                }
                Err(e) => {
                    self.pool.borrow_mut().return_buf(out);
                    return Err(e);
                }
            }
        }
        let (t, extra) = fallback(self)?;
        let pin = match cached_bg {
            Some(bg) => QAct::from_f32_lazy(t, bg)?,
            None => self.quantize(pin_name, &t)?,
        };
        Ok((pin, extra))
    }

    pub(super) fn f32_stem_fallback(
        &self,
        x: &Tensor,
        bg: GridOwner<'a>,
        run: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<QAct<'a>> {
        let y = match self.rgb0_input {
            Some((rgb0, dims)) => run(&Self::rgb0_to_f32_tensor(rgb0, dims)?)?,
            None => run(x)?,
        };
        QAct::from_f32_lazy(y, bg)
    }

    fn run_conv_to_f32(
        &self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&QAct<'a>],
        is_f32: bool,
    ) -> Result<Tensor> {
        let Some((n, o, oh, ow)) = Self::conv_int8_hw(conv, parts, None, is_f32) else {
            return Self::run_conv_f32_parts(conv, parts, None);
        };
        let mut out = folo_core::cpu::take_buffer(n * o * oh * ow);
        let dims =
            self.run_parts_into(name, ConvView::from_cba(conv), parts, None, QOut::F32 { data: &mut out })?;
        Ok(Tensor::from_vec(out, dims.to_vec())?)
    }

    fn conv_u8_or_f32(
        &mut self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
        out_f32: bool,
    ) -> Result<QAct<'a>> {
        let (bg, is_f32) = self.boundary_for(name, conv.conv.config().out_channels)?;
        let Some((n, o, oh, ow)) = Self::conv_int8_hw(conv, parts, res, is_f32) else {
            return QAct::from_f32_lazy(Self::run_conv_f32_parts(conv, parts, res)?, bg);
        };
        self.run_qconv_act(name, ConvView::from_cba(conv), parts, res, n, o, oh, ow, bg, out_f32)
    }

    fn upsample2_u8(&mut self, u: &QActU8<'a>) -> QAct<'a> {
        let [n, c, h, w] = u.m.dims;
        let mut out = self.pool.borrow_mut().take_buf(n, c, 4 * h * w);
        {
            let pool = self.pool.borrow();
            q8::upsample2(u.view(&pool), n, h, w, &mut out);
        }
        u.with_new_buf(&self.pool, out, [n, c, 2 * h, 2 * w])
    }

    pub(super) fn rgb0_to_f32_tensor(rgb0: &[u32], [n, h, w]: [usize; 3]) -> Result<Tensor> {
        let hw = h * w;
        let mut planar = folo_core::cpu::take_buffer(n * 3 * hw);
        const PIXEL_SCALE: f32 = 1.0 / 255.0;
        for img in 0..n {
            let src = &rgb0[img * hw..(img + 1) * hw];
            let base = img * 3 * hw;
            for (p, &word) in src.iter().enumerate() {
                let [r, g, b, _] = word.to_le_bytes();
                planar[base + p] = f32::from(r) * PIXEL_SCALE;
                planar[base + hw + p] = f32::from(g) * PIXEL_SCALE;
                planar[base + 2 * hw + p] = f32::from(b) * PIXEL_SCALE;
            }
        }
        Ok(Tensor::from_vec(planar, vec![n, 3, h, w])?)
    }
}

impl<'a> Exec for Int8<'a> {
    type A = QAct<'a>;

    fn wants_f32(&self, name: &str, conv: &ConvBnAct) -> bool {
        self.plan.is_f32(name) || !static_int8_able(conv)
    }

    fn wants_f32_rep(&self, name: &str, rep: &WsQARepConv3x3) -> bool {
        self.plan.is_f32(name) || !static_int8_able_rep(rep)
    }

    fn stem(&mut self, name: &str, conv: &ConvBnAct, x: &Tensor) -> Result<QAct<'a>> {
        use folo_nn::Forward;
        let o = conv.conv.config().out_channels;
        let (bg, is_f32) = self.boundary_for(name, o)?;
        let (n, c, h, w) = self.input_dims(x)?;
        if self.plan.cal.u8_stem
            && !is_f32
            && let Some((oh, ow)) = stem_int8_able(conv, [n, c, h, w])
        {
            let uncached_stem = if self.pool.borrow().stem_hit(conv) {
                None
            } else {
                let (qs, liveness) = load_qstem(conv)?;
                if let Some(live) = liveness {
                    self.pool.borrow_mut().store_stem(conv, live, qs);
                    None
                } else {
                    Some(qs)
                }
            };
            return self.run_pooled_u8(n, o, oh * ow, bg, |data, grids| {
                let mut tmp_rgb0 = None;
                let rgb0_slice: &[u32] = if let Some((rgb0, _)) = self.rgb0_input {
                    rgb0
                } else {
                    let mut buf = self.pool.borrow_mut().take_buf(n, 4, h * w);
                    if let Err(e) = x.with_f32_slice(|v| q8::pack_f32_to_rgb0_u8(v, n, h, w, &mut buf)) {
                        self.pool.borrow_mut().return_buf(buf);
                        return Err(e.into());
                    }
                    tmp_rgb0.insert(buf)
                };
                {
                    let pool = self.pool.borrow();
                    let qs: &QStem = uncached_stem.as_deref().unwrap_or_else(|| pool.stem());
                    q8::stem_u8(rgb0_slice, n, h, w, qs, QOut::U8PerChannel { data, grids });
                }
                if let Some(buf) = tmp_rgb0 {
                    self.pool.borrow_mut().return_buf(buf);
                }
                Ok([n, o, oh, ow])
            });
        }
        self.f32_stem_fallback(x, bg, |inp| conv.forward(inp))
    }

    fn stem_v2(&mut self, name: &str, stem: &StemV2, x: &Tensor) -> Result<QAct<'a>> {
        self.stem_v2_impl(name, stem, x)
    }

    fn conv(
        &mut self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
    ) -> Result<QAct<'a>> {
        self.conv_u8_or_f32(name, conv, parts, res, false)
    }

    fn conv_f32_out(
        &mut self,
        name: &str,
        conv: &ConvBnAct,
        parts: &[&QAct<'a>],
        res: Option<&QAct<'a>>,
    ) -> Result<QAct<'a>> {
        self.conv_u8_or_f32(name, conv, parts, res, true)
    }

    fn rep_conv(
        &mut self,
        name: &str,
        rep: &WsQARepConv3x3,
        x: &QAct<'a>,
        out_f32: bool,
    ) -> Result<QAct<'a>> {
        self.rep_conv_impl(name, rep, x, out_f32)
    }

    fn conv_f32(&mut self, name: &str, conv: &ConvBnAct, x: &QAct<'a>) -> Result<Tensor> {
        self.run_conv_to_f32(name, conv, &[x], self.plan.is_f32(name))
    }

    fn conv_out_f32(&mut self, name: &str, conv: &ConvBnAct, parts: &[&QAct<'a>]) -> Result<Tensor> {
        let (_, is_f32) = self.boundary_for(name, conv.conv.config().out_channels)?;
        self.run_conv_to_f32(name, conv, parts, is_f32)
    }

    fn attend_and_pe_q(
        &mut self,
        a: &Attention,
        qkv: &Tensor,
        res_dims: [usize; 4],
        pin_name: &str,
        out_f32: bool,
    ) -> Result<QAct<'a>> {
        let [b, _, h, w] = res_dims;
        let (pin, ()) = self.try_c4_or_fallback(
            &a.proj,
            res_dims,
            a.heads * a.head_dim,
            pin_name,
            out_f32,
            |grids, out| Ok(a.attend_and_pe_into_c4(qkv, b, h, w, grids, out)?.then_some(())),
            |this| Ok((this.attend_and_pe(a, qkv, b, h, w)?, ())),
        )?;
        Ok(pin)
    }

    fn hyper_attend_and_scene_q(
        &mut self,
        h_ctx: &HyperContext,
        av: &Tensor,
        res_dims: [usize; 4],
        pin_name: &str,
        out_f32: bool,
    ) -> Result<(QAct<'a>, Tensor)> {
        let [b, _, h, w] = res_dims;
        self.try_c4_or_fallback(
            &h_ctx.out_proj,
            res_dims,
            h_ctx.c_g,
            pin_name,
            out_f32,
            |grids, out| h_ctx.attend_and_scene_into_c4(av, b, h, w, grids, out),
            |this| this.hyper_attend_and_scene(h_ctx, av, b, h, w),
        )
    }

    fn dequantize_fullpad_gate(
        &mut self,
        x: &QAct<'a>,
        gate: &FullPadGate,
        g_scene: &Tensor,
    ) -> Result<Tensor> {
        self.dequantize_fullpad_gate_impl(x, gate, g_scene)
    }

    fn finalize_v2_head_inputs(
        &mut self,
        out3_raw: &QAct<'a>,
        out4_raw: &QAct<'a>,
        out5: Tensor,
        pad_p3: Option<&FullPadGate>,
        pad_p4: Option<&FullPadGate>,
        mhc_mix: &BirkhoffNeckMix,
        g_scene: &Tensor,
    ) -> Result<[Tensor; 3]> {
        self.finalize_v2_head_inputs_impl(out3_raw, out4_raw, out5, pad_p3, pad_p4, mhc_mix, g_scene)
    }

    fn materialize_f32(&mut self, x: &QAct<'a>) -> Result<Option<QAct<'a>>> {
        match &x.repr {
            QActRepr::U8(u) => {
                let u8_cache = OnceCell::new();
                let _ = u8_cache.set(u.clone());
                Ok(Some(QAct {
                    repr: QActRepr::F32(QActF32 { tensor: u.to_f32()?, m: u.m.clone(), u8_cache }),
                }))
            }
            QActRepr::F32(_) => Ok(None),
        }
    }

    fn quantize(&mut self, name: &str, x: &Tensor) -> Result<QAct<'a>> {
        let (bg, _) = self.boundary_for(name, x.dims4()?.1)?;
        QAct::from_f32_lazy(x.clone(), bg)
    }

    fn dequantize(&mut self, x: &QAct<'a>) -> Result<Tensor> {
        x.to_f32()
    }

    fn ensure_u8(&mut self, x: &QAct<'a>) -> Result<()> {
        if let QActRepr::F32(f) = &x.repr
            && f.m.dims[1].is_multiple_of(4)
        {
            let _ = x.as_u8(&self.pool)?;
        }
        Ok(())
    }

    fn narrow(&mut self, x: &QAct<'a>, start: usize, len: usize) -> Result<QAct<'a>> {
        match &x.repr {
            QActRepr::U8(u) => Ok(QAct { repr: QActRepr::U8(u.narrow_slice(start, len)?) }),
            QActRepr::F32(f) => {
                let c = f.m.dims[1];
                if start + len > c {
                    return Err(Error::Invalid(format!(
                        "int8: channels {start}..{} out of bounds for {c}",
                        start + len
                    )));
                }
                let u8_cache = OnceCell::new();
                if let Some(u) = f.u8_cache.get()
                    && start.is_multiple_of(4)
                    && len.is_multiple_of(4)
                {
                    let _ = u8_cache.set(u.narrow_slice(start, len)?);
                }
                Ok(QAct {
                    repr: QActRepr::F32(QActF32 {
                        tensor: f.tensor.narrow(1, start, len)?,
                        m: f.m.narrow(start, len),
                        u8_cache,
                    }),
                })
            }
        }
    }

    fn max_pool(&mut self, x: &QAct<'a>, k: usize) -> Result<QAct<'a>> {
        if let Some(u) = x.cached_u8() {
            return Ok(self.max_pool_u8(u, k));
        }
        let QActRepr::F32(f) = &x.repr else { unreachable!() };
        let tensor = f.tensor.max_pool2d(k, 1, k / 2)?;
        let (n, c, oh, ow) = tensor.dims4()?;
        Ok(f.with_tensor(tensor, [n, c, oh, ow]))
    }

    fn sppf_pools(&mut self, y0: &QAct<'a>, k: usize) -> Result<[QAct<'a>; 3]> {
        if let Some(u) = y0.cached_u8() {
            return Ok(self.sppf_pools_u8(&u.clone(), k));
        }
        let y1 = self.max_pool(y0, k)?;
        let y2 = self.max_pool(&y1, k)?;
        let y3 = self.max_pool(&y2, k)?;
        Ok([y1, y2, y3])
    }

    fn upsample2(&mut self, x: &QAct<'a>) -> Result<QAct<'a>> {
        self.upsample2_for(x, true)
    }

    fn upsample2_for(&mut self, x: &QAct<'a>, consumer_is_f32: bool) -> Result<QAct<'a>> {
        match &x.repr {
            QActRepr::U8(u) => Ok(self.upsample2_u8(u)),
            QActRepr::F32(f) => {
                if !consumer_is_f32 && f.m.dims[1].is_multiple_of(4) {
                    let u = x.as_u8(&self.pool)?.clone();
                    return Ok(self.upsample2_u8(&u));
                }
                let [n, c, h, w] = f.m.dims;
                Ok(f.with_tensor(f.tensor.upsample_nearest2d(2)?, [n, c, 2 * h, 2 * w]))
            }
        }
    }

    fn space_to_depth2_parts(&mut self, x: &QAct<'a>, consumer_is_f32: bool) -> Result<[QAct<'a>; 4]> {
        self.space_to_depth2_parts_impl(x, consumer_is_f32)
    }

    fn dims(&self, x: &QAct<'a>) -> [usize; 4] {
        x.dims()
    }
}

fn run_walk_with<'a>(
    plan: &'a Int8Plan,
    rgb0_input: Option<(&'a [u32], [usize; 3])>,
    f: impl FnOnce(&mut Int8<'a>) -> Result<[Tensor; 3]>,
) -> Result<[Tensor; 3]> {
    let pool = plan.checkout_scratch();
    let prev_stats = pool.stats();
    let pool_rc = Rc::new(RefCell::new(pool));
    let mut exec = Int8 {
        plan,
        rgb0_input,
        pool: Rc::clone(&pool_rc),
        conv_step: Cell::new(0),
        boundary_step: Cell::new(0),
    };
    let res = f(&mut exec);
    drop(exec);
    if let Ok(cell) = Rc::try_unwrap(pool_rc) {
        plan.checkin_scratch(cell.into_inner(), prev_stats);
    }
    res
}

/// Layers 0–22 of `model` on `x` with the int8 plan: the head's three inputs (`f32`). Call it on the CPU, inside
/// folo-core's pool, under `no_grad`, on a fused eval-mode `f32` model.
pub fn features(model: &FoloModel, plan: &Int8Plan, x: &Tensor) -> Result<[Tensor; 3]> {
    run_walk_with(plan, None, |exec| walk::features(model, exec, x))
}

/// [`features`] reading a pre-packed `[n, h, w]` `u32` `[R, G, B, 0]` canvas (from `Letterbox::apply_rgb0_u8`)
/// straight into the direct `u8` AVX-VNNI stem with zero `f32` image materialisation.
pub fn features_rgb0_u8(
    model: &FoloModel,
    plan: &Int8Plan,
    rgb0: &[u32],
    n: usize,
    h: usize,
    w: usize,
) -> Result<[Tensor; 3]> {
    let dummy = Tensor::zeros([0]);
    run_walk_with(plan, Some((rgb0, [n, h, w])), |exec| walk::features(model, exec, &dummy))
}

#[cfg(test)]
mod tests;
