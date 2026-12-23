//! Candidate-first prediction on a GPU (docs/MODEL.md §9.5): per level the class branch runs densely, a class pass
//! lists the candidates (and the pixels their box branch reads) into fixed-capacity lists on the device, the box
//! branch runs at those sites only ([`Tensor::conv2d_act_sites`]: `conv0` on the candidates' 3×3 windows, written
//! back into a map; `conv1` and `out` at the candidates), and one decode appends every level's boxes to one record
//! list per image, read back once. The site convs are the dense convs' values bit for bit (same kernels, same
//! split-K chunks), so the records are those of the dense head's [`Tensor::detect_candidates`].
//!
//! The lists' capacities fix the dispatches, whatever an image's candidates; a level with more candidates than
//! slots in some image is flagged, and those images take their candidates from the dense head (a second round
//! trip on the same features).
//!
//! DFL box fusion (`dfl`, `sebf`) and DFL-based score rules including `dfl-loop` and `dfl-rank` need per-candidate side moments
//! and/or Shannon entropy: [`dfl_stats_with`] runs on the candidates' box-logit columns, which hold the dense
//! logits bit for bit, so the stats are the dense ones bit for bit. When any DFL stats are requested, all three
//! levels' site lists are concatenated with the records into one `u32` buffer so the host downloads at most two
//! buffers (the packed `u32` buffer and the single `[B, ch, Σ cap]` `f32` stats buffer).
//!
//! Everything from the input to the records (and the DFL stats) is a pure function of the input with a fixed
//! dispatch list, so with the model's forward plans on ([`FoloModel::set_forward_plans`], as in a `Predictor`) the
//! whole device side is one recorded plan ([`folo_gpu::ForwardPlans`]): a replayed prediction is one flat list of
//! dispatches, then at most two readbacks (the records packed with the site lists in one `u32` buffer; with DFL
//! fusion/scoring also the single `[B, ch, Σ cap]` `f32` stats buffer).

use std::collections::HashMap;

use folo_core::{ClassSites, DType, Device, Tensor, no_grad};
use folo_nn::{Conv2d, ConvBnAct, Forward, Module, Result};

use super::head::{HeadLevel, HeadMode};
use super::predict::{
    DflWants, candidates_of_records, dfl_stats_channels, dfl_stats_with, moment_bins, unpack_inline_records,
};
use super::{FoloModel, HeadOutput, ImageCandidates, each_tensor};
use crate::decode::Anchors;
use crate::nms::NmsConfig;

/// One level's site outputs for the decode: the raw box outputs `[B, 4 · reg_max, cap]`, the site list
/// `[B, 1 + cap]`, the class records, the map width, the stride and the level's first anchor.
pub(crate) type SitePart = (Tensor, Tensor, Tensor, usize, f32, usize);

/// Tags the planned device side's key apart from the forward's ([`FoloModel::forward`]).
const SITES_PLAN: u64 = 1;

/// True when `device` is backed by a DX12 software adapter (Windows WARP / `Microsoft Basic Render Driver`),
/// whose runtime (`d3d10warp.dll`) hits `STATUS_ACCESS_VIOLATION` in the GPU site kernels; callers keep DX12
/// software adapters on the dense path while leaving hardware GPUs and non-DX12 software adapters unchanged.
pub(crate) fn is_dx12_software_adapter(device: Device) -> bool {
    !device.is_cpu()
        && folo_gpu::context_for(device).is_some_and(|c| {
            let s = c.summary();
            s.device_type == "Cpu" && s.backend == "Dx12"
        })
}

/// Candidate slots per image of the P3, P4 and P5 levels (at most the level's pixels). At `conf = 0.25` over COCO
/// val2017 with the published weights the most any image has is far below (docs/notes/hill/r3-lazy-head.md); the
/// slots past an image's candidates cost a workgroup that returns at once.
pub const GPU_SITE_SLOTS: [usize; 3] = [1024, 512, 512];

/// `c` (a fused `Conv` block) at the sites `sites` ([`Tensor::conv2d_act_sites`]); `None` when the device has no
/// kernel for it.
fn conv_sites(c: &ConvBnAct, x: &Tensor, sites: &Tensor, to_map: bool) -> Result<Option<Tensor>> {
    debug_assert!(c.is_fused(), "candidate-first prediction needs a fused model");
    let p = c.conv.config().params();
    Ok(x.conv2d_act_sites(&c.conv.weight, c.conv.bias.as_ref(), &p, c.act.unary_op(), sites, to_map)?)
}

pub(crate) fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
}

/// Static cache namespace inside [`folo_gpu::GpuContext`] for DFL moment bins.
const BINS_NS: u8 = 3;

/// [`moment_bins`] on `dev`, cached per registered GPU context, device ordinal, and `reg_max` (reclaimed on
/// `release_memory()`): a planned call reads it (listed with the model's tensors) instead of uploading it.
pub(crate) fn device_bins(dev: Device, rm: usize) -> Result<Tensor> {
    let Some(ctx) = folo_gpu::context_for(dev) else { return Ok(moment_bins(rm)?.to_device(dev)?) };
    let cached = ctx.cached_static_value(BINS_NS, &[device_cache_key(dev), rm as u64], 8, || {
        Ok::<Tensor, folo_nn::Error>(moment_bins(rm)?.to_device(dev)?)
    })?;
    Ok((*cached).clone())
}

/// Static cache namespace inside [`folo_gpu::GpuContext`] for decode constants.
const DECODE_CONSTS_NS: u8 = 1;
/// Maximum number of `(device, anchors, reg_max)` decode-constant tensors kept cached per GPU context.
const DECODE_CONSTS_CACHE_CAP: usize = 16;

fn build_decode_consts(anchors: &Anchors, rm: usize) -> Vec<f32> {
    let a = anchors.len();
    let mut consts = Vec::with_capacity(3 * a + rm);
    consts.extend(anchors.points.iter().map(|p| p[0]));
    consts.extend(anchors.points.iter().map(|p| p[1]));
    consts.extend_from_slice(&anchors.strides);
    consts.extend((0..rm).map(|i| i as f32));
    consts
}

const UNIFORM_KEY_MAX_LEVELS: usize = 6;

pub(crate) enum DecodeConstsKey {
    /// Stack-allocated O(1) structural key for uniform [`make_anchors`] grids (`<= 6` levels; 10 words for 3 levels).
    Uniform { words: [u64; 4 + 2 * UNIFORM_KEY_MAX_LEVELS], len: usize },
    /// Full point-and-stride key for custom non-uniform [`Anchors`] tables.
    Full(Vec<u64>),
}

impl DecodeConstsKey {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u64] {
        match self {
            Self::Uniform { words, len } => &words[..*len],
            Self::Full(v) => v.as_slice(),
        }
    }
}

pub(crate) fn decode_consts_key(dev: Device, anchors: &Anchors, rm: usize) -> DecodeConstsKey {
    if let Some(offset) = anchors.is_uniform_grid()
        && anchors.levels.len() <= UNIFORM_KEY_MAX_LEVELS
    {
        let mut words = [0u64; 4 + 2 * UNIFORM_KEY_MAX_LEVELS];
        // LSB = 0 tags a uniform structural key, disjoint from full custom keys (LSB = 1).
        words[0] = device_cache_key(dev) << 1;
        words[1] = rm as u64;
        words[2] = anchors.len() as u64;
        words[3] = offset.to_bits() as u64;
        for (i, l) in anchors.levels.iter().enumerate() {
            words[4 + 2 * i] = ((l.height as u64) << 32) | (l.width as u64);
            words[4 + 2 * i + 1] = ((l.start as u64) << 32) | (l.stride as u64);
        }
        return DecodeConstsKey::Uniform { words, len: 4 + 2 * anchors.levels.len() };
    }
    let mut key = Vec::with_capacity(3 + anchors.levels.len() * 2 + anchors.points.len() * 2);
    // LSB = 1 tags a custom full-point key so it can never collide with a uniform structural key.
    key.push((device_cache_key(dev) << 1) | 1);
    key.push(rm as u64);
    key.push(anchors.len() as u64);
    for l in &anchors.levels {
        key.push(((l.height as u64) << 32) | (l.width as u64));
        key.push(((l.start as u64) << 32) | (l.stride as u64));
    }
    for (p, &s) in anchors.points.iter().zip(&anchors.strides) {
        key.push(((p[0].to_bits() as u64) << 32) | (p[1].to_bits() as u64));
        key.push(s.to_bits() as u64);
    }
    DecodeConstsKey::Full(key)
}

/// Cached `[3 * A + reg_max]` decode-constants tensor (`anchor_x, anchor_y, stride, 0..reg_max`) on `dev`,
/// stored in the GPU context's `release_memory`-reclaimed static cache so repeated batches avoid rebuilding and
/// uploading ~101 KB on every call without retaining GPU allocations across `release_memory()`.
pub(crate) fn device_decode_consts(dev: Device, anchors: &Anchors, rm: usize) -> Result<Tensor> {
    let a = anchors.len();
    let build = || -> Result<Tensor> {
        let _g = no_grad();
        Ok(Tensor::from_vec(build_decode_consts(anchors, rm), [3 * a + rm])?.to_device(dev)?)
    };
    let Some(ctx) = (a > 0).then(|| folo_gpu::context_for(dev)).flatten() else {
        return build();
    };
    let key = decode_consts_key(dev, anchors, rm);
    let cached = ctx.cached_static_value(DECODE_CONSTS_NS, key.as_slice(), DECODE_CONSTS_CACHE_CAP, build)?;
    Ok((*cached).clone())
}

/// Cached `[3, A]` anchors tensor (`anchor_x, anchor_y, stride`) on `dev`, sliced zero-copy from
/// [`device_decode_consts`].
pub(crate) fn device_anchors_tensor(dev: Device, anchors: &Anchors, rm: usize) -> Result<Tensor> {
    let a = anchors.len();
    let consts = device_decode_consts(dev, anchors, rm)?;
    Ok(consts.narrow(0, 0, 3 * a)?.reshape([3, a])?)
}

/// Shared tail of `sites_on_device` for both `FoloModel` and [`super::v2::FoloV2Model`]: decodes site boxes
/// into candidate records, packing optional DFL moments/entropy inline inside the single-pass decode kernel
/// whenever supported (zero extra `cat`/`dfl_stats` dispatches and one readback buffer).
pub(crate) fn finish_sites_on_device(
    parts: Vec<SitePart>,
    rm: usize,
    wants: DflWants,
    bins: Option<&Tensor>,
) -> Result<Option<Vec<Tensor>>> {
    let refs: Vec<_> = parts.iter().map(|(r, s, c, w, st, a)| (r, s, c, *w, *st, *a)).collect();
    let stats_mask = (u32::from(wants.moments()) * folo_gpu::DETECT_STATS_MOMENTS)
        | (u32::from(wants.ent) * folo_gpu::DETECT_STATS_ENTROPY);
    if stats_mask != 0
        && let Some(out) = folo_gpu::detect_decode_sites_with_stats(&refs, rm, stats_mask)?
    {
        return Ok(Some(vec![out]));
    }
    let Some(out) = Tensor::detect_decode_sites(&refs, rm)? else { return Ok(None) };
    pack_site_records(parts, out, rm, wants, bins)
}

/// Largest batch chunk size `1..=total_b` whose `cb * per_batch_bytes` fits within `dev`'s effective
/// storage-buffer limit (`total_b` on CPU or when the whole tensor fits).
pub(super) fn max_batch_for_storage(dev: Device, total_b: usize, per_batch_bytes: usize) -> usize {
    if total_b <= 1 || per_batch_bytes == 0 {
        return total_b.max(1);
    }
    let Some(limit) = folo_gpu::effective_storage_limit(dev) else {
        return total_b;
    };
    let mut cb = total_b.min((limit as usize / per_batch_bytes).max(1));
    while cb > 1 && !folo_gpu::storage_fits_limit(limit, (cb as u64).saturating_mul(per_batch_bytes as u64)) {
        cb -= 1;
    }
    cb
}

/// Keep the common no-stats path to one compact readback, also for quality-fused records.
///
/// When `wants.any_stats()` falls back here (e.g. because the wider inline record buffer exceeded the adapter's
/// storage-buffer binding limit), this keeps `out` (`[B, 2 + 7·Σ cap]`) and each level's `sites` separate
/// instead of concatenating them into an even larger `u32` buffer, and computes per-level DFL stats in
/// storage-bounded batch chunks.
pub(crate) fn pack_site_records(
    parts: Vec<SitePart>,
    out: Tensor,
    rm: usize,
    wants: DflWants,
    bins: Option<&Tensor>,
) -> Result<Option<Vec<Tensor>>> {
    if !wants.any_stats() {
        return Ok(Some(vec![out]));
    }
    let dev = out.device();
    let b = out.dims()[0];
    let ch = dfl_stats_channels(wants.moments(), wants.ent);
    let mut result = Vec::with_capacity(1 + 2 * parts.len());
    result.push(out);
    for (_, sites, ..) in &parts {
        result.push(sites.clone());
    }
    for (raw, ..) in &parts {
        let cap = raw.dims()[2];
        let per_batch_bytes = ch.saturating_mul(cap).saturating_mul(4);
        let cb = max_batch_for_storage(dev, b, per_batch_bytes);
        if cb >= b {
            result.push(dfl_stats_with(raw, rm, bins, wants.moments(), wants.ent)?);
        } else {
            let mut b0 = 0;
            while b0 < b {
                let n = cb.min(b - b0);
                result.push(dfl_stats_with(&raw.narrow(0, b0, n)?, rm, bins, wants.moments(), wants.ent)?);
                b0 += n;
            }
        }
    }
    Ok(Some(result))
}

/// Stride of global `anchor` from per-level `(cap, stride, start)` layout.
fn stride_of(layout: &[(usize, f32, usize)], anchor: usize) -> f32 {
    for w in layout.windows(2) {
        if anchor < w[1].2 {
            return w[0].1;
        }
    }
    layout.last().map_or(0.0, |l| l.1)
}

/// Shared 3-level GPU site runner for `FoloModel` and [`super::v2::FoloV2Model`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gpu_sites_levels<'a>(
    feats: &'a [Tensor; 3],
    strides: [u32; 3],
    rm: usize,
    conf: f32,
    wants: DflWants,
    bins: Option<&Tensor>,
    mut run_level: impl FnMut(usize, &'a Tensor) -> Result<(Tensor, &'a Conv2d)>,
    mut run_box_convs: impl FnMut(usize, &'a Tensor, &Tensor, &Tensor) -> Result<Option<Tensor>>,
) -> Result<Option<Vec<Tensor>>> {
    let b = feats[0].dims()[0];
    let mut parts: Vec<SitePart> = Vec::with_capacity(3);
    let mut start = 0usize;
    for (l, x) in feats.iter().enumerate() {
        let (_, _, h, w) = x.dims4()?;
        let (cls, out_conv) = run_level(l, x)?;
        let cap = GPU_SITE_SLOTS[l].min(h * w);
        let Some((sites, recs, field)) = cls.detect_class_sites(&ClassSites { conf, cap })? else {
            return Ok(None);
        };
        let Some(h1) = run_box_convs(l, x, &field, &sites)? else { return Ok(None) };
        let c = h1.dims()[1];
        let raw = out_conv.forward(&h1.reshape([b, c, 1, cap])?)?.reshape([b, 4 * rm, cap])?;
        parts.push((raw, sites, recs, w, strides[l] as f32, start));
        start += h * w;
    }
    finish_sites_on_device(parts, rm, wants, bins)
}

/// Shared GPU candidate-first plan execution + dense fallback for `FoloModel` and [`super::v2::FoloV2Model`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gpu_candidates_plan(
    module: &dyn Module,
    plans: &folo_gpu::ForwardPlans,
    x: &Tensor,
    h: usize,
    w: usize,
    strides: [u32; 3],
    margin: u32,
    rm: usize,
    o2o: bool,
    wants: DflWants,
    want_strides: bool,
    cand_conf: f32,
    extra_key: Option<u64>,
    features_fn: impl Fn(&Tensor) -> Result<[Tensor; 3]>,
    sites_fn: impl Fn(&[Tensor; 3], Option<&Tensor>) -> Result<Option<Vec<Tensor>>>,
    dense_fn: impl Fn(Option<[Tensor; 3]>) -> Result<Vec<ImageCandidates>>,
) -> Result<Vec<ImageCandidates>> {
    let bins = wants.moments().then(|| device_bins(x.device(), rm)).transpose()?;
    let tensors = |f: &mut dyn FnMut(&Tensor)| {
        each_tensor(module, f);
        bins.iter().for_each(&mut *f);
    };
    let [s3, s4, s5] = GPU_SITE_SLOTS.map(|s| s as u64);
    let stats_bits = (wants.moments() as u64) | ((wants.ent as u64) << 1);
    let key_arr =
        [SITES_PLAN, o2o as u64, stats_bits, cand_conf.to_bits() as u64, s3, s4, s5, extra_key.unwrap_or(0)];
    let key = if extra_key.is_some() { &key_arr[..] } else { &key_arr[..7] };
    // The features of a call that found no site kernel, for the dense head. Such a call returns no results, so
    // it is never a plan, and every call of it runs (and fills this).
    let mut unsited = None;
    let out = plans.run(key, x, &tensors, |x| {
        let feats = features_fn(x)?;
        let out = sites_fn(&feats, bins.as_ref())?;
        if out.is_none() {
            unsited = Some(feats);
        }
        Ok::<_, folo_nn::Error>(out.unwrap_or_default())
    })?;
    if out.is_empty() {
        return dense_fn(unsited);
    }
    let (cands, fits) = read_sites_for_strides(&out, strides, h, w, wants, want_strides, margin)?;
    if fits.iter().all(|&f| f) {
        return Ok(cands);
    }
    let dense = dense_fn(None)?;
    Ok(cands.into_iter().zip(fits).zip(dense).map(|((c, f), d)| if f { c } else { d }).collect())
}

/// Shared dense GPU candidate fallback for `FoloModel` and [`super::v2::FoloV2Model`].
pub(crate) fn dense_candidates_from_head(
    out: HeadOutput,
    dev: Device,
    nms: &NmsConfig,
    cpu_fallback: bool,
) -> Result<Vec<ImageCandidates>> {
    if let Some(cands) = out.candidates_on_device(nms)? {
        return Ok(cands);
    }
    if cpu_fallback {
        let host = HeadOutput {
            box_raw: out.box_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?,
            cls_raw: out.cls_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?,
            ..out
        };
        return host
            .candidates_on_cpu(nms)?
            .ok_or_else(|| folo_nn::Error::Invalid(format!("candidate fallback failed on {dev:?}")));
    }
    Err(folo_nn::Error::Invalid(format!("no candidate kernel on {dev:?}")))
}

impl FoloModel {
    /// [`FoloModel::predict_candidates`] on a GPU: the candidates at the sites, with the dense head serving the
    /// images whose candidates did not fit (and every image on a device without the site kernels).
    pub(super) fn predict_candidates_gpu(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<ImageCandidates>> {
        let _g = no_grad();
        let (h, w) = self.check_input(x)?;
        let levels = match (self.head_mode, &self.head.o2o) {
            (HeadMode::O2o, Some(o2o)) => o2o,
            _ => &self.head.levels,
        };
        let o2o = self.head_mode == HeadMode::O2o && self.head.o2o.is_some();
        let wants = self.dfl_wants(nms);
        let want_strides = self.wants_strides(nms);
        let cand_conf = nms.candidate_conf_for(self.head_mode);
        let strides = [levels[0].stride, levels[1].stride, levels[2].stride];
        run_gpu_candidates_plan(
            self,
            &self.plans,
            x,
            h,
            w,
            strides,
            self.config.dfl_margin,
            self.head.reg_max,
            o2o,
            wants,
            want_strides,
            cand_conf,
            None,
            |x| self.features(x, None),
            |feats, bins| self.sites_on_device(levels, feats, cand_conf, wants, bins),
            |feats| self.dense_candidates(x, feats, nms, h, w),
        )
    }

    /// Every image's candidates from the dense head ([`HeadOutput::candidates_on_device`]) on `feats`, the features
    /// of `x` (computed here when `None`).
    fn dense_candidates(
        &self,
        x: &Tensor,
        feats: Option<[Tensor; 3]>,
        nms: &NmsConfig,
        h: usize,
        w: usize,
    ) -> Result<Vec<ImageCandidates>> {
        let feats = match feats {
            Some(f) => f,
            None => self.features(x, None)?,
        };
        let feats = [&feats[0], &feats[1], &feats[2]];
        let mode = self.head_mode;
        let (box_raw, cls_raw) = match mode {
            HeadMode::O2o => self
                .head
                .forward_o2o(feats)?
                .ok_or_else(|| folo_nn::Error::Invalid(format!("{} has no one-to-one head", self.arch())))?,
            HeadMode::O2m => self.head.forward(feats)?,
        };
        let out = HeadOutput {
            box_raw,
            cls_raw,
            mode,
            o2o: None,
            anchors: self.anchors(h, w),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        };
        dense_candidates_from_head(out, x.device(), nms, false)
    }

    fn sites_on_device(
        &self,
        levels: &[HeadLevel],
        feats: &[Tensor; 3],
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let strides = [levels[0].stride, levels[1].stride, levels[2].stride];
        run_gpu_sites_levels(
            feats,
            strides,
            self.head.reg_max,
            conf,
            wants,
            bins,
            |l, x| Ok((levels[l].cls_branch.forward(x)?, &levels[l].box_branch.out)),
            |l, x, field, sites| {
                let bx = &levels[l].box_branch;
                let Some(h0) = conv_sites(&bx.conv0, x, field, true)? else { return Ok(None) };
                conv_sites(&bx.conv1, &h0, sites, false)
            },
        )
    }
}

/// Shared site-record and DFL-stats unpacker for GPU candidate-first prediction on both `FoloModel` and
/// [`super::v2::FoloV2Model`].
pub(crate) fn read_sites_for_strides(
    out: &[Tensor],
    strides: [u32; 3],
    h: usize,
    w: usize,
    wants: DflWants,
    want_strides: bool,
    margin: u32,
) -> Result<(Vec<ImageCandidates>, Vec<bool>)> {
    let mut start = 0usize;
    let layout: Vec<(usize, f32, usize)> = strides
        .iter()
        .enumerate()
        .map(|(l, &stride)| {
            let at = start;
            let st = stride as usize;
            let hw = (h / st) * (w / st);
            start += hw;
            (GPU_SITE_SLOTS[l].min(hw), stride as f32, at)
        })
        .collect();
    let b = out[0].dims()[0];
    let rec_words = out[0].dims()[1];
    let has_separate_stats = out.len() > 1;
    let inline_stats = !has_separate_stats && wants.any_stats();
    let stats_mask = if inline_stats {
        (u32::from(wants.moments()) * folo_gpu::DETECT_STATS_MOMENTS)
            | (u32::from(wants.ent) * folo_gpu::DETECT_STATS_ENTROPY)
    } else {
        0
    };
    let rec_stride = folo_gpu::detect_record_words(stats_mask);
    let host_tensors: Option<Vec<Tensor>> = if has_separate_stats
        && wants.any_stats()
        && out.iter().all(|t| t.device() == out[0].device())
        && let Some(ctx) = folo_gpu::context_for(out[0].device())
    {
        // Batch the records, per-level site lists, and chunked DFL stats into one GPU round-trip.
        let refs: Vec<&Tensor> = out.iter().collect();
        Some(folo_gpu::download_many(&ctx, &refs)?)
    } else {
        None
    };
    let v = match &host_tensors {
        Some(h) => h[0].to_vec::<u32>()?,
        None => out[0].to_vec::<u32>()?,
    };
    let mut cands = Vec::with_capacity(b);
    let mut fits = Vec::with_capacity(b);
    for rec in v.chunks_exact(rec_words) {
        let n = (rec[0] as usize).min((rec_words - 2) / rec_stride);
        let fit = rec[1] == 0;
        if inline_stats {
            let ic = if fit {
                unpack_inline_records(
                    &rec[2..2 + rec_stride * n],
                    rec_stride,
                    margin,
                    wants,
                    want_strides,
                    |anc| stride_of(&layout, anc as usize),
                )
            } else {
                ImageCandidates::default()
            };
            cands.push(ic);
        } else {
            let list = candidates_of_records(&rec[2..2 + 7 * n], margin);
            let strides = (want_strides && fit)
                .then(|| list.iter().map(|c| stride_of(&layout, c.anchor as usize)).collect());
            cands.push(ImageCandidates { cands: list, strides, ..ImageCandidates::default() });
        }
        fits.push(fit);
    }
    if has_separate_stats && wants.any_stats() {
        let src: &[Tensor] = host_tensors.as_deref().unwrap_or(out);
        unpack_site_stats(&src[1..], &layout, &mut cands, &fits, wants)?;
    }
    Ok((cands, fits))
}

/// DFL precisions and/or entropies of the fitting images' candidates from separate per-level site lists
/// (`tail[..L]`) and per-level batch-chunked DFL stats tensors (`tail[L..]`).
fn unpack_site_stats(
    tail: &[Tensor],
    layout: &[(usize, f32, usize)],
    cands: &mut [ImageCandidates],
    fits: &[bool],
    wants: DflWants,
) -> Result<()> {
    let any_needed = fits.iter().zip(cands.iter()).any(|(&fit, c)| fit && !c.cands.is_empty());
    if !any_needed {
        for (c, &fit) in cands.iter_mut().zip(fits) {
            if fit {
                c.precisions = wants.side.then(Vec::new);
                c.bin_precisions = wants.bin.then(Vec::new);
                c.entropies = wants.ent.then(Vec::new);
            }
        }
        return Ok(());
    }
    let b = cands.len();
    let levels = layout.len();
    let ch = dfl_stats_channels(wants.moments(), wants.ent);
    let sites_host: Vec<Vec<u32>> =
        tail[..levels].iter().map(|t| t.to_vec::<u32>()).collect::<folo_core::Result<Vec<_>>>()?;
    let stats_tensors = &tail[levels..];
    let mut stats_host: Vec<Vec<f32>> = Vec::with_capacity(stats_tensors.len());
    let mut level_img_loc: Vec<Vec<(usize, usize)>> = vec![Vec::with_capacity(b); levels];
    let mut cursor = 0usize;
    for (l, &(cap, ..)) in layout.iter().enumerate() {
        let mut seen = 0usize;
        while seen < b {
            let chunk = &stats_tensors[cursor];
            let cb = chunk.dims()[0];
            debug_assert_eq!(chunk.dims(), &[cb, ch, cap]);
            stats_host.push(chunk.to_vec::<f32>()?);
            for local_b in 0..cb {
                level_img_loc[l].push((cursor, local_b));
            }
            seen += cb;
            cursor += 1;
        }
    }
    for (i, (c, &fit)) in cands.iter_mut().zip(fits).enumerate() {
        if !fit {
            continue;
        }
        let mut at = HashMap::with_capacity(c.cands.len());
        for (l, &(cap, stride, start)) in layout.iter().enumerate() {
            let row = &sites_host[l][i * (1 + cap)..(i + 1) * (1 + cap)];
            for (k, &px) in row[1..].iter().take((row[0] as usize).min(cap)).enumerate() {
                at.insert(start as u32 + px, (l, k, stride));
            }
        }
        let mut p = wants.side.then(|| Vec::with_capacity(c.cands.len()));
        let mut bp = wants.bin.then(|| Vec::with_capacity(c.cands.len()));
        let mut ent = wants.ent.then(|| Vec::with_capacity(c.cands.len()));
        let ent_ch = if wants.moments() { 8 } else { 0 };
        for cand in &c.cands {
            let &(l, col, stride) = at.get(&cand.anchor).ok_or_else(|| {
                folo_nn::Error::Invalid(format!("candidate anchor {} is in no site list", cand.anchor))
            })?;
            let cap = layout[l].0;
            let (chunk_idx, local_b) = level_img_loc[l][i];
            let img = &stats_host[chunk_idx][local_b * ch * cap..(local_b + 1) * ch * cap];
            if let Some(pv) = &mut p {
                pv.push(std::array::from_fn(|s| {
                    let mean = img[s * cap + col];
                    let var = (img[(4 + s) * cap + col] - mean * mean).max(0.0);
                    crate::decode::side_precision(mean, var, stride)
                }));
            }
            if let Some(bv) = &mut bp {
                bv.push(std::array::from_fn(|s| {
                    let mean = img[s * cap + col];
                    let var = (img[(4 + s) * cap + col] - mean * mean).max(0.0);
                    crate::decode::bin_precision(mean, var)
                }));
            }
            if let Some(ev) = &mut ent {
                let v = img[ent_ch * cap + col];
                ev.push(if v.is_finite() { v.max(0.0) } else { f32::NAN });
            }
        }
        c.precisions = p;
        c.bin_precisions = bp;
        c.entropies = ent;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::make_anchors;

    #[test]
    fn decode_consts_key_uses_o1_stack_key_for_uniform_grids_and_distinguishes_custom_anchors() {
        let dev = Device::Gpu(0);
        let a640 = make_anchors(640, 640, &[8, 16, 32], 0.5);
        let k1 = decode_consts_key(dev, &a640, 16);
        let k2 = decode_consts_key(dev, &make_anchors(640, 640, &[8, 16, 32], 0.5), 16);
        assert!(matches!(k1, DecodeConstsKey::Uniform { len: 10, .. }));
        assert_eq!(k1.as_slice(), k2.as_slice());

        // Different offset, reg_max, resolution, or device must produce distinct keys.
        let k_off = decode_consts_key(dev, &make_anchors(640, 640, &[8, 16, 32], 0.0), 16);
        let k_rm = decode_consts_key(dev, &a640, 8);
        let k_rect = decode_consts_key(dev, &make_anchors(384, 640, &[8, 16, 32], 0.5), 16);
        let k_dev = decode_consts_key(Device::Gpu(1), &a640, 16);
        for other in [&k_off, &k_rm, &k_rect, &k_dev] {
            assert!(matches!(other, DecodeConstsKey::Uniform { .. }));
            assert_ne!(k1.as_slice(), other.as_slice());
        }

        // Manually constructed identical uniform Anchors matches the same Uniform key.
        let a_small = make_anchors(64, 64, &[8, 16], 0.5);
        let k_unif = decode_consts_key(dev, &a_small, 16);
        let manual_same = Anchors {
            points: a_small.points.clone(),
            strides: a_small.strides.clone(),
            levels: a_small.levels.clone(),
            dfl_margin: 0,
        };
        assert_eq!(manual_same, a_small);
        assert_eq!(decode_consts_key(dev, &manual_same, 16).as_slice(), k_unif.as_slice());

        // Mutating interior point `points[5]` or interior stride `strides[5]` on a `make_anchors` table
        // must invalidate `is_uniform_grid()` and fall back to distinct `DecodeConstsKey::Full` keys.
        let mut custom_a = a_small.clone();
        let mut custom_b = a_small.clone();
        let mut custom_stride = a_small.clone();
        custom_a.points[5][0] += 0.25;
        custom_b.points[5][0] += 0.75;
        custom_stride.strides[5] = 4.0;
        let kc_a = decode_consts_key(dev, &custom_a, 16);
        let kc_b = decode_consts_key(dev, &custom_b, 16);
        let kc_s = decode_consts_key(dev, &custom_stride, 16);
        assert!(matches!(kc_a, DecodeConstsKey::Full(_)));
        assert!(matches!(kc_b, DecodeConstsKey::Full(_)));
        assert!(matches!(kc_s, DecodeConstsKey::Full(_)));
        assert_ne!(k_unif.as_slice(), kc_a.as_slice());
        assert_ne!(kc_a.as_slice(), kc_b.as_slice());
        assert_ne!(kc_a.as_slice(), kc_s.as_slice());
        assert_ne!(k_unif.as_slice(), kc_s.as_slice());

        // Boundary mutations also fall back cleanly.
        let mut mutated = a_small;
        mutated.points[0][0] = 1.25;
        let k_mut = decode_consts_key(dev, &mutated, 16);
        assert!(matches!(k_mut, DecodeConstsKey::Full(_)));
        assert_ne!(k_unif.as_slice(), k_mut.as_slice());
    }
}
