//! Single-barrier, L1-hot rotating row-strip and small-spatial shared-strip fused x86-64 driver for single-part
//! `3×3` (`pad = 1`) int8 convolutions (`q8::conv` / `q8::conv_per_channel`):
//! - `stride = 2, pad = 1` convs: rotating `(ev, od)` deinterleaved input row slots per task (`RB ∈ {1..=4}`
//!   within a `48 KiB` L1D budget, reusing `ky = 2 -> ky = 0` across consecutive rows).
//! - `stride = 1, pad = 1` convs: small-spatial (`oh <= 24`) shared packed-strip path, or single-barrier
//!   L1-hot rotating row strips (`RB ∈ {1..=4}` within `48 KiB` L1D) for medium/large feature maps.
//!
//! Arithmetic order is bit-for-bit identical to [`super::kernel::kernel_scalar`] + [`super::kernel::Epi::apply`].

#![cfg(target_arch = "x86_64")]

use std::cell::RefCell;

use super::conv::{OutPtr, task_budget};
use super::fused_epi::FusedIsa;
use super::kernel::{MR, NR};
use super::vnni512::NR512;
use super::{C4, deinterleave_even_odd, recycle, words};

const MAX_RETAINED_WORDS: usize = 1 << 20;
const MAX_SCRATCH_WORDS: usize = 1 << 22;

thread_local! {
    static FUSED_3X3_SCRATCH: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_scratch_u32<R>(len: usize, f: impl FnOnce(&mut [u32]) -> R) -> R {
    let mut loaned = FUSED_3X3_SCRATCH
        .try_with(|cell| {
            let Ok(mut v) = cell.try_borrow_mut() else { return None };
            if v.len() < len {
                v.resize(len, 0);
            }
            Some(std::mem::take(&mut *v))
        })
        .ok()
        .flatten();
    if let Some(mut v) = loaned.take() {
        let r = f(&mut v[..len]);
        if v.capacity() <= MAX_RETAINED_WORDS {
            let _ = FUSED_3X3_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut()
                    && v.capacity() >= slot.capacity()
                {
                    *slot = v;
                }
            });
        }
        return r;
    }
    f(&mut vec![0u32; len])
}

/// Read-only parameters for one `3×3` (`stride ∈ {1, 2}`, `pad = 1`) fused row-strip conv.
pub(super) struct Conv3x3Params<'a> {
    pub xs: &'a [C4<'a>],
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub oh: usize,
    pub ow: usize,
    pub groups: usize,
    pub og: usize,
    pub zeros: &'a [u8],
    pub a: &'a [i32],
    pub corr: &'a [i32],
    pub scale: &'a [f32],
    pub bias: &'a [f32],
    pub silu: bool,
    pub is_u8: bool,
    pub group_out: &'a [([f32; MR], [i32; MR])],
    pub group_res: &'a [([f32; MR], [i32; MR])],
    pub res_view: Option<C4<'a>>,
    pub qptr: OutPtr<u32>,
    pub fptr: OutPtr<f32>,
}

/// Row/batch arguments (`rows_len <= 4`) passed into `3×3` kernels.
pub(super) struct BatchRowArgs<'a> {
    pub(super) p: &'a Conv3x3Params<'a>,
    pub(super) img: usize,
    pub(super) oy_start: usize,
    pub(super) rows_len: usize,
    pub(super) ob_start: usize,
    pub(super) ob_end: usize,
    pub(super) group_stride: usize,
    pub(super) ev_w: usize,
    pub(super) slot_words: usize,
    pub(super) col_step: usize,
    pub(super) ord: [usize; 9],
    pub(super) buf: &'a [u32],
}

#[derive(Clone, Copy)]
struct GroupSrc {
    part: usize,
    local_g: usize,
    zw: u32,
}

macro_rules! walk_3x3_taps {
    ($is_s2:expr, $groups:expr, $a:expr, $slots:expr, $gstride:expr, $ev_w:expr, $col:expr, $on_tap:ident) => {{
        let (mut p0, mut p1, mut p2) = ($slots[0].add($col), $slots[1].add($col), $slots[2].add($col));
        let mut ap = $a;
        for _ in 0..$groups {
            for base in [p0, p1, p2] {
                let taps = if $is_s2 {
                    let od = base.add($ev_w);
                    [od, base, od.add(1)]
                } else {
                    [base, base.add(1), base.add(2)]
                };
                for (k, tp) in taps.into_iter().enumerate() {
                    $on_tap!(tp, ap.add(k * $crate::cpu::q8::kernel::MR));
                }
                ap = ap.wrapping_add(3 * $crate::cpu::q8::kernel::MR);
            }
            p0 = p0.wrapping_add($gstride);
            p1 = p1.wrapping_add($gstride);
            p2 = p2.wrapping_add($gstride);
        }
    }};
}
pub(super) use walk_3x3_taps;

#[inline]
fn par_or_seq(n: usize, par: bool, f: impl Fn(usize) + Sync) {
    if par && n > 1 {
        crate::cpu::par_for(n, &f);
    } else {
        (0..n).for_each(f);
    }
}

mod kernels;
use kernels::{avx2_3x3, avx512vnni_3x3, vnni_3x3};

fn conv3x3_macs(p: &Conv3x3Params<'_>) -> usize {
    p.n.saturating_mul(p.oh)
        .saturating_mul(p.ow)
        .saturating_mul(p.og * 4)
        .saturating_mul(p.groups * 4)
        .saturating_mul(9)
}

fn plan_3x3_strip(p: &Conv3x3Params<'_>, is_s2: bool, (threads, min_macs): (usize, usize)) -> (usize, usize) {
    let macs = conv3x3_macs(p);
    let (max_tasks, want, per_img) = task_budget(p.n, macs, (threads, min_macs));
    let rbs = (p.oh / if is_s2 { 2 } else { 4 }).max(1).min(per_img).max(1);
    let row_blk = p.oh.div_ceil(rbs);
    let rbs = p.oh.div_ceil(row_blk);
    let total_rbs = p.n * rbs;
    let og_blk = if total_rbs < want && p.og > 1 && macs / total_rbs >= min_macs.saturating_mul(3) {
        let want_o_cap = threads.div_ceil(total_rbs).clamp(4, 16);
        let want_o =
            ((per_img + rbs / 2) / rbs).clamp(1, (max_tasks / total_rbs).clamp(1, want_o_cap)).min(p.og);
        p.og.div_ceil(want_o)
    } else {
        p.og
    };
    (row_blk, og_blk)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_row(
    p: &Conv3x3Params<'_>,
    gsrcs: &[GroupSrc],
    img: usize,
    ev_w: usize,
    group_stride: usize,
    iy: isize,
    dst: &mut [u32],
) {
    if iy < 0 || iy >= p.h as isize {
        for (g, gs) in gsrcs.iter().enumerate() {
            dst[g * group_stride..(g + 1) * group_stride].fill(gs.zw);
        }
        return;
    }
    let (hw, y) = (p.h * p.w, iy as usize);
    for (g, gs) in gsrcs.iter().enumerate() {
        let x = &p.xs[gs.part];
        let srow = &x.data[x.offset + img * x.img_stride + gs.local_g * hw + y * p.w..][..p.w];
        let dslot = &mut dst[g * group_stride..(g + 1) * group_stride];
        if ev_w > 0 {
            let (ev, od) = dslot.split_at_mut(ev_w);
            od[0] = gs.zw;
            deinterleave_even_odd(srow, &mut ev[..p.ow], &mut od[1..1 + p.ow], gs.zw);
            ev[p.ow..].fill(gs.zw);
            od[1 + p.ow..].fill(gs.zw);
        } else {
            dslot[0] = gs.zw;
            dslot[1..1 + p.w].copy_from_slice(srow);
            dslot[1 + p.w..].fill(gs.zw);
        }
    }
}

#[inline]
unsafe fn dispatch_rows<const IS_S2: bool>(isa: FusedIsa, args: &BatchRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe {
        match isa {
            FusedIsa::Avx512Vnni512 => super::vnni512::run_3x3_row::<IS_S2>(args),
            FusedIsa::AvxVnni => vnni_3x3::run_rows::<IS_S2>(args),
            FusedIsa::Avx512Vnni => avx512vnni_3x3::run_rows::<IS_S2>(args),
            FusedIsa::Avx2 => avx2_3x3::run_rows::<IS_S2>(args),
        }
    }
}

/// Choose `(max_rb, col_step)` for the rotating row-strip driver: when `ow <= 128`, processes full rows with
/// `max_rb ∈ 1..=4` inside a `48 KiB` L1D budget; when `ow > 128`, tiles horizontally by `col_step` (a positive
/// multiple of `NR` / `NR512`) so `max_rb ∈ 2..=4` rows stay L1D-hot (`<= 40 KiB`) across `ob_start..ob_end`.
fn choose_rb_and_col_step(
    isa: FusedIsa,
    p: &Conv3x3Params<'_>,
    stride: usize,
    row_blk: usize,
    slot_words: usize,
) -> (usize, usize) {
    let unit = if isa == FusedIsa::Avx512Vnni512 { NR512 } else { NR };
    let full_step = p.ow.checked_next_multiple_of(unit).unwrap_or(p.ow).max(unit);
    if p.ow <= 128 {
        let max_rb = (1..=4)
            .rev()
            .find(|&rb| {
                row_blk >= rb
                    && (stride * (rb - 1) + 3).saturating_mul(slot_words).saturating_mul(4) <= (48 << 10)
            })
            .unwrap_or(1);
        return (max_rb, full_step);
    }
    let widths: &[usize] = if isa == FusedIsa::Avx512Vnni512 { &[96, 48] } else { &[96, 72, 48] };
    let active_bytes = |rb: usize, tw: usize| -> usize {
        let slots = stride * (rb - 1) + 3;
        let per_group_words = if stride == 2 { 2 * tw + 16 } else { tw + 16 };
        slots.saturating_mul(p.groups).saturating_mul(per_group_words).saturating_mul(4)
    };
    const L1_ACTIVE_BUDGET: usize = 40 << 10;
    const L2_SCRATCH_WORDS: usize = 64 << 10; // 256 KiB
    for rb in (2..=4).rev() {
        let slots = stride * (rb - 1) + 3;
        if row_blk < rb || slots.saturating_mul(slot_words) > L2_SCRATCH_WORDS.min(MAX_SCRATCH_WORDS) {
            continue;
        }
        if let Some(&tw) = widths.iter().find(|&&tw| active_bytes(rb, tw) <= L1_ACTIVE_BUDGET) {
            return (rb, tw);
        }
    }
    let tw = widths.iter().copied().find(|&tw| active_bytes(1, tw) <= L1_ACTIVE_BUDGET).unwrap_or(96);
    (1, tw)
}

/// Attempt to run a single-part `k = 3, pad = 1, stride ∈ {1, 2}` conv on the fused single-barrier row-strip
/// x86-64 driver. Returns `false` if the shape falls outside scratch limits so the caller can fall back.
///
/// # Safety
/// `isa` must match [`super::fused_epi::active_isa()`]; all buffer extents in `p` must be validated by the caller.
pub(super) unsafe fn try_run_3x3_strip(
    isa: FusedIsa,
    p: &Conv3x3Params<'_>,
    stride: usize,
    min_macs: usize,
) -> bool {
    if stride != 1 && stride != 2 {
        return false;
    }
    let Some(ow8) = p.ow.checked_next_multiple_of(8) else { return false };
    let (group_stride, ev_w) = if stride == 2 {
        let Some(s) =
            ow8.checked_add(1).and_then(|od| ow8.checked_add(od)).and_then(|v| v.checked_next_multiple_of(8))
        else {
            return false;
        };
        (s, ow8)
    } else {
        let Some(s) = ow8.checked_add(2).and_then(|v| v.checked_next_multiple_of(8)) else { return false };
        (s, 0)
    };
    let Some(slot_words) = p.groups.checked_mul(group_stride) else { return false };
    if slot_words.checked_mul(3).is_none_or(|w| w > MAX_SCRATCH_WORDS) {
        return false;
    }

    let mut gsrcs: smallvec::SmallVec<[GroupSrc; 128]> = smallvec::SmallVec::with_capacity(p.groups);
    for (pi, x) in p.xs.iter().enumerate() {
        for lg in 0..x.c / 4 {
            let gi = gsrcs.len();
            gsrcs.push(GroupSrc {
                part: pi,
                local_g: lg,
                zw: u32::from_le_bytes(p.zeros[4 * gi..4 * gi + 4].try_into().unwrap()),
            });
        }
    }
    let gsrcs = gsrcs.as_slice();

    let (threads, is_s2) = (rayon::current_num_threads(), stride == 2);

    // Shared packed-strip fast path for small-spatial `s = 1` (`oh <= 24`, `<= 256 KiB` per image).
    let shared_s1_words = (!is_s2 && p.oh <= 24)
        .then(|| p.oh.checked_add(2).and_then(|rows| rows.checked_mul(slot_words)))
        .flatten()
        .filter(|&img_w| {
            img_w <= 65_536 && p.n.checked_mul(img_w).is_some_and(|tot| tot <= MAX_SCRATCH_WORDS)
        });
    if let Some(img_words) = shared_s1_words {
        let padded_rows = p.oh + 2;
        let (max_tasks, _, per_img) = task_budget(p.n, conv3x3_macs(p), (threads, min_macs));
        let og_blk = p.og.div_ceil(per_img.min(p.og));
        let obs = p.og.div_ceil(og_blk);
        let want_r =
            ((per_img + obs / 2) / obs).clamp(1, (max_tasks / (p.n * obs)).min((p.oh / 4).max(1)).max(1));
        let row_blk = p.oh.div_ceil(want_r.min(p.oh));
        let (rbs, total_words) = (p.oh.div_ceil(row_blk), p.n * img_words);
        let tasks = p.n * rbs * obs;
        let (_, shared_col_step) = choose_rb_and_col_step(isa, p, 1, row_blk, slot_words);
        let mut shared = words(total_words);
        let sptr = OutPtr(shared.as_mut_ptr());
        let sptr = &sptr;
        let fill_one = |ir: usize| {
            let (img, r) = (ir / padded_rows, ir % padded_rows);
            // SAFETY: each `(img, r)` owns disjoint `slot_words` inside `shared[..total_words]`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(sptr.at(img * img_words + r * slot_words), slot_words)
            };
            fill_row(p, gsrcs, img, 0, group_stride, r as isize - 1, dst);
        };
        par_or_seq(p.n * padded_rows, total_words >= (1 << 14) && threads > 1, fill_one);
        let shared_slice: &[u32] = &shared[..total_words];
        par_or_seq(tasks, true, |t| {
            let (img, rest) = (t / (rbs * obs), t % (rbs * obs));
            let (ob, rb) = (rest / rbs, rest % rbs);
            let (oy0, oy1) = (rb * row_blk, ((rb + 1) * row_blk).min(p.oh));
            let (ob_start, ob_end) = (ob * og_blk, ((ob + 1) * og_blk).min(p.og));
            let img_buf = &shared_slice[img * img_words..(img + 1) * img_words];
            let mut oy = oy0;
            while oy < oy1 {
                let b_len = 4usize.min(oy1 - oy);
                let args = BatchRowArgs {
                    p,
                    img,
                    oy_start: oy,
                    rows_len: b_len,
                    ob_start,
                    ob_end,
                    group_stride,
                    ev_w: 0,
                    slot_words,
                    col_step: shared_col_step,
                    ord: [0, 1, 2, 3, 4, 5, 6, 7, 8],
                    buf: &img_buf[oy * slot_words..(oy + b_len + 2) * slot_words],
                };
                // SAFETY: ISA checked by caller; `(img, oy..oy+b_len, ob_start..ob_end)` is disjointly owned.
                unsafe { dispatch_rows::<false>(isa, &args) };
                oy += b_len;
            }
        });
        recycle(shared);
        return true;
    }

    let (row_blk, og_blk) = plan_3x3_strip(p, is_s2, (threads, min_macs));
    let (rbs, obs) = (p.oh.div_ceil(row_blk), p.og.div_ceil(og_blk));
    let tasks = p.n * rbs * obs;
    let (max_rb, col_step) = choose_rb_and_col_step(isa, p, stride, row_blk, slot_words);
    let (max_slots, overlap) = (stride * (max_rb - 1) + 3, 3 - stride);
    let scratch_words = slot_words * max_slots;
    let run_task = |t: usize| {
        let (img, rest) = (t / (rbs * obs), t % (rbs * obs));
        let (rb, ob) = (rest / obs, rest % obs);
        let (oy0, oy1) = (rb * row_blk, ((rb + 1) * row_blk).min(p.oh));
        let (ob_start, ob_end) = (ob * og_blk, ((ob + 1) * og_blk).min(p.og));
        with_scratch_u32(scratch_words, |buf| {
            let (mut ord, mut oy, mut first) = ([0usize, 1, 2, 3, 4, 5, 6, 7, 8], oy0, true);
            while oy < oy1 {
                let b_len = max_rb.min(oy1 - oy);
                let need_slots = stride * (b_len - 1) + 3;
                let fill_from = if first {
                    first = false;
                    0
                } else {
                    ord[..max_slots].rotate_left(stride * max_rb);
                    overlap
                };
                for (s_idx, &sl) in ord[..need_slots].iter().enumerate().skip(fill_from) {
                    fill_row(
                        p,
                        gsrcs,
                        img,
                        ev_w,
                        group_stride,
                        (stride * oy) as isize - 1 + s_idx as isize,
                        &mut buf[sl * slot_words..(sl + 1) * slot_words],
                    );
                }
                let args = BatchRowArgs {
                    p,
                    img,
                    oy_start: oy,
                    rows_len: b_len,
                    ob_start,
                    ob_end,
                    group_stride,
                    ev_w,
                    slot_words,
                    col_step,
                    ord,
                    buf,
                };
                // SAFETY: ISA checked by caller; `(img, oy..oy+b_len, ob_start..ob_end)` is disjointly owned.
                unsafe {
                    if is_s2 {
                        dispatch_rows::<true>(isa, &args)
                    } else {
                        dispatch_rows::<false>(isa, &args)
                    };
                }
                oy += b_len;
            }
        });
    };
    par_or_seq(tasks, true, run_task);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::q8::conv::{QConv, QOut, TASK_MACS, conv};
    use crate::cpu::q8::{Grid, SLACK, alloc, recycle};
    use crate::rng::Rng;

    fn scalar_ref_3x3(
        x: &[u32],
        (h, w, c, o, stride): (usize, usize, usize, usize, usize),
        cv: &QConv,
        res: Option<(&[u32], Grid)>,
        out_grid: Option<Grid>,
    ) -> (Vec<u32>, Vec<f32>) {
        let (oh, ow) = cv.out_hw(h, w);
        let (hw, ohw, groups, og) = (h * w, oh * ow, c / 4, o / 4);
        let p0 = &cv.parts[0];
        let (mut out_u8, mut out_f32) = (vec![0u32; og * ohw], vec![0.0f32; o * ohw]);
        for g in 0..og {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (px, mut word) = (oy * ow + ox, 0u32);
                    for r in 0..MR {
                        let oc = 4 * g + r;
                        let mut acc = 0i32;
                        for ic_g in 0..groups {
                            let zw = u32::from_le_bytes(cv.zeros[4 * ic_g..4 * ic_g + 4].try_into().unwrap());
                            for ky in 0..3 {
                                let iy = (oy * stride + ky) as isize - 1;
                                for kx in 0..3 {
                                    let ix = (ox * stride + kx) as isize - 1;
                                    let xw = if iy < 0 || iy >= h as isize || ix < 0 || ix >= w as isize {
                                        zw
                                    } else {
                                        x[ic_g * hw + iy as usize * w + ix as usize]
                                    };
                                    let xb = xw.to_le_bytes();
                                    let wb =
                                        p0.a[(g * p0.ks + ic_g * 9 + ky * 3 + kx) * MR + r].to_le_bytes();
                                    for t in 0..4 {
                                        acc += xb[t] as i32 * wb[t] as i8 as i32;
                                    }
                                }
                            }
                        }
                        let mut y = crate::cpu::q8::silu::fmadd(
                            acc.wrapping_sub(p0.corr[oc]) as f32,
                            p0.scale[oc],
                            cv.bias[oc],
                        );
                        if cv.silu {
                            y = crate::cpu::q8::silu_q8(y);
                        }
                        if let Some((rv, rg)) = res {
                            let rq = ((rv[g * ohw + px] >> (8 * r)) & 0xFF) as i32;
                            y = crate::cpu::q8::silu::fmadd(rg.scale, (rq - rg.zero as i32) as f32, y);
                        }
                        if let Some(ogrid) = out_grid {
                            word |= (ogrid.quantize(y) as u32) << (8 * r);
                        } else {
                            out_f32[oc * ohw + px] = y;
                        }
                    }
                    if out_grid.is_some() {
                        out_u8[g * ohw + px] = word;
                    }
                }
            }
        }
        (out_u8, out_f32)
    }

    #[test]
    fn fused_3x3_register_epilogue_and_ow_gt_128_chunking_exact() {
        let mut rng = Rng::seed(0x33F0_2D01);
        let (gin, gout, gres) =
            (Grid::from_range(-0.5, 2.5), Grid::from_range(-1.0, 4.0), Grid::from_range(-0.8, 2.0));

        // Verify `choose_rb_and_col_step` enables horizontal chunking with `max_rb in 2..=4` for `ow > 128`.
        for &(ow, groups, stride, expected_min_rb) in
            &[(160usize, 4usize, 2usize, 2usize), (160, 16, 1, 2), (161, 8, 1, 2), (320, 8, 1, 2)]
        {
            let ow8 = ow.next_multiple_of(8);
            let group_stride =
                if stride == 2 { (ow8 + ow8 + 1).next_multiple_of(8) } else { (ow8 + 2).next_multiple_of(8) };
            let dummy_p = Conv3x3Params {
                xs: &[],
                n: 1,
                h: ow * stride,
                w: ow * stride,
                oh: 64,
                ow,
                groups,
                og: 8,
                zeros: &[],
                a: &[],
                corr: &[],
                scale: &[],
                bias: &[],
                silu: true,
                is_u8: true,
                group_out: &[],
                group_res: &[],
                res_view: None,
                qptr: OutPtr(std::ptr::null_mut()),
                fptr: OutPtr(std::ptr::null_mut()),
            };
            for isa in [FusedIsa::AvxVnni, FusedIsa::Avx512Vnni512] {
                let (rb, step) = choose_rb_and_col_step(isa, &dummy_p, stride, 16, groups * group_stride);
                let unit = if isa == FusedIsa::Avx512Vnni512 { NR512 } else { NR };
                assert!(
                    (expected_min_rb..=4).contains(&rb),
                    "ow={ow} g={groups} s={stride}: expected rb in {expected_min_rb}..=4, got {rb}"
                );
                assert!(step > 0 && step <= 96 && step.is_multiple_of(unit), "bad col_step {step}");
            }
        }

        // Exact bit-for-bit parity across all 8 `(silu, has_res, is_u8)` epilogue combinations and `ow > 128` widths.
        for &(h, w, c, o, stride) in &[
            (5usize, 7usize, 8usize, 8usize, 1usize),
            (5, 16, 8, 8, 1),
            (5, 25, 8, 12, 1),
            (10, 160, 16, 12, 1),
            (9, 161, 12, 8, 1),
            (16, 320, 8, 12, 2),
            (12, 322, 8, 8, 2),
            (6, 320, 8, 8, 1),
        ] {
            let (oh, ow) = crate::cpu::q8::out_size(h, w, 3, stride, 1).unwrap();
            let (hw, ohw) = (h * w, oh * ow);
            let x: Vec<u32> = (0..(c / 4) * hw)
                .map(|_| (rng.next_u64() >> 7) as u32)
                .chain(std::iter::repeat_n(0xDEAD_BEEF, SLACK))
                .collect();
            let res_buf: Vec<u32> = (0..(o / 4) * ohw)
                .map(|_| (rng.next_u64() >> 9) as u32)
                .chain(std::iter::repeat_n(0xBEEF_DEAD, SLACK))
                .collect();
            let wt: Vec<f32> = (0..o * c * 9).map(|_| rng.uniform(-0.4, 0.4)).collect();
            let bias: Vec<f32> = (0..o).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let xv = C4 { data: &x, offset: 0, img_stride: (c / 4) * hw, c, zero: gin.zero };
            let rv = C4 { data: &res_buf, offset: 0, img_stride: (o / 4) * ohw, c: o, zero: gres.zero };
            let modes: &[(bool, bool, bool)] = if ow >= 160 {
                &[(true, false, true), (false, true, true), (true, true, false), (false, false, false)]
            } else {
                &[
                    (true, false, true),
                    (false, false, true),
                    (true, true, true),
                    (false, true, true),
                    (true, false, false),
                    (false, false, false),
                    (true, true, false),
                    (false, true, false),
                ]
            };
            for &(silu, has_res, is_u8) in modes {
                let cv = QConv::new(&wt, &bias, (o, c, 3), stride, 1, silu, &vec![gin; c]);
                let (want_u8, want_f32) = scalar_ref_3x3(
                    &x,
                    (h, w, c, o, stride),
                    &cv,
                    has_res.then_some((&res_buf, gres)),
                    is_u8.then_some(gout),
                );
                let res_opt = has_res.then_some((rv, gres));
                if is_u8 {
                    let mut got = alloc(1, o, ohw);
                    conv(&[xv], 1, h, w, &cv, res_opt, QOut::U8 { data: &mut got, grid: gout });
                    assert_eq!(
                        &got[..(o / 4) * ohw],
                        want_u8.as_slice(),
                        "u8 mismatch {h}x{w} s{stride} silu={silu} res={has_res}"
                    );
                    recycle(got);
                } else {
                    let mut got = vec![0.0f32; o * ohw];
                    conv(&[xv], 1, h, w, &cv, res_opt, QOut::F32 { data: &mut got });
                    for (i, (&g, &w_v)) in got.iter().zip(&want_f32).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w_v.to_bits(),
                            "f32 bit mismatch at {i} for {h}x{w} s{stride} silu={silu} res={has_res}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scheduling_28t_budget_and_plan_3x3_strip() {
        // 28t keeps an `8 * TASK_MACS` serial floor to avoid waking the wide pool on tiny ~15 us layers,
        // while 8t parallelizes from `2 * TASK_MACS`.
        assert_eq!(task_budget(1, 4 * TASK_MACS, (28, TASK_MACS)).1, 1);
        assert_eq!(task_budget(1, 20 * TASK_MACS, (28, TASK_MACS)).1, 20);
        assert_eq!(task_budget(1, 100 * TASK_MACS, (28, TASK_MACS)).1, 3 * 28);
        assert_eq!(task_budget(1, 100 * TASK_MACS, (1, TASK_MACS)).1, 1);
        assert_eq!(task_budget(1, 4 * TASK_MACS, (8, TASK_MACS)).1, 4);

        // `plan_3x3_strip` allows `want_o` above 4 (up to 16) on 28t small-H wide-channel `s = 2` layers
        // when `total_rbs * 4 < threads`, while keeping `want_o <= 4` once `total_rbs * 4 >= threads`.
        let p_wide = Conv3x3Params {
            xs: &[],
            n: 1,
            h: 20,
            w: 20,
            oh: 10,
            ow: 10,
            groups: 64,
            og: 64,
            zeros: &[],
            a: &[],
            corr: &[],
            scale: &[],
            bias: &[],
            silu: true,
            is_u8: true,
            group_out: &[],
            group_res: &[],
            res_view: None,
            qptr: OutPtr(std::ptr::null_mut()),
            fptr: OutPtr(std::ptr::null_mut()),
        };
        let (row_blk, og_blk) = plan_3x3_strip(&p_wide, true, (28, TASK_MACS));
        let (rbs, obs) = (p_wide.oh.div_ceil(row_blk), p_wide.og.div_ceil(og_blk));
        assert!(obs > 4 && obs <= 16, "expected 28t plan_3x3_strip obs in 5..=16, got obs={obs} rbs={rbs}");

        let p_tall = Conv3x3Params { oh: 40, h: 40, w: 40, ow: 40, ..p_wide };
        let (row_blk_t, og_blk_t) = plan_3x3_strip(&p_tall, false, (28, TASK_MACS));
        let (rbs_t, obs_t) = (p_tall.oh.div_ceil(row_blk_t), p_tall.og.div_ceil(og_blk_t));
        assert!(
            obs_t <= 4,
            "tall 3x3 strip should avoid extra fill_row redundancy, got obs={obs_t} rbs={rbs_t}"
        );
    }
}
