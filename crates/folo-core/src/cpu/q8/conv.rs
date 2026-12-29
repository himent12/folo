//! The int8 conv: packed s8 weights ([`QConv`]) and the driver ([`conv`] / [`conv_per_channel`]) that runs the
//! micro-kernel over output tiles with the epilogue.
//!
//! B is read in place, as the `f32` path does: a 1×1 stride-1 conv reads the input's C4 planes themselves, every
//! other conv a copy of its input padded with the per-channel zero points and split into stride phases (`T[a][b][i][j] =
//! x_pad[s·i + a][s·j + b]`), so tap `(ky, kx)` of group `g` is a contiguous run starting at row `ky / s`, column
//! `kx / s` of phase `(ky mod s, kx mod s)`, and output pixel `(oy, ox)` is column `oy · wq + ox` of every run.
//! The `wq − ow` extra columns per output row are computed and dropped.

use super::kernel::{Epi, MR, NR, Out, Tile, TileF32, accumulate_part_f32, kernel};
pub use super::quant::quantize_weights;
use super::rows::{Rows, image_rows};
use super::{C4, Grid, recycle};

/// One independently-quantised K-slice of a [`QConv`] (1 part for ordinary convs; `P` parts when concatenated
/// branches have disparate activation scales and are decoupled to preserve full 7-bit weight precision).
#[derive(Debug, Clone)]
pub(super) struct PartWeights {
    pub(super) ks: usize,
    pub(super) row_offset: usize,
    pub(super) a: Vec<i32>,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(super) a_split: Vec<i32>,
    pub(super) corr: Vec<i32>,
    pub(super) scale: Vec<f32>,
}

/// A conv's weights, quantised and packed for the int8 kernel: symmetric s8 per output channel after each
/// input channel's activation scale is folded into its column, plus the zero-point correction and the `f32`
/// bias of the epilogue. Its geometry is fixed by [`QConv::new`] / [`QConv::new_parts`].
#[derive(Debug, Clone)]
pub struct QConv {
    pub(super) o: usize,
    pub(super) c: usize,
    pub(super) k: usize,
    pub(super) stride: usize,
    pub(super) pad: usize,
    pub(super) silu: bool,
    pub(super) zeros: Vec<u8>,
    pub(super) ks: usize,
    pub(super) parts: Vec<PartWeights>,
    pub(super) bias: Vec<f32>,
}

/// Longest reduction (`c · k²`) of a [`QConv`]: `|Σ q · x|` and `|Σ q · zero|` stay inside `i32` for `K ≤ 2¹⁵`.
pub const MAX_REDUCTION: usize = 1 << 15;
/// Largest stride of a [`QConv`] (its padded copy has `stride²` phases).
pub const MAX_STRIDE: usize = 64;
/// Largest padding of a [`QConv`].
pub const MAX_PAD: usize = 1 << 12;

/// Output size of a `k × k` conv with `stride` and `pad` over an `h × w` input, or `None` when the kernel does not
/// fit the padded input, the stride is 0 or the sizes overflow.
pub fn out_size(h: usize, w: usize, k: usize, stride: usize, pad: usize) -> Option<(usize, usize)> {
    let side = |v: usize| {
        let p = pad.checked_mul(2).and_then(|p| v.checked_add(p))?;
        (k >= 1 && stride >= 1 && p >= k).then(|| (p - k) / stride + 1)
    };
    Some((side(h)?, side(w)?))
}

/// [`out_size`] when [`conv`] also takes the buffer sizes: `n` images of `c` channels in, `o` out, and no buffer
/// it reads or allocates (input, padded copy, `f32` output) is over `isize::MAX` bytes. `None` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn conv_size(
    n: usize,
    c: usize,
    o: usize,
    h: usize,
    w: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Option<(usize, usize)> {
    let (oh, ow) = out_size(h, w, k, stride, pad)?;
    let fits = |v: Option<usize>| v.and_then(|v| v.checked_mul(4)).is_some_and(|b| b <= isize::MAX as usize);
    let side = |v: usize| v.checked_add(pad.checked_mul(2)?)?.checked_add(stride);
    let copy = side(h).zip(side(w)).and_then(|(a, b)| a.checked_mul(b)).and_then(|v| v.checked_mul(c));
    let input = n.checked_mul(c).zip(h.checked_mul(w)).and_then(|(a, b)| a.checked_mul(b));
    let output = n.checked_mul(o).zip(oh.checked_mul(ow)).and_then(|(a, b)| a.checked_mul(b));
    (fits(copy) && fits(input) && fits(output)).then_some((oh, ow))
}

fn pack_part(w: &[f32], (o, c, taps): (usize, usize, usize), ch0: usize, part_grids: &[Grid]) -> PartWeights {
    let pc = part_grids.len();
    assert!(pc.is_multiple_of(4), "QConv part channels must be a multiple of 4, got {pc}");
    let mut folded = Vec::with_capacity(o * pc * taps);
    for oc in 0..o {
        let base = (oc * c + ch0) * taps;
        for (ic, g) in part_grids.iter().enumerate() {
            folded.extend(w[base + ic * taps..base + (ic + 1) * taps].iter().map(|&v| v * g.scale));
        }
    }
    let (q, scale) = quantize_weights(&folded, o);
    let ks = pc / 4 * taps;
    let (mut a, mut corr) = (vec![0i32; o * ks], vec![0i32; o]);
    for oc in 0..o {
        let row = &q[oc * pc * taps..(oc + 1) * pc * taps];
        corr[oc] = row.iter().enumerate().map(|(i, &v)| v as i32 * part_grids[i / taps].zero as i32).sum();
        for g in 0..pc / 4 {
            for t in 0..taps {
                a[(oc / 4 * ks + g * taps + t) * MR + oc % 4] =
                    i32::from_le_bytes([0, 1, 2, 3].map(|j| row[(4 * g + j) * taps + t] as u8));
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let a_split = {
        let mut split = Vec::with_capacity(a.len() * 2);
        for &w in &a {
            let (ev, od) = super::kernel::split_w_i8(w);
            split.push(ev);
            split.push(od);
        }
        split
    };
    PartWeights {
        ks,
        row_offset: ch0 / 4 * taps,
        a,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        a_split,
        corr,
        scale,
    }
}

/// Whether concatenated parts have disparate enough activation scales (`max / min > 1.5`) to decouple weight
/// quantisation across parts.
pub fn should_decouple_parts(part_grids: &[&[Grid]]) -> bool {
    if part_grids.len() <= 1 {
        return false;
    }
    let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
    for pg in part_grids {
        let m = pg.iter().map(|g| g.scale).fold(0.0f32, f32::max);
        if m > 0.0 {
            (lo, hi) = (lo.min(m), hi.max(m));
        }
    }
    lo.is_finite() && hi > 1.5 * lo
}

impl QConv {
    /// Quantise and pack the `[o, c, k, k]` weights `w` with `bias` for inputs whose channel `i` is on grid
    /// `grids[i]`. `o` and `c` must be multiples of 4, and `c · k²` at most [`MAX_REDUCTION`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        w: &[f32],
        bias: &[f32],
        (o, c, k): (usize, usize, usize),
        stride: usize,
        pad: usize,
        silu: bool,
        grids: &[Grid],
    ) -> QConv {
        Self::new_parts(w, bias, (o, c, k), stride, pad, silu, &[grids], false)
    }

    /// Quantise and pack `[o, c, k, k]` weights over channel-concatenated input parts (`part_grids`). When
    /// `decouple` is true (and `part_grids.len() > 1`), each part is quantised independently so a small-scale
    /// branch is never crushed by a large-scale neighbour.
    #[allow(clippy::too_many_arguments)]
    pub fn new_parts(
        w: &[f32],
        bias: &[f32],
        (o, c, k): (usize, usize, usize),
        stride: usize,
        pad: usize,
        silu: bool,
        part_grids: &[&[Grid]],
        decouple: bool,
    ) -> QConv {
        assert!(
            QConv::supports((o, c, k), stride, pad),
            "QConv: {o} → {c} channels (multiples of 4), kernel {k}, stride {stride} (1..={MAX_STRIDE}), \
             padding {pad} (at most {MAX_PAD}), c · k² at most {MAX_REDUCTION}"
        );
        assert_eq!(Some(w.len()), (c * k * k).checked_mul(o), "QConv: weight length");
        assert_eq!(bias.len(), o, "QConv: bias length");
        assert_eq!(
            part_grids.iter().map(|pg| pg.len()).sum::<usize>(),
            c,
            "QConv: one grid per input channel"
        );
        let taps = k * k;
        let all_grids: Vec<Grid> = part_grids.iter().flat_map(|pg| pg.iter().copied()).collect();
        let zeros: Vec<u8> = all_grids.iter().map(|g| g.zero).collect();
        let parts = if decouple && part_grids.len() > 1 {
            let mut ch0 = 0;
            part_grids
                .iter()
                .map(|pg| {
                    let p = pack_part(w, (o, c, taps), ch0, pg);
                    ch0 += pg.len();
                    p
                })
                .collect()
        } else {
            vec![pack_part(w, (o, c, taps), 0, &all_grids)]
        };
        QConv { o, c, k, stride, pad, silu, zeros, ks: c / 4 * taps, parts, bias: bias.to_vec() }
    }

    /// Number of independently-quantised K-parts (`1` normally, `> 1` when concat scales were decoupled).
    pub fn num_parts(&self) -> usize {
        self.parts.len()
    }

    /// Whether [`QConv::new`] takes this geometry: positive `o` and `c` multiples of 4, `k ≥ 1`, `c · k²` at most
    /// [`MAX_REDUCTION`], stride in `1..=`[`MAX_STRIDE`], padding at most [`MAX_PAD`], and weight buffer fits in
    /// `isize::MAX` bytes without overflow.
    pub fn supports((o, c, k): (usize, usize, usize), stride: usize, pad: usize) -> bool {
        o > 0
            && c > 0
            && o.is_multiple_of(4)
            && c.is_multiple_of(4)
            && k >= 1
            && (1..=MAX_STRIDE).contains(&stride)
            && pad <= MAX_PAD
            && k.checked_mul(k)
                .and_then(|t| t.checked_mul(c))
                .filter(|&r| r <= MAX_REDUCTION)
                .and_then(|r| r.checked_mul(o))
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
    }

    /// Output channels.
    pub fn out_channels(&self) -> usize {
        self.o
    }

    /// Output size of an `h × w` input. Panics when the kernel does not fit the padded input or the sizes
    /// overflow.
    pub fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        out_size(h, w, self.k, self.stride, self.pad)
            .unwrap_or_else(|| panic!("QConv: {h}×{w} input under a {0}×{0} kernel", self.k))
    }

    pub(super) fn pointwise(&self) -> bool {
        self.k == 1 && self.stride == 1 && self.pad == 0
    }
}

/// Where a conv writes.
pub enum QOut<'a> {
    /// u8 codes on a single `grid`, C4, `[n][o / 4][oh · ow]` words (plus [`SLACK`] after them).
    U8 {
        /// The output words.
        data: &'a mut [u32],
        /// The output grid.
        grid: Grid,
    },
    /// u8 codes on per-channel `grids` (length `o`), C4, `[n][o / 4][oh · ow]` words (plus [`SLACK`]).
    U8PerChannel {
        /// The output words.
        data: &'a mut [u32],
        /// One output grid per channel (`grids.len() == o`).
        grids: &'a [Grid],
    },
    /// `f32`, `[n][o][oh · ow]`.
    F32 {
        /// The output values.
        data: &'a mut [f32],
    },
}

impl QOut<'_> {
    pub(super) fn reborrow(&mut self) -> QOut<'_> {
        match self {
            QOut::U8 { data, grid } => QOut::U8 { data, grid: *grid },
            QOut::U8PerChannel { data, grids } => QOut::U8PerChannel { data, grids },
            QOut::F32 { data } => QOut::F32 { data },
        }
    }
}

/// An output pointer shared by tasks that write disjoint elements.
pub(super) struct OutPtr<T>(pub(super) *mut T);
impl<T> Clone for OutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for OutPtr<T> {}
// SAFETY: tasks write disjoint elements (each owns its tiles).
unsafe impl<T> Sync for OutPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Send for OutPtr<T> {}
impl<T> OutPtr<T> {
    pub(super) fn at(&self, i: usize) -> *mut T {
        // SAFETY: callers stay inside the buffer (checked against its length before the tasks start).
        unsafe { self.0.add(i) }
    }
}

/// Per-channel-group `(scale_or_inv, zero)` metadata used by epilogues.
pub(super) type GroupGrid = ([f32; MR], [i32; MR]);

/// Stack-or-heap storage for `og` [`GroupGrid`] entries (avoids heap allocations for `o <= 512`).
#[allow(clippy::large_enum_variant)]
pub(super) enum GroupGridBuf {
    Stack { buf: [GroupGrid; 128], len: usize },
    Heap(Vec<GroupGrid>),
}

impl GroupGridBuf {
    pub(super) fn from_fn(og: usize, f: impl Fn(usize) -> GroupGrid) -> Self {
        if og <= 128 {
            let mut buf = [([0.0; MR], [0; MR]); 128];
            for (g, dst) in buf[..og].iter_mut().enumerate() {
                *dst = f(g);
            }
            Self::Stack { buf, len: og }
        } else {
            Self::Heap((0..og).map(f).collect())
        }
    }
    pub(super) fn as_slice(&self) -> &[GroupGrid] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v,
        }
    }
}

/// Validate `out` buffer lengths and prepare `(qptr, fptr, is_u8, group_out)` for [`conv`] and [`super::stem_u8`].
pub(super) fn prepare_qout(
    out: QOut<'_>,
    o: usize,
    u8_need: usize,
    f32_need: usize,
    label: &str,
) -> (OutPtr<u32>, OutPtr<f32>, bool, GroupGridBuf) {
    let og = o / 4;
    match out {
        QOut::U8 { data, grid } => {
            assert!(data.len() >= u8_need, "{label}: output too short");
            let pair = ([grid.inv(); MR], [grid.zero as i32; MR]);
            (
                OutPtr(data.as_mut_ptr()),
                OutPtr(std::ptr::null_mut()),
                true,
                GroupGridBuf::from_fn(og, |_| pair),
            )
        }
        QOut::U8PerChannel { data, grids } => {
            assert!(data.len() >= u8_need, "{label}: output too short");
            assert_eq!(grids.len(), o, "{label}: output grids length");
            let gbuf = GroupGridBuf::from_fn(og, |g| {
                let s = &grids[4 * g..4 * g + 4];
                ([0, 1, 2, 3].map(|i| s[i].inv()), [0, 1, 2, 3].map(|i| s[i].zero as i32))
            });
            (OutPtr(data.as_mut_ptr()), OutPtr(std::ptr::null_mut()), true, gbuf)
        }
        QOut::F32 { data } => {
            assert!(data.len() >= f32_need, "{label}: output too short");
            (
                OutPtr(std::ptr::null_mut()),
                OutPtr(data.as_mut_ptr()),
                false,
                GroupGridBuf::Stack { buf: [([0.0; MR], [0; MR]); 128], len: 0 },
            )
        }
    }
}

/// Smallest amount of work (MACs) worth a task of its own.
pub(super) const TASK_MACS: usize = 1 << 18;

#[cfg(test)]
pub(super) static TEST_TASK_MACS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn task_macs() -> usize {
    #[cfg(test)]
    if let t @ 1.. = TEST_TASK_MACS.load(std::sync::atomic::Ordering::Relaxed) {
        return t;
    }
    TASK_MACS
}

const SPLIT_CHANNELS_MAX: usize = 384 << 10;

/// Compute `(max_tasks, want, per_img)` task budget from total MACs, batch `n`, and `(threads, min_macs)`.
pub(super) fn task_budget(
    n: usize,
    macs: usize,
    (threads, min_macs): (usize, usize),
) -> (usize, usize, usize) {
    let serial_floor = if threads >= 16 { min_macs.saturating_mul(8) } else { min_macs.saturating_mul(2) };
    let max_tasks = (3 * threads).max(1);
    let want = if threads > 1 && macs >= serial_floor {
        max_tasks.min(macs / min_macs.max(1)).max(1)
    } else {
        n.min(threads.max(1)).max(1)
    };
    (max_tasks, want, want.div_ceil(n))
}

/// Task blocks `(chunks, channel groups)` per task for `n` images of `chunks` pixel chunks and `og` channel groups.
pub(super) fn plan(
    n: usize,
    chunks: usize,
    og: usize,
    unit: usize,
    input: usize,
    min_og_blk: usize,
    budget: (usize, usize),
) -> (usize, usize) {
    let macs = n.saturating_mul(chunks).saturating_mul(og).saturating_mul(unit);
    let (max_tasks, _, per_img) = task_budget(n, macs, budget);
    let align_ch = |cb: usize| if cb < chunks && !cb.is_multiple_of(2) { (cb + 1).min(chunks) } else { cb };
    if input <= SPLIT_CHANNELS_MAX {
        let cap_obs = if min_og_blk > 1 && chunks >= 2 && og >= min_og_blk { og / min_og_blk } else { og };
        let og_blk = og.div_ceil(per_img.min(cap_obs).max(1));
        let obs = og.div_ceil(og_blk);
        let want_c = ((per_img + obs / 2) / obs).clamp(1, (max_tasks / (n * obs)).max(1));
        (align_ch(chunks.div_ceil(want_c.min(chunks))), og_blk)
    } else {
        let ch_blk = align_ch(chunks.div_ceil(per_img.min(chunks)));
        let cbs = chunks.div_ceil(ch_blk);
        let want_o = ((per_img + cbs / 2) / cbs).clamp(1, (max_tasks / (n * cbs)).max(1));
        (ch_blk, og.div_ceil(want_o.min(og)))
    }
}

fn validate_conv_xs(xs: &[C4<'_>], in_zeros: Option<&[&[u8]]>, n: usize, h: usize, w: usize, cv: &QConv) {
    if let Some(zs) = in_zeros {
        assert_eq!(xs.len(), zs.len(), "q8::conv_per_channel: zero-point slice count");
    }
    assert_eq!(xs.iter().map(|x| x.c).sum::<usize>(), cv.c, "q8::conv: input channels");
    let hw = h.checked_mul(w).expect("q8::conv: h · w overflows");
    let mut ch = 0;
    for (i, x) in xs.iter().enumerate() {
        x.check(n, hw);
        if let Some(zs) = in_zeros {
            assert_eq!(zs[i].len(), x.c, "q8::conv_per_channel: zero-point length");
            assert_eq!(
                &cv.zeros[ch..ch + x.c],
                zs[i],
                "q8::conv: input zero point differs from the weights'"
            );
        } else {
            assert!(
                cv.zeros[ch..ch + x.c].iter().all(|&z| z == x.zero),
                "q8::conv: input zero point differs from the weights'"
            );
        }
        ch += x.c;
    }
}

/// `out = epilogue(conv(cat(xs)))` for `n` images of `h × w` (docs: [`super`]). `xs` are the input parts, in
/// channel order; `res` is a residual on the output's shape (C4, `[n][o / 4][oh · ow]`) and grid, added after
/// the activation. Runs on the current rayon pool; the result does not depend on its size.
pub fn conv(
    xs: &[C4<'_>],
    n: usize,
    h: usize,
    w: usize,
    cv: &QConv,
    res: Option<(C4<'_>, Grid)>,
    out: QOut<'_>,
) {
    validate_conv_xs(xs, None, n, h, w, cv);
    const STACK_O: usize = 256;
    let (mut res_stack, mut res_heap) = ([Grid { scale: 1.0, zero: 0 }; STACK_O], Vec::new());
    let res_pc = res.map(|(r, g)| {
        let gs: &[Grid] = if cv.o <= STACK_O {
            res_stack[..cv.o].fill(g);
            &res_stack[..cv.o]
        } else {
            res_heap = vec![g; cv.o];
            &res_heap
        };
        (r, gs)
    });
    conv_inner(xs, n, h, w, cv, res_pc, out);
}

/// Per-channel variant of [`conv`]: each input part carries its own per-channel zero points (`in_zeros`, checked
/// against the weights' packed zero points), `res` (if any) carries per-channel grids (`[o]`), and `out` may use
/// [`QOut::U8PerChannel`].
#[allow(clippy::too_many_arguments)]
pub fn conv_per_channel(
    xs: &[C4<'_>],
    in_zeros: &[&[u8]],
    n: usize,
    h: usize,
    w: usize,
    cv: &QConv,
    res: Option<(C4<'_>, &[Grid])>,
    out: QOut<'_>,
) {
    validate_conv_xs(xs, Some(in_zeros), n, h, w, cv);
    conv_inner(xs, n, h, w, cv, res, out);
}

fn conv_inner(
    xs: &[C4<'_>],
    n: usize,
    h: usize,
    w: usize,
    cv: &QConv,
    res: Option<(C4<'_>, &[Grid])>,
    out: QOut<'_>,
) {
    let (oh, ow) = cv.out_hw(h, w);
    assert!(
        conv_size(n, cv.c, cv.o, h, w, cv.k, cv.stride, cv.pad).is_some(),
        "q8::conv: {n} × {h}×{w} overflows"
    );
    let (ohw, og) = (oh * ow, cv.o / 4);
    if let Some((r, gs)) = &res {
        assert_eq!(r.c, cv.o, "q8::conv: residual channels");
        assert_eq!(gs.len(), cv.o, "q8::conv: residual grids length");
        r.check(n, ohw);
    }
    let (qptr, fptr, is_u8, group_out_buf) =
        prepare_qout(out, cv.o, n * og * ohw, n * cv.o * ohw, "q8::conv");
    let group_out = group_out_buf.as_slice();
    let group_res_buf = res.as_ref().map(|(_, gs)| {
        GroupGridBuf::from_fn(og, |g| {
            let s = &gs[4 * g..4 * g + 4];
            ([0, 1, 2, 3].map(|i| s[i].scale), [0, 1, 2, 3].map(|i| s[i].zero as i32))
        })
    });
    let group_res = group_res_buf.as_ref().map_or(&[][..], GroupGridBuf::as_slice);
    let res_view = res.map(|(r, _)| r);
    if n == 0 || ohw == 0 || og == 0 {
        return;
    }
    let single_part = cv.parts.len() == 1;
    #[cfg(target_arch = "x86_64")]
    let fused_isa = super::fused::active_isa();
    #[cfg(target_arch = "x86_64")]
    if let Some(isa) = fused_isa
        && single_part
        && cv.k == 3
        && cv.pad == 1
        && (cv.stride == 1
            || (cv.stride == 2
                && !(cv.o.saturating_mul(cv.c).saturating_mul(9) > (512 << 10)
                    && cv.c.saturating_mul(h.saturating_mul(w)) <= SPLIT_CHANNELS_MAX)))
    {
        let p0 = &cv.parts[0];
        let params = super::fused_3x3::Conv3x3Params {
            xs,
            n,
            h,
            w,
            oh,
            ow,
            groups: cv.c / 4,
            og,
            zeros: &cv.zeros,
            a: &p0.a,
            corr: &p0.corr,
            scale: &p0.scale,
            bias: &cv.bias,
            silu: cv.silu,
            is_u8,
            group_out,
            group_res,
            res_view,
            qptr,
            fptr,
        };
        // SAFETY: `isa` matches `active_isa()`; every slice and buffer extent was validated above.
        if unsafe { super::fused_3x3::try_run_3x3_strip(isa, &params, cv.stride, task_macs()) } {
            return;
        }
    }
    #[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
    let pointwise_multi = !single_part
        && cv.pointwise()
        && xs.len() == cv.parts.len()
        && xs.iter().zip(&cv.parts).all(|(x, p)| x.c / 4 == p.ks);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if super::kernel::uses_wasm_simd() {
        let skip_rows = (single_part && cv.pointwise()) || pointwise_multi;
        let rows_storage: Vec<Rows> =
            if skip_rows { Vec::new() } else { (0..n).map(|i| image_rows(xs, i, h, w, cv)).collect() };
        let wasm_args = super::wasm_simd::WasmConvArgs {
            xs,
            rows_storage: &rows_storage,
            skip_rows,
            n,
            h,
            w,
            oh,
            ow,
            cv,
            is_u8,
            group_out,
            group_res,
            res_view,
            qptr,
            fptr,
        };
        // SAFETY: all slice bounds and disjoint output ownership were validated above.
        unsafe { super::wasm_simd::run_conv_wasm(&wasm_args) };
        rows_storage.into_iter().filter(|r| !r.buf.is_empty()).for_each(|r| recycle(r.buf));
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let (direct_1x1_single, direct_1x1_multi) = (
        fused_isa.is_some()
            && single_part
            && cv.pointwise()
            && xs.len() <= super::fused::MAX_INLINE_1X1_PARTS,
        fused_isa.is_some() && pointwise_multi,
    );
    #[cfg(target_arch = "x86_64")]
    let skip_image_rows = direct_1x1_single || direct_1x1_multi;
    #[cfg(not(target_arch = "x86_64"))]
    let skip_image_rows = false;
    let rows_storage: Vec<Rows> =
        if skip_image_rows { Vec::new() } else { (0..n).map(|i| image_rows(xs, i, h, w, cv)).collect() };
    let r_n_total = if skip_image_rows { h * w } else { rows_storage[0].n };
    let chunks = r_n_total.div_ceil(NR);
    let min_og_blk =
        if cv.pointwise() && r_n_total >= 1024 && (32..=256).contains(&cv.ks) && og >= 16 { 4 } else { 1 };
    let (ch_blk, og_blk) = plan(
        n,
        chunks,
        og,
        MR * NR * cv.ks * 4,
        cv.c * r_n_total,
        min_og_blk,
        (rayon::current_num_threads(), task_macs()),
    );
    let (cbs, obs) = (chunks.div_ceil(ch_blk), og.div_ceil(og_blk));
    let (kern, zero_corr, unit_scale, tasks) = (kernel(), [0i32; MR], [1.0f32; MR], n * cbs * obs);
    let run_task = |t: usize| {
        let (img, rest) = (t / (cbs * obs), t % (cbs * obs));
        let (cb, ob) = (rest / obs, rest % obs);
        let (cb_start, cb_end) = (cb * ch_blk, ((cb + 1) * ch_blk).min(chunks));
        let (ob_start, ob_end) = (ob * og_blk, ((ob + 1) * og_blk).min(og));
        #[cfg(target_arch = "x86_64")]
        if let Some(isa) = fused_isa {
            let (r_rows, r_n, r_wq): (&[*const u32], usize, usize) = if skip_image_rows {
                (&[], h * w, w)
            } else {
                let r = &rows_storage[img];
                (&r.rows, r.n, r.wq)
            };
            let common = super::fused::TaskCommon {
                bias: &cv.bias,
                rows: r_rows,
                r_n,
                wq: r_wq,
                oh,
                ow,
                silu: cv.silu,
                is_u8,
                group_out,
                group_res,
                res_img_ptr: res_view
                    .as_ref()
                    .map_or(std::ptr::null(), |rv| rv.data[rv.offset + img * rv.img_stride..].as_ptr()),
                q_img_ptr: if is_u8 { qptr.at(img * og * ohw) } else { std::ptr::null_mut() },
                f_img_ptr: if !is_u8 { fptr.at(img * cv.o * ohw) } else { std::ptr::null_mut() },
                cb_start,
                cb_end,
                ob_start,
                ob_end,
            };
            if single_part {
                let p0 = &cv.parts[0];
                let mut inline_parts =
                    [(std::ptr::null::<u32>(), 0usize); super::fused::MAX_INLINE_1X1_PARTS];
                let b_mode = if direct_1x1_single {
                    if xs.len() == 1 {
                        super::fused::BMode::Pointwise1x1 {
                            base: xs[0].data[xs[0].offset + img * xs[0].img_stride..].as_ptr(),
                            hw: h * w,
                        }
                    } else {
                        for (i, x) in xs.iter().enumerate() {
                            inline_parts[i] = (x.data[x.offset + img * x.img_stride..].as_ptr(), x.c / 4);
                        }
                        super::fused::BMode::Pointwise1x1Parts { parts: &inline_parts[..xs.len()], hw: h * w }
                    }
                } else {
                    super::fused::BMode::Rows
                };
                let task = super::fused::SinglePartTask {
                    c: common,
                    ks: p0.ks,
                    a: &p0.a,
                    corr: &p0.corr,
                    scale: &p0.scale,
                    b_mode,
                };
                // SAFETY: `isa` matches `active_isa()`; every slice and disjoint task range was validated above.
                unsafe { super::fused::run_single_part(isa, &task) };
            } else {
                let make_slice = |i: usize| {
                    let p = &cv.parts[i];
                    super::fused::PartSlice {
                        ks: p.ks,
                        row_offset: p.row_offset,
                        a: &p.a,
                        corr: &p.corr,
                        scale: &p.scale,
                        b_base: if direct_1x1_multi {
                            xs[i].data[xs[i].offset + img * xs[i].img_stride..].as_ptr()
                        } else {
                            std::ptr::null()
                        },
                    }
                };
                let mut part_slices =
                    smallvec::SmallVec::<[super::fused::PartSlice<'_>; 8]>::with_capacity(cv.parts.len());
                part_slices.extend((0..cv.parts.len()).map(make_slice));
                let task = super::fused::MultiPartTask {
                    c: common,
                    parts: &part_slices,
                    pointwise_hw: if direct_1x1_multi { h * w } else { 0 },
                };
                // SAFETY: `isa` matches `active_isa()`; every slice and disjoint task range was validated above.
                unsafe { super::fused::run_multi_part(isa, &task) };
            }
            return;
        }
        let r = &rows_storage[img];
        let (mut acc, mut tile_f32): (Tile, TileF32) = ([[0; NR]; MR], [[0.0; NR]; MR]);
        let (mut resw, mut qw, mut fv) = ([0u32; NR], [0u32; NR], [[0f32; NR]; MR]);
        for chunk in cb_start..cb_end {
            let (col, cols) = (chunk * NR, NR.min(r.n - chunk * NR));
            let (oy0, ox0) = (col / r.wq, col % r.wq);
            let contiguous = cols == NR && (r.wq == ow || (oy0 < oh && ox0 + NR <= ow));
            let mut pix = [usize::MAX; NR];
            if contiguous {
                pix[0] = if r.wq == ow { col } else { oy0 * ow + ox0 };
            } else {
                let (mut oy, mut ox) = (oy0, ox0);
                for px in pix.iter_mut().take(cols) {
                    if oy < oh && ox < ow {
                        *px = oy * ow + ox;
                    }
                    ox += 1;
                    if ox == r.wq {
                        (oy, ox) = (oy + 1, 0);
                    }
                }
            }
            for g in ob_start..ob_end {
                let res_direct_ptr = if let Some(rv) = &res_view {
                    let base = rv.offset + img * rv.img_stride + g * ohw;
                    if contiguous {
                        rv.data[base + pix[0]..].as_ptr()
                    } else {
                        for (d, &px) in resw.iter_mut().zip(&pix) {
                            *d = if px == usize::MAX { 0 } else { rv.data[base + px] };
                        }
                        resw.as_ptr()
                    }
                } else {
                    std::ptr::null()
                };
                let (corr, scale): (&[i32; MR], &[f32; MR]) = if single_part {
                    let p0 = &cv.parts[0];
                    // SAFETY: panel holds `ks · MR` words; every row has `col + NR` readable words.
                    unsafe { kern(p0.ks, p0.a[g * p0.ks * MR..].as_ptr(), r.rows.as_ptr(), col, &mut acc) };
                    (
                        p0.corr[4 * g..4 * g + 4].try_into().unwrap(),
                        p0.scale[4 * g..4 * g + 4].try_into().unwrap(),
                    )
                } else {
                    tile_f32 = [[0.0; NR]; MR];
                    for part in &cv.parts {
                        // SAFETY: each part's panel and row slice have validated extents.
                        unsafe {
                            kern(
                                part.ks,
                                part.a[g * part.ks * MR..].as_ptr(),
                                r.rows[part.row_offset..].as_ptr(),
                                col,
                                &mut acc,
                            )
                        };
                        accumulate_part_f32(
                            &acc,
                            part.corr[4 * g..4 * g + 4].try_into().unwrap(),
                            part.scale[4 * g..4 * g + 4].try_into().unwrap(),
                            &mut tile_f32,
                        );
                    }
                    (&zero_corr, &unit_scale)
                };
                let e = Epi {
                    corr,
                    scale,
                    bias: cv.bias[4 * g..4 * g + 4].try_into().unwrap(),
                    silu: cv.silu,
                    res: res_view.as_ref().map(|_| (&group_res[g].0, &group_res[g].1)),
                    out: if is_u8 {
                        Out::U8 { inv: &group_out[g].0, zero: &group_out[g].1 }
                    } else {
                        Out::F32
                    },
                };
                if is_u8 && contiguous {
                    let dst = qptr.at((img * og + g) * ohw + pix[0]);
                    // SAFETY: disjoint `NR`-word slice in `qptr`; `res_direct_ptr` valid when `res` is Some.
                    unsafe {
                        if single_part {
                            e.apply_full_u8_direct(&acc, res_direct_ptr, dst)
                        } else {
                            e.apply_f32_full_u8_direct(&tile_f32, res_direct_ptr, dst)
                        }
                    }
                    continue;
                }
                if let Some(rv) = &res_view
                    && contiguous
                {
                    let off = rv.offset + img * rv.img_stride + g * ohw + pix[0];
                    resw.copy_from_slice(&rv.data[off..off + NR]);
                }
                match (single_part, cols == NR) {
                    (true, true) => e.apply_full(&acc, &resw, &mut qw, &mut fv),
                    (true, false) => e.apply(&acc, cols, &resw, &mut qw, &mut fv),
                    (false, true) => e.apply_f32_full(&tile_f32, &resw, &mut qw, &mut fv),
                    (false, false) => e.apply_f32(&tile_f32, cols, &resw, &mut qw, &mut fv),
                }
                if is_u8 {
                    let base = (img * og + g) * ohw;
                    for (j, &px) in pix[..cols].iter().enumerate().filter(|&(_, &p)| p != usize::MAX) {
                        // SAFETY: (img, g, px) is this task's own output word, inside `data`.
                        unsafe { *qptr.at(base + px) = qw[j] };
                    }
                } else {
                    for (rr, row) in fv.iter().enumerate() {
                        let base = (img * cv.o + 4 * g + rr) * ohw;
                        if contiguous {
                            // SAFETY: the NR values at `base + pix[0]` are this task's own outputs.
                            unsafe {
                                std::ptr::copy_nonoverlapping(row.as_ptr(), fptr.at(base + pix[0]), NR)
                            };
                        } else {
                            for (j, &px) in pix[..cols].iter().enumerate().filter(|&(_, &p)| p != usize::MAX)
                            {
                                // SAFETY: as above, for the f32 output.
                                unsafe { *fptr.at(base + px) = row[j] };
                            }
                        }
                    }
                }
            }
        }
    };
    if tasks <= 1 {
        (0..tasks).for_each(run_task)
    } else {
        crate::cpu::par_for(tasks, &run_task)
    };
    rows_storage.into_iter().for_each(|r| recycle(r.buf));
}
