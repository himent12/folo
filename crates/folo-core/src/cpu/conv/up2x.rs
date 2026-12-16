//! Native nearest-neighbor 2× then 3×3 convolution. The two-tap boundary
//! between adjacent input sites appears twice in the expanded result.

use super::winograd::try_transform_weights_g;
use crate::cpu::gemm::{MIN_SPLIT_K, MR, NR, gemm_packed_a_strided_b_serial};
use crate::cpu::{PooledSlice, alloc_uninit, derived_key, f32s, recycle, snapshot_into};
use crate::ops::with_views_of;
use crate::{DType, Result, Tensor};
use rayon::prelude::*;

// Bound the live transformed activation + product buffers to 64 MiB, the
// input copy and result to another 64 MiB each. Keep the stricter nine-plane
// limit for batches. Split wide grids into row strips or output panels.
const SCRATCH: usize = 1 << 24;
const FLOAT_LIMIT: usize = SCRATCH / 9;
const D: [usize; 5] = [0, 0, 1, 2, 2];
const G: [usize; 5] = [0, 1, 2, 1, 3];

#[derive(Copy, Clone)]
struct Grid {
    c: usize,
    o: usize,
    h: usize,
    w: usize,
}

/// Native F32 2× nearest-neighbor upsampling followed by an OIHW 3×3
/// convolution with unit stride and one pixel of padding. A `None` result
/// requests the caller's ordinary convolution. Only for inference under
/// `no_grad`. The different evaluation order changes F32 rounding.
pub fn try_project_up2x(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Option<Tensor>> {
    let inputs = [x, weight, bias.unwrap_or(weight)];
    if crate::is_grad_enabled() || inputs.iter().any(|v| !v.device().is_cpu() || v.dtype() != DType::F32) {
        return Ok(None);
    }
    let ([b, c, h, w], [o, cw, 3, 3]) = (x.dims(), weight.dims()) else { return Ok(None) };
    let (b, c, h, w, o) = (*b, *c, *h, *w, *o);
    let area = h.saturating_mul(w);
    let sites = b.saturating_mul(o).saturating_mul(area);
    if b == 0
        // A split-K GEMM can materialize several additional copies of
        // the projected planes. Keep those reductions off this path.
        || !(1..MIN_SPLIT_K).contains(&c)
        || o == 0
        || c != *cw
        || !(64..=FLOAT_LIMIT).contains(&area)
        || sites > SCRATCH / 4
        || (b > 1 && sites > FLOAT_LIMIT)
        || x.numel() > SCRATCH
        || c.saturating_mul(o) > FLOAT_LIMIT
        || bias.is_some_and(|v| v.dims() != [o])
    {
        return Ok(None);
    }
    let grid = Grid { c, o, h, w };
    let pairs = grid.pairs();
    let mut data = alloc_uninit(x.numel());
    let mut shift = bias.map(|_| vec![0.; o]);
    // Copy the activations and bias from the same locked view as the
    // filter transform. Release all locks before entering Rayon.
    let cached = with_views_of(inputs, |[input, wt, offset]| -> Result<_> {
        const OP: &str = "project_up2x";
        let wts = f32s(&wt, OP)?;
        let name = if pairs { "paired 2x filter" } else { "nine 2x filter" };
        let filter = wt.derived(derived_key(name, wt.layout), || {
            if let Some(r) = wt.layout.contiguous_range() {
                Filter::new(&wts[r], grid, pairs)
            } else {
                let mut packed = vec![0.; wt.layout.numel()];
                snapshot_into(wts, wt.layout, &mut packed);
                Filter::new(&packed, grid, pairs)
            }
        });
        if filter.is_some() {
            snapshot_into(f32s(&input, OP)?, input.layout, &mut data);
            if let Some(out) = &mut shift {
                snapshot_into(f32s(&offset, OP)?, offset.layout, out);
            }
        }
        Ok(filter)
    })?;
    let data = PooledSlice::Owned(data);
    let Some(filter) = cached.as_ref() else { return Ok(None) };
    let mut y = alloc_uninit(b * o * area * 4);
    // Let independent samples overlap the short transforms and reductions.
    // Divide the scratch budget across the batch. If a complete tile row
    // cannot fit in one share, process samples one at a time instead.
    let budget = SCRATCH / b;
    let valid = if b > 1 && (!pairs || grid.band_rows(budget) > 0) {
        data.par_chunks_exact(c * area)
            .zip(y.par_chunks_exact_mut(o * 4 * area))
            .all(|(src, dst)| grid.compute(src, filter, shift.as_deref(), dst, pairs, budget))
    } else {
        data.chunks_exact(c * area)
            .zip(y.chunks_exact_mut(o * 4 * area))
            .all(|(src, dst)| grid.compute(src, filter, shift.as_deref(), dst, pairs, SCRATCH))
    };
    if !valid {
        recycle(y);
        return Ok(None);
    }
    Tensor::from_vec(y, [b, o, h * 2, w * 2]).map(Some)
}

struct Filter {
    data: Vec<f32>,
    peak: Vec<f32>,
}

impl Filter {
    fn new(src: &[f32], g: Grid, pairs: bool) -> Option<Self> {
        let (c, o) = (g.c, g.o);
        let data = if pairs {
            try_transform_weights_g::<4, 16>(src, o, c, true, |[a, b, d]| [d, b, a - d, a])?
        } else {
            return Self::dense(src, g);
        };
        let stride = o.div_ceil(MR) * MR * c;
        let mut peak = vec![0f32; stride];
        for panel in data.chunks_exact(stride) {
            for (p, &u) in peak.iter_mut().zip(panel) {
                *p = p.max(u.abs());
            }
        }
        Some(Self { data, peak })
    }
    fn dense(src: &[f32], g: Grid) -> Option<Self> {
        let Grid { c, o, .. } = g;
        let mut data = vec![0f32; 9 * o * c];
        let mut peak = vec![0f32; o.div_ceil(MR) * MR * c];
        for (j, taps) in src.as_chunks::<9>().0.iter().enumerate() {
            let (oc, ic) = (j / c, j % c);
            let i = (oc / MR * c + ic) * MR + oc % MR;
            for (r, &x) in taps.iter().enumerate() {
                if !x.is_finite() {
                    return None;
                }
                data[(oc * 9 + r) * c + ic] = x;
                peak[i] = peak[i].max(x.abs());
            }
        }
        Some(Self { data, peak })
    }
    fn safe(&self, peaks: &[f32]) -> bool {
        // Bound the sensitivity of both an individual early term and
        // the entire dot to subsequent F32 rounding. An exactly zero
        // product cannot round a finite partial sum a second time.
        self.peak.chunks_exact(peaks.len() * MR).all(|block| {
            let mut total = [0f64; MR];
            let mut largest = [0f64; MR];
            let mut active = [0usize; MR];
            for (row, &x) in block.as_chunks::<MR>().0.iter().zip(peaks) {
                for i in 0..MR {
                    let p = f64::from(row[i]) * f64::from(x);
                    total[i] += p;
                    largest[i] = largest[i].max(p);
                    active[i] += usize::from(p != 0.);
                }
            }
            (0..MR).all(|i| {
                // gamma_n = n u / (1 - n u), u = 2^-24. The second
                // comparison also rejects NaN even if max ignored it.
                let n = active[i] as f64;
                let gamma = n / (16_777_216. - n);
                gamma * largest[i] <= 3e-5 && gamma * total[i] <= 1. / 512.
            })
        })
    }
}

impl Grid {
    fn pairs(self) -> bool {
        let Self { h, w, c, o } = self;
        let t = h * w / 4;
        (64..=256).contains(&c)
            && (64..=256).contains(&o)
            && h.is_multiple_of(2)
            && w.is_multiple_of(2)
            && t >= 64
            && t.is_multiple_of(NR)
            && self.band_rows(SCRATCH) > 0
    }
    // Take a strip of complete rows. The minimum row count is the
    // smallest one making the number of tiles a multiple of NR. The
    // last (short) strip satisfies the same divisibility condition.
    fn band_rows(self, limit: usize) -> usize {
        let Self { h, w, c, o } = self;
        let tw = w / 2;
        const {
            assert!(NR.is_power_of_two());
        }
        let unit = NR / (tw & tw.wrapping_neg()).min(NR);
        let room = limit.saturating_sub(10 * tw * o + NR * c);
        // The serial crossover is earlier on wide inputs.
        let target: usize = if rayon::current_num_threads() == 1 { 512 } else { 1024 };
        let tiles = (room / (9 * c + 25 * o)).min(target.max(tw * unit));
        (tiles / (tw * unit) * unit).min(h / 2)
    }
    fn compute(
        self,
        src: &[f32],
        filter: &Filter,
        bias: Option<&[f32]>,
        dst: &mut [f32],
        pairs: bool,
        limit: usize,
    ) -> bool {
        let Self { h, w, c, o } = self;
        let area = h * w;
        if !pairs {
            let peaks: Vec<f32> = src.par_chunks_exact(area).map(max_abs).collect();
            if !filter.safe(&peaks) {
                return false;
            }
            let rows = o.min(limit / (9 * area));
            for (p, output) in dst.chunks_mut(rows * 4 * area).enumerate() {
                let first = p * rows;
                let count = output.len() / (4 * area);
                let mut q = alloc_uninit(count * 9 * area);
                use crate::cpu::gemm::{Strided, gemm_ex};
                let a = Strided::lhs(&filter.data, first * 9 * c, c, 1);
                let b = Strided::rhs(src, 0, area, 1);
                gemm_ex(count * 9, area, c, &a, &b, &mut q, area, false, rayon::current_num_threads(), None);
                let zeros = vec![0.; w];
                let apply = |i: usize, plane: &mut [f32]| {
                    let taps = &q[i * 9 * area..(i + 1) * 9 * area];
                    sum_plane(taps, plane, h, w, bias.map_or(0., |b| b[first + i]), &zeros);
                };
                crate::cpu::run_par_chunks(output, 4 * area, output.len() >= 16384, apply);
                recycle(q);
            }
        } else {
            let rows = self.band_rows(limit);
            let tw = w / 2;
            let cap = rows * tw;
            let mut peaks = vec![0u32; c];
            let mut v = alloc_uninit((cap * 9 + NR) * c);
            let mut m = alloc_uninit(cap * 25 * o);
            // Only two partial rows cross each strip boundary. The next
            // strip completes both in exactly the original summation order.
            let mut carry = vec![0f32; 10 * tw * o];
            for start in (0..h / 2).step_by(rows) {
                let count = rows.min(h / 2 - start);
                let n = count * tw;
                let product = &mut m[..n * 25 * o];
                let input = &mut v[..(n * 9 + NR) * c];
                self.input(src, start, count, input, &mut peaks);
                self.products(input, &filter.data, n, product);
                self.output(product, start, bias, dst, &mut carry);
            }
            recycle(m);
            recycle(v);
            let peaks: Vec<_> = peaks.into_iter().map(f32::from_bits).collect();
            if !filter.safe(&peaks) {
                return false;
            }
        }
        dst.par_chunks(8192).all(|z| z.iter().fold(0u32, |bits, x| bits | u32::from(!x.is_finite())) == 0)
    }

    fn input(self, src: &[f32], start: usize, rows: usize, v: &mut [f32], peaks: &mut [u32]) {
        let Self { h, w, .. } = self;
        let n = rows * (w / 2);
        // Offset consecutive channel starts by one cache line on grids
        // where all channels would otherwise map to the same cache sets.
        v.par_chunks_mut(n * 9 + NR).zip(src.par_chunks(h * w)).zip(peaks.par_iter_mut()).for_each(
            |((d, s), peak)| {
                d[9 * n..].fill(0.);
                let s = &s[2 * start * w..];
                for y in 0..rows {
                    let a = &s[2 * y * w..(2 * y + 1) * w];
                    let b = &s[(2 * y + 1) * w..(2 * y + 2) * w];
                    for j in 0..w / 2 {
                        let k = y * (w / 2) + j;
                        let l = a[2 * j];
                        let r = a[2 * j + 1];
                        let t = b[2 * j];
                        let u = b[2 * j + 1];
                        d[k] = l;
                        d[n + k] = l - r;
                        d[2 * n + k] = r;
                        d[3 * n + k] = l - t;
                        d[4 * n + k] = (l - r) - (t - u);
                        d[5 * n + k] = r - u;
                        d[6 * n + k] = t;
                        d[7 * n + k] = t - u;
                        d[8 * n + k] = u;
                    }
                }
                *peak = (*peak).max(max_abs(d).to_bits());
            },
        );
    }
    fn products(self, v: &[f32], u: &[f32], n: usize, m: &mut [f32]) {
        let Self { c, o, .. } = self;
        m.par_chunks_mut(o * n).enumerate().for_each(|(plane, dst)| {
            let (y, x) = (plane / 5, plane % 5);
            let i = (D[y] * 3 + D[x]) * n;
            let j = (G[y] * 4 + G[x]) * c * o.div_ceil(MR) * MR;
            gemm_packed_a_strided_b_serial(o, n, c, &u[j..], &v[i..], 9 * n + NR, dst, n);
        });
    }

    // Vertical reconstruction leaves five horizontal terms per output
    // row. Finish the pending last row of the previous strip, then
    // the rows in this one (except its last, unless at the image edge).
    fn output(self, m: &[f32], start: usize, bias: Option<&[f32]>, out: &mut [f32], carry: &mut [f32]) {
        let Self { o, h, w, .. } = self;
        let tw = w / 2;
        let n = m.len() / (25 * o);
        let rows = n / tw;
        out.par_chunks_mut(4 * h * w).zip(carry.par_chunks_mut(10 * tw)).enumerate().for_each_init(
            || vec![0f32; 25 * tw],
            |tmp, (oc, (dst, edge))| {
                let base_at = |x: usize, y: usize, t: usize| ((y * 5 + x) * o + oc) * n + t * tw;
                let b = bias.map_or(0., |b| b[oc]);
                let (last, partial) = edge.split_at_mut(5 * tw);
                for ty in 0..rows {
                    let resume = ty == 0 && start > 0;
                    let save = ty + 1 == rows && start + rows < h / 2;
                    for x in 0..5 {
                        let a = base_at(x, 0, ty);
                        let step = 5 * o * n;
                        let m0 = &m[a..a + tw];
                        let m1 = &m[a + step..a + step + tw];
                        let m2 = &m[a + step * 2..a + step * 2 + tw];
                        let m3 = &m[a + step * 3..a + step * 3 + tw];
                        let m4 = &m[a + step * 4..a + step * 4 + tw];
                        let prev = base_at(x, 4, ty.saturating_sub(1));
                        let next = base_at(x, 0, (ty + 1).min(rows - 1));
                        let prev = if ty == 0 { &last[x * tw..(x + 1) * tw] } else { &m[prev..prev + tw] };
                        let next = &m[next..next + tw];
                        for i in 0..tw {
                            let j = x * tw + i;
                            if resume {
                                tmp[j] = partial[j] + m0[i];
                            }
                            let shared = m2[i] + m0[i] + m4[i];
                            tmp[5 * tw + j] = m1[i] + m0[i] + prev[i];
                            tmp[10 * tw + j] = m1[i] + shared;
                            tmp[15 * tw + j] = m3[i] + shared;
                            let tail = m3[i] + m4[i];
                            tmp[20 * tw + j] = if ty + 1 < rows {
                                tail + next[i]
                            } else if save {
                                tail
                            } else {
                                tail + 0.
                            };
                        }
                        if save {
                            last[x * tw..(x + 1) * tw].copy_from_slice(m4);
                        }
                    }
                    if save {
                        partial.copy_from_slice(&tmp[20 * tw..]);
                    }
                    let begin = usize::from(!resume) * 5 * tw;
                    let end = (5 - usize::from(save)) * 5 * tw;
                    let row = 4 * (start + ty) - usize::from(resume);
                    for (s, d) in
                        tmp[begin..end].chunks_exact(5 * tw).zip(dst[row * 2 * w..].chunks_mut(2 * w))
                    {
                        horizontal(s, d, tw, b);
                    }
                }
            },
        );
    }
}

fn horizontal(s: &[f32], d: &mut [f32], tw: usize, b: f32) {
    let (a, b0, c, d0, e) =
        (&s[..tw], &s[tw..2 * tw], &s[2 * tw..3 * tw], &s[3 * tw..4 * tw], &s[4 * tw..5 * tw]);
    let mut left = a[0];
    for i in 0..tw {
        let center = a[i] + e[i] + c[i];
        let right = if i + 1 < tw { e[i] + a[i + 1] } else { e[i] };
        let p = b0[i] + b;
        let q = d0[i] + b;
        d[4 * i] = left + p;
        d[4 * i + 1] = center + p;
        d[4 * i + 2] = center + q;
        d[4 * i + 3] = right + q;
        left = right;
    }
}

// Use positive float bits to compare magnitudes in vector lanes. An infinity
// or NaN maps to a bound that rejects the grid in the finite mass check.
fn max_abs(a: &[f32]) -> f32 {
    let hi = a.iter().fold(0u32, |p, x| p.max(x.to_bits() & 0x7fff_ffff));
    f32::from_bits(hi)
}

fn sum_plane(q: &[f32], out: &mut [f32], h: usize, w: usize, bias: f32, zeros: &[f32]) {
    let area = h * w;
    for (y, dst) in out.chunks_exact_mut(2 * w).enumerate() {
        let row = |tap: usize, i: usize| &q[tap * area + i * w..tap * area + (i + 1) * w];
        let column = |k: usize| {
            let top = if y == 0 { zeros } else { row(k, (y - 1) / 2) };
            let mid = row(k + 3, y / 2);
            let bottom = if y + 1 == 2 * h { zeros } else { row(k + 6, y.div_ceil(2)) };
            move |x: usize| top[x] + mid[x] + bottom[x]
        };
        let (left, center, right) = (column(0), column(1), column(2));
        let mut cur = center(0) + bias;
        dst[0] = cur + right(0);
        for x in 0..w - 1 {
            let edge = left(x) + right(x + 1);
            dst[2 * x + 1] = cur + edge;
            cur = center(x + 1) + bias;
            dst[2 * x + 2] = cur + edge;
        }
        dst[2 * w - 1] = cur + left(w - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{no_grad, rng::Rng};

    fn check(x: &Tensor, w: &Tensor, b: Option<&Tensor>, tol: f32) -> Result<Vec<f32>> {
        let want = x.conv2d_up2x(w, b)?;
        let y = try_project_up2x(x, w, b)?.expect("eligible projection");
        assert_eq!(y.dims(), want.dims());
        let result = y.to_vec::<f32>()?;
        for (i, (got, expected)) in result.iter().zip(want.to_vec::<f32>()?).enumerate() {
            assert!(
                (got - expected).abs() <= tol * (1. + expected.abs()),
                "element {i}: {got} vs {expected}"
            );
        }
        Ok(result)
    }

    #[test]
    fn paired_impulses_cover_every_tap_and_cross_tile_boundaries() -> Result<()> {
        let _guard = no_grad();
        let mut data = vec![0.; 64 * 16 * 16];
        for (i, j) in [0, 1, 15, 2 * 16 + 1, 7 * 16 + 8, 15 * 16, 255].into_iter().enumerate() {
            data[j] = (i + 1) as f32;
        }
        let x = Tensor::from_vec(data, [1, 64, 16, 16])?;
        let mut bank = vec![0.; 64 * 64 * 9];
        for i in 0..9 {
            bank[i * 64 * 9 + i] = 1.;
        }
        let w = Tensor::from_vec(bank, [64, 64, 3, 3])?;
        assert!(Grid { c: 64, o: 64, h: 16, w: 16 }.pairs());
        check(&x, &w, None, 0.)?;
        Ok(())
    }

    #[test]
    fn paired_strides_worker_counts_and_filter_invalidation() -> Result<()> {
        let mut rng = Rng::seed(34108);
        let x = Tensor::randn([2, 64, 24, 16], 0., 0.7, &mut rng).transpose(2, 3)?;
        let storage = Tensor::randn([2, 65, 64, 3, 3], 0., 0.04, &mut rng);
        let [a, b] = [0, 1].map(|i| storage.narrow(0, i, 1).unwrap().reshape([65, 64, 3, 3]).unwrap());
        let w = a.transpose(2, 3)?;
        let bias = Tensor::randn([65], 0., 0.1, &mut rng);
        assert!(try_project_up2x(&x, &w, Some(&bias))?.is_none());
        let run = |threads| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let _guard = no_grad();
                check(&x, &w, Some(&bias), 9e-6)
            })
        };
        let y = run(1)?;
        assert_eq!(y, run(4)?);
        let _guard = no_grad();
        assert_ne!(y, check(&x, &b, Some(&bias), 9e-6)?);
        a.copy_from(&Tensor::zeros(a.dims()))?;
        assert_ne!(y, check(&x, &w, Some(&bias), 0.)?);
        Ok(())
    }

    #[test]
    fn dense_remainder_shapes_and_shared_storage_are_safe() -> Result<()> {
        let _guard = no_grad();
        let mut rng = Rng::seed(9743);
        let all = Tensor::randn([2, 3, 65], 0., 0.14, &mut rng);
        let w = all.narrow(2, 0, 9)?.reshape([2, 3, 3, 3])?;
        let bias = all.narrow(1, 0, 1)?.narrow(2, 0, 1)?.reshape([2])?;
        for [h, wid] in [[1, 65], [65, 1], [5, 13]] {
            check(&all.reshape([2, 3, h, wid])?, &w, Some(&bias), 2e-6)?;
        }
        let x = Tensor::randn([1, 64, 18, 18], 0., 0.21, &mut rng);
        let w = Tensor::randn([64, 64, 3, 3], 0., 0.04, &mut rng);
        assert!(!Grid { c: 64, o: 64, h: 18, w: 18 }.pairs());
        check(&x, &w, None, 9e-6)?;
        assert!(try_project_up2x(&x, &w, Some(&bias))?.is_none());
        assert!(try_project_up2x(&x, &w, Some(&Tensor::full([64], f32::NAN)))?.is_none());
        Ok(())
    }

    #[test]
    fn split_rows_and_channel_panels_agree_with_full_grid() {
        for g in [Grid { c: 64, o: 65, h: 16, w: 16 }, Grid { c: 64, o: 65, h: 10, w: 32 }] {
            assert!(g.band_rows(70000) > 0 && g.band_rows(70000) < g.h / 2);
            let wide = Grid { c: 96, o: 64, h: 96, w: 320 };
            assert!(wide.band_rows(SCRATCH) < wide.h / 2);
            let mut rng = Rng::seed(541);
            let values = |rng: &mut Rng, n| Tensor::randn([n], 0., 0.15, rng).to_vec::<f32>().unwrap();
            let src = values(&mut rng, g.c * g.h * g.w);
            let weight = values(&mut rng, 9 * g.c * g.o);
            let bias = values(&mut rng, g.o);
            for paired in [false, true] {
                let filter = Filter::new(&weight, g, paired).unwrap();
                let run = |limit| {
                    let mut out = vec![f32::NAN; 4 * g.o * g.h * g.w];
                    assert!(g.compute(&src, &filter, Some(&bias), &mut out, paired, limit));
                    out
                };
                let full = run(SCRATCH);
                assert_eq!(run(70000), full);
                assert_eq!(run(102400), full);
            }
        }
    }

    #[test]
    fn scale_screen_tracks_every_strip_channel_and_cached_value() -> Result<()> {
        let _guard = no_grad();
        let mut terms = vec![0f32; 64 * 64 * 9];
        // The second nonzero channel exposes the first to another rounding step.
        terms[4] = 1.;
        terms[13] = 1.;
        let w = Tensor::from_vec(terms, [64, 64, 3, 3])?;
        let mut x = vec![0.; 64 * 16 * 16];
        x[0] = 260.;
        let input = Tensor::from_vec(x.clone(), [1, 64, 16, 16])?;
        assert!(try_project_up2x(&input, &w, None)?.is_some());
        x[511] = 260.;
        let active = Tensor::from_vec(x, [1, 64, 16, 16])?;
        assert!(try_project_up2x(&active, &w, None)?.is_none());
        let mut huge = vec![0.; 64 * 64 * 9];
        huge[0] = f32::MAX;
        huge[2] = -f32::MAX;
        w.copy_from(&Tensor::from_vec(huge, [64, 64, 3, 3])?)?;
        assert!(try_project_up2x(&Tensor::zeros(input.dims()), &w, None)?.is_none());
        w.copy_from(&Tensor::zeros(w.dims()))?;
        assert!(try_project_up2x(&input, &w, None)?.is_some());
        assert!(try_project_up2x(&Tensor::full(input.dims(), f32::NAN), &w, None)?.is_none());
        Ok(())
    }

    #[test]
    fn batched_projection_matches_independent_samples_for_paired_and_dense_grids() -> Result<()> {
        let mut rng = Rng::seed(105);
        let weights = Tensor::randn([64, 64, 3, 3], 0., 0.03, &mut rng);
        let bias = Tensor::randn([64], 0., 0.1, &mut rng);
        let run = |x: &Tensor| try_project_up2x(x, &weights, Some(&bias))?.unwrap().to_vec::<f32>();
        for (h, w) in [(9, 16), (16, 16)] {
            let x = Tensor::randn([4, 64, h, w], 0., 0.3, &mut rng);
            rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| -> Result<()> {
                let _guard = no_grad();
                let out = run(&x)?;
                for (i, image) in out.chunks_exact(64 * 4 * h * w).enumerate() {
                    assert_eq!(image, run(&x.narrow(0, i, 1)?)?);
                }
                // A single unsafe image rejects the batch.
                x.narrow(0, 3, 1)?.copy_from(&Tensor::full([1, 64, h, w], f32::NAN))?;
                assert!(try_project_up2x(&x, &weights, Some(&bias))?.is_none());
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn many_small_channels_after_a_large_term_fall_back_before_cancellation() -> Result<()> {
        let _guard = no_grad();
        let mut src = vec![0.; 256 * 16 * 16];
        let mut taps = vec![0.; 64 * 256 * 9];
        let tiny = 1. / 131_072.;
        for i in 0..256 {
            src[256 * i] = if i == 0 { 400. } else { tiny };
            taps[i * 9 + 5] = 1.;
            if i > 0 {
                taps[i * 9 + 3] = 1.;
            }
        }
        let x = Tensor::from_vec(src, [1, 256, 16, 16])?;
        let w = Tensor::from_vec(taps, [64, 256, 3, 3])?;
        // Each addition of 2^-17 after 400 rounds back to 400. At
        // column 1 the large contribution cancels and only the small
        // left taps remain. Ordinary convolution never adds the 400.
        assert!(Grid { c: 256, o: 64, h: 16, w: 16 }.pairs());
        assert_eq!(x.conv2d_up2x(&w, None)?.to_vec::<f32>()?[1], 255. * tiny);
        assert!(try_project_up2x(&x, &w, None)?.is_none());
        // The nine-plane path has channel reductions too.
        let odd = x.narrow(3, 0, 15)?;
        assert!(try_project_up2x(&odd, &w, None)?.is_none());
        Ok(())
    }

    #[test]
    fn split_k_product_buffers_cannot_exceed_the_projection_budget() -> Result<()> {
        let _guard = no_grad();
        // Eight 8 MiB shares. The 62 * 9 planes per image fit on their
        // own, but the split-K partial sums would exceed each share.
        let zero = Tensor::zeros([1]);
        let x = zero.broadcast_to([8, 8192, 16, 16])?;
        let w = zero.broadcast_to([62, 8192, 3, 3])?;
        assert!(try_project_up2x(&x, &w, None)?.is_none());

        // Check both sides of the decision with a small nine-tap grid.
        for c in [MIN_SPLIT_K - 1, MIN_SPLIT_K] {
            let x = zero.broadcast_to([1, c, 8, 8])?;
            let w = zero.broadcast_to([1, c, 3, 3])?;
            assert_eq!(try_project_up2x(&x, &w, None)?.is_some(), c < MIN_SPLIT_K);
        }
        Ok(())
    }

    #[test]
    fn scale_screen_counts_only_contributing_channels_and_checks_the_whole_dot() {
        let filter = Filter { data: Vec::new(), peak: vec![1.; 256 * MR] };
        let mut peaks = vec![0.; 256];
        peaks[0] = 260.;
        assert!(filter.safe(&peaks));
        // An early term exceeds the roundoff threshold even though
        // the total bound on the transformed dot is below 1/512.
        peaks.fill(0.00001);
        peaks[0] = 4.;
        assert!(!filter.safe(&peaks));
        // Each term passes alone. The entire reduction does not.
        peaks.fill(1.);
        assert!(!filter.safe(&peaks));
        peaks.fill(0.05);
        assert!(filter.safe(&peaks));
    }

    #[test]
    fn extreme_values_request_the_original_graph() -> Result<()> {
        let _guard = no_grad();
        let mut input = vec![0.; 64 * 16 * 16];
        input[0] = 1.;
        input[1] = 67108864.;
        let x = Tensor::from_vec(input, [1, 64, 16, 16])?;
        let mut bank = vec![0.; 64 * 64 * 9];
        bank[0] = 1.;
        let w = Tensor::from_vec(bank, [64, 64, 3, 3])?;
        assert!(try_project_up2x(&x, &w, None)?.is_none());
        let w = Tensor::full([64, 64, 3, 3], f32::MAX);
        assert!(try_project_up2x(&x, &w, None)?.is_none());
        Ok(())
    }
}
