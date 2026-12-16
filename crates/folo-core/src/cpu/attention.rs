//! CPU inference for self-attention. Carry eight queries down a key column
//! together. One register lane follows one query, so neither dot products
//! nor normalization need a horizontal reduction or a change of sum order.

use super::{alloc_uninit, snapshots_f32};
use crate::backend::FlashAttnParams;
use crate::{Result, Tensor};
use rayon::prelude::*;

const QUERIES: usize = 8;
const KEYS: usize = 4;
const _: () = assert!(QUERIES.is_multiple_of(KEYS));
const COLS: usize = 8;
const MAX_DEPTH: usize = 128;
type Row = [f32; QUERIES];

/// The caller has already validated the three CPU F32 tensors.
pub(crate) fn forward([q, k, v]: [&Tensor; 3], p: FlashAttnParams) -> Result<Option<Tensor>> {
    let (b, h, n, d) = q.dims4()?;
    if p.save_lse
        || p.causal
        || crate::is_grad_enabled()
        || b == 0
        || h == 0
        || k.dims()[2] != n
        || !(64..=4096).contains(&n)
        || !n.is_multiple_of(QUERIES)
        || !(16..=MAX_DEPTH).contains(&d)
        || !d.is_multiple_of(COLS)
    {
        return Ok(None);
    }
    // BHND can be processed as B × H independent single-head sequences.
    // BNHD instead interleaves all the heads after each query position.
    let (heads, shape) = if p.out_bnhd { (h, [b, n, h, d]) } else { (1, [b, h, n, d]) };
    let [q, k, v] = snapshots_f32([q, k, v], "flash_attn")?;
    let mut y = alloc_uninit(q.len());
    let stride = heads * d;
    let block = QUERIES * stride;
    let rows = |c: usize, chunk: &mut [f32], scores: &mut [Row]| {
        let start = c * QUERIES;
        let group = start / n * heads;
        for head in 0..heads {
            let offset = (group + head) * n * d;
            let i = offset + start % n * d;
            let tile = Tile {
                q: &q[i..i + QUERIES * d],
                k: &k[offset..offset + n * d],
                v: &v[offset..offset + n * d],
                out: &mut chunk[head * d..],
                stride,
                d,
                scale: p.scale,
            };
            #[cfg(target_arch = "x86_64")]
            if super::has_avx2() {
                // SAFETY: this worker supports AVX2. All addresses use checked slices.
                unsafe {
                    tile.avx2(scores);
                }
                continue;
            }
            tile.run(scores);
        }
    };
    // A worker reuses N × 8 scores across heads and query blocks.
    // Cap scratch at 128 KiB per active task. Never form the N × N matrix.
    let workers = rayon::current_num_threads();
    let min = (y.len() / block / (4 * workers)).max(1);
    y.par_chunks_mut(block)
        .with_min_len(min)
        .enumerate()
        .for_each_init(|| vec![[0.; QUERIES]; n], |scores, (i, chunk)| rows(i, chunk, scores));
    Tensor::from_vec(y, shape).map(Some)
}

struct Tile<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    out: &'a mut [f32],
    stride: usize,
    d: usize,
    scale: f32,
}

impl Tile<'_> {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(self, scores: &mut [Row]) {
        self.run(scores)
    }

    #[inline(always)]
    fn run(self, scores: &mut [Row]) {
        let Self { q, k, v, out, stride, d, scale } = self;
        // Transpose just eight queries. Keys and values stay row-major,
        // so the rest of the head requires no packing or copy.
        let mut transposed = [[0f32; QUERIES]; MAX_DEPTH];
        let packed = &mut transposed[..d];
        for (r, row) in q.chunks_exact(d).enumerate() {
            for (p, &z) in packed.iter_mut().zip(row) {
                p[r] = z;
            }
        }

        let mut peak = [f32::NEG_INFINITY; QUERIES];
        for (panel, keys) in scores.as_chunks_mut::<KEYS>().0.iter_mut().zip(k.chunks_exact(KEYS * d)) {
            // f32::sum starts at -0. Keep multiplication and addition separate.
            let mut acc = [[-0f32; QUERIES]; KEYS];
            for (i, col) in packed.iter().enumerate() {
                for (r, row) in acc.iter_mut().enumerate() {
                    let x = keys[r * d + i];
                    for (dst, &q) in row.iter_mut().zip(col) {
                        *dst += q * x;
                    }
                }
            }
            for (dst, row) in panel.iter_mut().zip(acc) {
                for j in 0..QUERIES {
                    let z = row[j] * scale;
                    dst[j] = z;
                    if z > peak[j] || z.is_nan() {
                        peak[j] = z;
                    }
                }
            }
        }

        // Each lane sees the original increasing key order. Retain the
        // scalar exp and reciprocal used by the reference implementation.
        let mut sum = [0f32; QUERIES];
        for s in scores.iter_mut() {
            for j in 0..QUERIES {
                s[j] = (s[j] - peak[j]).exp();
                sum[j] += s[j];
            }
        }
        let inv = sum.map(|a| if a == 0. { 0. } else { 1. / a });
        for s in scores.iter_mut() {
            for (x, b) in s.iter_mut().zip(inv) {
                *x *= b;
            }
        }

        // An 8 × 8 outer product per key. Now lanes are value channels.
        for x in (0..d).step_by(COLS) {
            let mut y = [[0f32; COLS]; QUERIES];
            for (s, values) in scores.iter().zip(v.chunks_exact(d)) {
                let cols = &values[x..x + COLS];
                for (row, &w) in y.iter_mut().zip(s) {
                    for (dst, &z) in row.iter_mut().zip(cols) {
                        *dst += w * z;
                    }
                }
            }
            for (r, row) in y.iter().enumerate() {
                let offset = r * stride + x;
                out[offset..offset + COLS].copy_from_slice(row);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{no_grad, rng::Rng};

    fn params(out_bnhd: bool) -> FlashAttnParams {
        FlashAttnParams { scale: -0.135, out_bnhd, save_lse: false, causal: false, past_len: 0 }
    }

    fn same(a: &Tensor, b: &Tensor) -> Result<()> {
        assert_eq!(a.dims(), b.dims());
        for (i, (x, y)) in a.to_vec::<f32>()?.into_iter().zip(b.to_vec::<f32>()?).enumerate() {
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()), "at {i}: {x:?} vs {y:?}");
        }
        Ok(())
    }

    #[test]
    fn snapshots_release_shared_storage_and_keep_the_pre_update_values() -> Result<()> {
        let x = Tensor::arange(0., 24., 1.)?.reshape([3, 8])?;
        let a = x.narrow(1, 2, 4)?.transpose(0, 1)?;
        let b = x.narrow(0, 1, 1)?.broadcast_to([3, 8])?;
        let [flat, transposed, repeated] = snapshots_f32([&x, &a, &b], "attention")?;
        let _ng = no_grad();
        x.mul_scalar_assign(-1.)?;
        assert_eq!(flat[23], 23.);
        assert_eq!(&transposed[..], &[2., 10., 18., 3., 11., 19., 4., 12., 20., 5., 13., 21.]);
        assert!(repeated.chunks(8).all(|row| row == &flat[8..16]));
        Ok(())
    }

    #[test]
    fn interleaved_heads_match_scalar_on_shared_strided_storage() -> Result<()> {
        let mut rng = Rng::seed(2316);
        let t = Tensor::randn([2, 72, 3, 3 * 24], 0., 1.2, &mut rng).transpose(1, 2)?;
        let [q, k, v] = [0, 1, 2].map(|i| t.narrow(3, i * 24, 24).unwrap());
        let inputs = [&q, &k, &v];
        assert!(forward(inputs, params(true))?.is_none());
        for layout in [false, true] {
            let p = params(layout);
            let call = || Tensor::flash_attn_with(&q, &k, &v, p.scale, false, 0, layout);
            let reference = call()?;
            for workers in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                pool.install(|| -> Result<()> {
                    let _guard = no_grad();
                    same(&reference, &forward(inputs, p)?.unwrap())?;
                    same(&reference, &call()?)
                })?;
            }
        }
        Ok(())
    }

    #[test]
    fn fused_qkv_and_scalar_reference_agree_at_supported_depths() -> Result<()> {
        let mut rng = Rng::seed(7989);
        for d in [16, 48, 64, 128] {
            let qkv = Tensor::randn([2, 72, 3 * 2 * d + 3], 0., 0.8, &mut rng).narrow(2, 3, 3 * 2 * d)?;
            let [a, b] = [0, 1].map(|_| Tensor::randn([d], 1., 0.15, &mut rng));
            let [th, tw] = [9, 8].map(|dim| Tensor::randn([dim, d / 4], 0., 0.5, &mut rng));
            let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
            let rope = Some((&ch, &sh, &cw, &sw, 9, 8));
            let call = || {
                qkv.fused_qkv_flash_attn(2, true, Some(&a), Some(&b), 1e-6, 1e-6, rope, 0.125, false, true)
            };
            let reference = call()?;
            let _guard = no_grad();
            same(&reference, &call()?)?;
        }
        Ok(())
    }

    #[test]
    fn promoted_half_inputs_match_a_single_rounded_scalar_result() -> Result<()> {
        use crate::DType::{F16, F32};
        let mut rng = Rng::seed(57120);
        let [q, k, v] =
            [0, 1, 2].map(|_| Tensor::randn([1, 2, 64, 24], 0., 1., &mut rng).to_dtype(F16).unwrap());
        let [q32, k32, v32] = [&q, &k, &v].map(|x| x.to_dtype(F32).unwrap());
        let p = params(true);
        let reference = Tensor::flash_attn_with(&q32, &k32, &v32, p.scale, false, 0, true)?;
        let _guard = no_grad();
        let got = Tensor::flash_attn_with(&q, &k, &v, p.scale, false, 0, true)?;
        assert_eq!(got.dtype(), F16);
        same(&reference.to_dtype(F16)?.to_dtype(F32)?, &got.to_dtype(F32)?)
    }

    #[test]
    fn extreme_logits_and_nan_queries_do_not_leak_to_other_lanes() -> Result<()> {
        let mut rng = Rng::seed(75134);
        let mut q = vec![0f32; 64 * 16];
        q[16] = f32::NAN;
        q[2 * 16] = 1e20;
        q[3 * 16] = -1e20;
        let q = Tensor::from_vec(q, [1, 1, 64, 16])?;
        let [k, v] = [0, 1].map(|_| Tensor::randn([1, 1, 64, 16], 0., 0.5, &mut rng));
        let reference = Tensor::flash_attn(&q, &k, &v, 1., false)?;
        let _guard = no_grad();
        let got = Tensor::flash_attn(&q, &k, &v, 1., false)?;
        same(&reference, &got)?;
        for (i, row) in got.to_vec::<f32>()?.as_chunks::<16>().0.iter().enumerate() {
            assert!(row.iter().all(|x| if i == 1 { x.is_nan() } else { x.is_finite() }));
        }
        Ok(())
    }

    #[test]
    fn masks_saved_statistics_and_partial_tiles_use_reference() -> Result<()> {
        let _guard = no_grad();
        let p = params(false);
        let q = Tensor::zeros([1, 1, 64, 48]);
        for flags in [FlashAttnParams { causal: true, ..p }, FlashAttnParams { save_lse: true, ..p }] {
            assert!(forward([&q; 3], flags)?.is_none());
        }
        let keys = Tensor::zeros([1, 1, 72, 48]);
        assert!(forward([&q, &keys, &keys], p)?.is_none());
        for (n, d) in [(56, 16), (65, 32), (4104, 16), (64, 20), (64, 136)] {
            let x = Tensor::zeros([1, 1, n, d]);
            assert!(forward([&x; 3], p)?.is_none());
        }
        Ok(())
    }
}
