//! Dense pointwise inference over full panels. Reuse the cached weights and schedule
//! smaller tasks than general GEMM, especially on the 20×20 and 40×40 maps. AVX-512 takes
//! two panels at a time through [`pair::run`], and AVX2 one.

use std::arch::x86_64::*;

use super::blocked::{tile_geometry, with_aligned_scratch};
use super::{BiasAct, KC, MIN_SPLIT_K, MR, NR, PAR_FLOPS, b_panel_stride, gemm_flops, pair};
use crate::UnaryOp;
use crate::cpu::elementwise::{SendPtr, silu8_x2};
use crate::cpu::{has_avx2_fma, run_par};

/// Keep short or partial panels and split-K products on the general path.
pub(crate) fn eligible(m: usize, n: usize, k: usize) -> bool {
    m >= 32
        && n >= 256
        && n.is_multiple_of(NR)
        && (32..MIN_SPLIT_K).contains(&k)
        && k.is_multiple_of(4)
        && has_avx2_fma()
}

/// Pack up to four adjacent panels together, then reuse each across the tile's output channels.
/// One block occupies at most 64 KiB plus alignment padding, regardless of image size.
const PANELS: usize = 4;

/// Small cached projections can amortize scheduling at a quarter of the usual GEMM task size.
const TASK_FLOPS: usize = 1 << 18;

/// Try an overwriting 1×1 projection with bias and optional SiLU. Input planes may belong
/// to distinct tensors, including channel slices with gaps between successive images.
pub(crate) fn try_run(
    m: usize,
    n: usize,
    a: &[f32],
    planes: &[&[f32]],
    c: &mut [f32],
    threads: usize,
    epi: Option<BiasAct<'_>>,
) -> bool {
    let k = planes.len();
    let Some(BiasAct { bias: Some(bias), act }) = epi else { return false };
    if !matches!(act, None | Some(UnaryOp::Silu)) || !eligible(m, n, k) {
        return false;
    }
    assert_eq!(m.checked_mul(n), Some(c.len()));
    assert_eq!(m.div_ceil(MR).checked_mul(MR * k), Some(a.len()));
    assert!(bias.len() >= m && planes.iter().all(|p| p.len() >= n));

    // Give work stealing more opportunities to balance fast and slow cores.
    let flops = gemm_flops(m, n, k);
    let parallel = threads > 1 && flops >= PAR_FLOPS;
    let tasks = if parallel { threads.saturating_mul(12).min(flops / TASK_FLOPS) } else { 1 };
    // Even tiles leave at most the last panel of the image without a partner.
    let paired = pair::available();
    let step = if paired { 2 * NR } else { NR };
    let g = tile_geometry(m, n, tasks, step);
    let (tm, tn) = g.tiles();
    assert!((tm == 1 || g.mc.is_multiple_of(MR)) && g.nc.is_multiple_of(step));
    let ptr = SendPtr(c.as_mut_ptr());
    let stride = b_panel_stride(k.min(KC));
    run_par(tm * tn, parallel, |t| {
        let i = t / tn * g.mc;
        let j = t % tn * g.nc;
        let bias = &bias[i..m.min(i + g.mc)];
        let count = (n - j).min(g.nc) / NR;
        with_aligned_scratch(count.min(PANELS) * stride, |pb| {
            for (block, inputs) in planes.chunks(KC).enumerate() {
                let kb = block * KC;
                let weights = &a[i * k + kb * MR..];
                for q in (0..count).step_by(PANELS) {
                    let width = PANELS.min(count - q);
                    let col = j + q * NR;
                    let last = kb + inputs.len() == k;
                    let pairs = if paired { width / 2 } else { 0 };
                    // SAFETY: AVX2 and FMA checked above, and AVX-512F if `paired`. The task
                    // owns disjoint rows i..i+bias.len() and columns j..j+count*NR, all within
                    // c. The cached panels include padded rows, and every input plane has at
                    // least n floats. Only blocks after the first read c, which is then initialized.
                    unsafe {
                        pack(inputs, col, width, stride, pb);
                        for s in (0..2 * pairs).step_by(2) {
                            let strip = |r: usize, _| {
                                let first = weights.as_ptr().add(r * k);
                                std::array::from_fn(|lane| first.add(lane))
                            };
                            let (x, y) = (pb[s * stride..].as_ptr(), pb[(s + 1) * stride..].as_ptr());
                            let b = |p| (x.add(p * NR), y.add(p * NR));
                            let dst = ptr.ptr().add(i * n + col + s * NR);
                            let epi = last.then_some(BiasAct { bias: Some(bias), act });
                            pair::run::<MR, false>(
                                inputs.len(),
                                strip,
                                0..bias.len(),
                                b,
                                dst,
                                n,
                                kb != 0,
                                epi,
                            );
                        }
                        for s in 2 * pairs..width {
                            let b = &pb[s * stride..][..inputs.len() * NR];
                            let dst = ptr.ptr().add(i * n + col + s * NR);
                            if act.is_some() {
                                panel::<true>(weights, k, b, dst, n, bias, kb != 0, last);
                            } else {
                                panel::<false>(weights, k, b, dst, n, bias, kb != 0, last);
                            }
                        }
                    }
                }
            }
        });
    });
    true
}

/// Gather full panels from the input planes. All loads may be unaligned.
///
/// # Safety
/// AVX2 is available. Each plane covers j..j+count*NR. The destination holds count
/// panels at the given stride, each with planes.len() rows of NR elements.
#[target_feature(enable = "avx2")]
unsafe fn pack(planes: &[&[f32]], j: usize, count: usize, stride: usize, b: &mut [f32]) {
    for (p, plane) in planes.iter().enumerate() {
        for q in 0..count {
            // SAFETY: p and q are in range for the input plane and packed panel above.
            unsafe {
                let src = plane.as_ptr().add(j + q * NR);
                let dst = b.as_mut_ptr().add(q * stride + p * NR);
                std::ptr::copy_nonoverlapping(src, dst, NR);
            }
        }
    }
}

/// Reuse one packed input panel across all MR-row strips without the general kernel's
/// per-strip call, partial-column stores or per-row activation dispatch.
///
/// # Safety
/// Requires AVX2 + FMA. A contains ceil(bias.len()/MR) weight strips at stride k*MR, each
/// with b.len()/NR rows of MR elements. The caller owns bias.len() rows of NR floats at c
/// with row stride n, initialized if add is true. The block depth is a multiple of four.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn panel<const SILU: bool>(
    a: &[f32],
    k: usize,
    b: &[f32],
    c: *mut f32,
    n: usize,
    bias: &[f32],
    add: bool,
    last: bool,
) {
    const { assert!(NR == 16 && KC.is_multiple_of(4)) };
    let kc = b.len() / NR;
    debug_assert!(kc.is_multiple_of(4) && b.len() == kc * NR);
    for i in (0..bias.len()).step_by(MR) {
        let mut sums = [[_mm256_setzero_ps(); 2]; MR];
        let mut p = 0;
        // SAFETY: a and b hold the full padded strips described above. The last
        // four-step group ends at kc, even in a final short KC block.
        unsafe {
            let ap = a.as_ptr().add(i * k);
            while p < kc {
                for u in 0..4 {
                    let l = p + u;
                    let bp = b.as_ptr().add(l * NR);
                    let x = _mm256_loadu_ps(bp);
                    let y = _mm256_loadu_ps(bp.add(8));
                    for (r, row) in sums.iter_mut().enumerate() {
                        let w = _mm256_set1_ps(*ap.add(l * MR + r));
                        row[0] = _mm256_fmadd_ps(w, x, row[0]);
                        row[1] = _mm256_fmadd_ps(w, y, row[1]);
                    }
                }
                p += 4;
            }
        }
        for (r, (&[mut x, mut y], &v)) in sums.iter().zip(&bias[i..]).enumerate() {
            // SAFETY: zip limits stores to real rows. The first block initializes each
            // row. Later blocks add the separately rounded sum, exactly as in GEMM.
            unsafe {
                let dst = c.add((i + r) * n);
                if add {
                    x = _mm256_add_ps(_mm256_loadu_ps(dst), x);
                    y = _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), y);
                }
                if last {
                    // Match BiasAct::kernel_rows for a skipped zero bias and signed zero.
                    let bv = _mm256_set1_ps(if !SILU && v == 0.0 { -0.0 } else { v });
                    x = _mm256_add_ps(x, bv);
                    y = _mm256_add_ps(y, bv);
                    if SILU {
                        [x, y] = silu8_x2([x, y]);
                    }
                }
                _mm256_storeu_ps(dst, x);
                _mm256_storeu_ps(dst.add(8), y);
            }
        }
    }
}
