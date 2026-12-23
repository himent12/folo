//! Conv kernel unit tests: depthwise, GEMM, and Winograd F(2x2)/F(4x4) against `f64` references,
//! fused epilogue bit parity, scratch-budget invariance, determinism, and SIMD parity.

use super::im2col::Im2Col;
use super::shifted::shifted_scratch;
use super::small_c::uses_small_c;
use super::*;
use crate::backend::UnaryOp;

type Case = (usize, usize, [usize; 2], usize, [usize; 2], Conv2dParams);
type Bound = fn(&[f32], &[f32], &ConvGeom, &[(f64, f64)]) -> (Vec<f64>, f64);
type SimdPairFn = fn(ConvInput<'_>, &[f32], &ConvGeom, Option<ChannelEpilogue<'_>>, &mut [f32], &mut [f32]);

const EPS: f64 = 1.0 / (1u64 << 23) as f64;

pub(super) fn data(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0)
        .collect()
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
pub(super) fn geom(n: usize, c: usize, hw: [usize; 2], o: usize, k: [usize; 2], p: Conv2dParams) -> ConvGeom {
    let out = |i: usize, k: usize| (hw[i] + 2 * p.padding[i] - p.dilation[i] * (k - 1) - 1) / p.stride[i] + 1;
    ConvGeom { n, c, h: hw[0], w: hw[1], o, kh: k[0], kw: k[1], oh: out(0, k[0]), ow: out(1, k[1]), p }
}
fn params(stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], groups: usize) -> Conv2dParams {
    Conv2dParams { stride, padding, dilation, groups }
}
fn iso(s: usize, pad: usize, d: usize, g: usize) -> Conv2dParams {
    params([s; 2], [pad; 2], [d; 2], g)
}
fn epi<'a>(bias: Option<&'a [f32]>, act: Option<UnaryOp>) -> Option<BiasAct<'a>> {
    Some(BiasAct { bias, act })
}
fn case_data(i: usize, g: &ConvGeom) -> (Vec<f32>, Vec<f32>) {
    (data(g.n * g.c * g.h * g.w, 7 + i as u32), data(g.o * g.kdim(), 300 + i as u32))
}
fn direct_bound(_: &[f32], _: &[f32], g: &ConvGeom, want: &[(f64, f64)]) -> (Vec<f64>, f64) {
    let k = g.kdim() as f64 * EPS;
    (want.iter().map(|&(_, a)| k * a).collect(), k)
}

/// Walk every valid `(yi, xi, wi)` tap for `g` (shared by forward and backward `f64` references).
fn visit_taps(g: &ConvGeom, mut f: impl FnMut(usize, usize, usize)) {
    let (cg, og) = (g.cg(), g.og());
    for img in 0..g.n {
        for oc in 0..g.o {
            let grp = oc / og;
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let yi = ((img * g.o + oc) * g.oh + oy) * g.ow + ox;
                    for ci in 0..cg {
                        let ic = grp * cg + ci;
                        for ky in 0..g.kh {
                            let iy = (oy * g.p.stride[0] + ky * g.p.dilation[0]) as isize
                                - g.p.padding[0] as isize;
                            if !(0..g.h as isize).contains(&iy) {
                                continue;
                            }
                            for kx in 0..g.kw {
                                let ix = (ox * g.p.stride[1] + kx * g.p.dilation[1]) as isize
                                    - g.p.padding[1] as isize;
                                if !(0..g.w as isize).contains(&ix) {
                                    continue;
                                }
                                f(
                                    yi,
                                    ((img * g.c + ic) * g.h + iy as usize) * g.w + ix as usize,
                                    ((oc * cg + ci) * g.kh + ky) * g.kw + kx,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn reference(x: &[f32], wt: &[f32], g: &ConvGeom) -> Vec<(f64, f64)> {
    let mut out = vec![(0f64, 0f64); g.n * g.o * g.ohw()];
    visit_taps(g, |yi, xi, wi| {
        let p = x[xi] as f64 * wt[wi] as f64;
        out[yi].0 += p;
        out[yi].1 += p.abs();
    });
    out
}

fn check_with(
    cases: &[Case],
    inputs: impl Fn(usize, &ConvGeom) -> (Vec<f32>, Vec<f32>),
    bound: Bound,
    forward: impl Fn(&[f32], &[f32], &mut [f32], &ConvGeom, Option<ChannelEpilogue<'_>>),
    accumulate: bool,
) {
    let silu = |v: f64| v / (1.0 + (-v).exp());
    for (i, &(n, c, hw, o, k, prm)) in cases.iter().enumerate() {
        let g = geom(n, c, hw, o, k, prm);
        let (x, wt) = inputs(i, &g);
        let want = reference(&x, &wt, &g);
        let (allow, bias_factor) = bound(&x, &wt, &g, &want);
        let bias: Vec<f32> = (0..o).map(|c| c as f32 * 0.25 - 1.0).collect();
        let ohw = g.ohw();
        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)] {
            for with_bias in [false, true] {
                let ep = (with_bias || act.is_some())
                    .then_some(BiasAct { bias: with_bias.then_some(&bias[..]), act });
                let mut got = vec![f32::NAN; n * o * ohw];
                forward(&x, &wt, &mut got, &g, ep);
                for (q, ((&y, &(s, _)), &al)) in got.iter().zip(&want).zip(&allow).enumerate() {
                    let b = if with_bias { bias[(q / ohw) % o] as f64 } else { 0.0 };
                    let t = s + b;
                    let (w, slope) = match act {
                        None => (t, 1.0),
                        Some(UnaryOp::Silu) => (silu(t), 1.1),
                        _ => (t.max(0.0), 1.0),
                    };
                    let tol = slope * (al + bias_factor * b.abs())
                        + if act.is_some() { 5e-7 * w.abs() + 1e-7 } else { 0.0 };
                    assert!((y as f64 - w).abs() <= tol, "case {i} ({g:?}) at {q}: {y} vs {w} (tol {tol})");
                }
            }
        }
        if accumulate {
            let prior = data(n * o * ohw, 900 + i as u32);
            let mut got = prior.clone();
            conv2d_forward(&x, &wt, &mut got, &g, true, None);
            for (q, ((&y, &(s, a)), &p0)) in got.iter().zip(&want).zip(&prior).enumerate() {
                let tol = (g.kdim() as f64 + 1.0) * 1.2e-7 * (a + (p0 as f64).abs()) + 1e-7;
                assert!((y as f64 - (s + p0 as f64)).abs() <= tol, "case {i} acc at {q}");
            }
        }
    }
}

fn gemm_cases() -> [Case; 12] {
    [
        (1, 20, [7, 9], 13, [1, 1], iso(1, 0, 1, 1)),
        (2, 300, [5, 7], 7, [1, 1], iso(1, 0, 1, 1)),
        (2, 8, [11, 13], 10, [3, 3], iso(1, 1, 1, 1)),
        (1, 40, [6, 7], 8, [3, 3], iso(1, 1, 1, 1)),
        (1, 8, [9, 9], 6, [3, 3], iso(1, 1, 1, 2)),
        (1, 6, [13, 15], 9, [3, 3], iso(2, 1, 1, 1)),
        (1, 5, [12, 9], 7, [3, 3], iso(2, 0, 1, 1)),
        (1, 6, [10, 11], 5, [5, 5], iso(2, 2, 1, 1)),
        (1, 5, [15, 14], 4, [3, 3], iso(2, 2, 2, 1)),
        (1, 5, [16, 17], 6, [3, 3], iso(3, 1, 1, 1)),
        (1, 6, [12, 13], 5, [3, 3], params([2, 1], [1, 1], [1, 1], 1)),
        (1, 6, [9, 14], 5, [3, 3], params([1, 2], [1, 1], [1, 1], 1)),
    ]
}

fn winograd_cases() -> Vec<Case> {
    let p = |pad: usize| iso(1, pad, 1, 1);
    vec![
        (1, 1, [1, 1], 1, [3, 3], p(1)),
        (1, 2, [1, 2], 3, [3, 3], p(1)),
        (1, 3, [2, 2], 1, [3, 3], p(1)),
        (2, 5, [7, 9], 7, [3, 3], p(1)),
        (1, 4, [3, 3], 5, [3, 3], p(0)),
        (1, 4, [6, 5], 3, [3, 3], p(0)),
        (1, 3, [4, 7], 2, [3, 3], p(3)),
        (1, 7, [33, 35], 9, [3, 3], p(1)),
        (1, 2, [5, 300], 3, [3, 3], p(1)),
        (1, 300, [6, 7], 13, [3, 3], p(1)),
        (3, 32, [20, 20], 64, [3, 3], p(1)),
        (1, 192, [20, 20], 192, [3, 3], p(1)),
        (1, 256, [20, 20], 64, [3, 3], p(1)),
        (1, 192, [20, 20], 32, [3, 3], p(1)),
        (1, 64, [40, 40], 64, [3, 3], p(1)),
        (1, 16, [80, 80], 32, [3, 3], p(1)),
    ]
}

fn winograd(x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, ep: Option<ChannelEpilogue<'_>>) {
    assert!(super::winograd::winograd_shape(g));
    winograd_forward(
        ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] },
        &transform_weights(wt, g.o, g.c),
        out,
        g,
        ep,
    );
}
fn winograd4(x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, ep: Option<ChannelEpilogue<'_>>) {
    assert!(super::winograd::winograd_shape(g));
    winograd4_forward(
        ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] },
        wt,
        &transform_weights4(wt, g.o, g.c),
        out,
        g,
        ep,
    );
}

fn winograd_bound_for(
    tile: usize,
    c_add: f64,
    scale: f64,
    x: &[f32],
    wt: &[f32],
    g: &ConvGeom,
) -> (Vec<f64>, f64) {
    let (c, (th, tw), patch, [ph, pw]) =
        (g.c, (g.oh.div_ceil(tile), g.ow.div_ceil(tile)), tile + 2, g.p.padding.map(|p| p as isize));
    let gsum: Vec<f64> = wt.chunks(9).map(|k| k.iter().map(|v| v.abs() as f64).sum()).collect();
    let mut out = Vec::with_capacity(g.n * g.o * g.ohw());
    for img in 0..g.n {
        let mut dsum = vec![0f64; c * th * tw];
        for (q, d) in dsum.iter_mut().enumerate() {
            let (ci, ty, tx) = (q / (th * tw), q / tw % th, q % tw);
            for r in 0..patch {
                for s in 0..patch {
                    let (iy, ix) = ((tile * ty + r) as isize - ph, (tile * tx + s) as isize - pw);
                    if (0..g.h as isize).contains(&iy) && (0..g.w as isize).contains(&ix) {
                        *d += x[((img * c + ci) * g.h + iy as usize) * g.w + ix as usize].abs() as f64;
                    }
                }
            }
        }
        for oc in 0..g.o {
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let t = oy / tile * tw + ox / tile;
                    let s: f64 = (0..c).map(|ci| dsum[ci * th * tw + t] * gsum[oc * c + ci]).sum();
                    out.push((c as f64 + c_add) * EPS * scale * s);
                }
            }
        }
    }
    (out, EPS)
}

#[test]
fn depthwise_and_gemm_paths_match_reference() {
    let mut cases = vec![
        (1, 64, [80, 80], 64, [3, 3], iso(1, 1, 1, 64)),
        (1, 256, [20, 20], 256, [3, 3], iso(1, 1, 1, 256)),
        (2, 3, [1, 1], 3, [3, 3], iso(1, 1, 1, 3)),
        (1, 2, [5, 7], 2, [3, 3], iso(1, 1, 1, 2)),
        (1, 3, [9, 37], 3, [3, 3], iso(1, 1, 1, 3)),
        (1, 2, [6, 41], 2, [5, 5], iso(1, 2, 1, 2)),
        (1, 2, [4, 3], 2, [5, 7], params([1, 1], [3, 4], [1, 1], 2)),
        (1, 3, [11, 19], 3, [3, 3], iso(1, 2, 2, 3)),
        (2, 2, [8, 9], 4, [3, 3], iso(1, 1, 1, 2)),
        (1, 4, [7, 13], 4, [1, 5], params([1, 1], [0, 2], [1, 1], 4)),
        (1, 3, [10, 10], 3, [3, 3], iso(1, 0, 1, 3)),
        (1, 3, [12, 17], 3, [3, 3], iso(2, 1, 1, 3)),
        (1, 2, [9, 8], 4, [3, 3], params([2, 1], [1, 1], [1, 1], 2)),
        (1, 2, [3, 0], 2, [1, 1], params([1, 1], [0, 1], [1, 1], 2)),
        (2, 2, [3, 0], 4, [3, 3], params([1, 1], [1, 2], [1, 1], 2)),
        (1, 3, [17, 19], 11, [3, 3], iso(2, 1, 1, 1)),
    ];
    cases.extend(gemm_cases());
    check_with(
        &cases,
        case_data,
        direct_bound,
        |x, wt, out, g, ep| conv2d_forward(x, wt, out, g, false, ep),
        true,
    );
}

#[test]
fn fused_conv_is_bitwise_im2col_gemm_plus_row_epilogue() {
    for (i, &(n, c, hw, o, k, prm)) in gemm_cases().iter().enumerate() {
        let g = geom(n, c, hw, o, k, prm);
        assert!(!g.is_depthwise() && !uses_small_c(&g));
        let (x, wt) = (data(n * c * hw[0] * hw[1], 40 + i as u32), data(o * g.kdim(), 500 + i as u32));
        let bias: Vec<f32> = (0..o).map(|c| if c % 3 == 0 { 0.0 } else { c as f32 * 0.3 - 1.0 }).collect();
        let (cg, og, kdim, ohw, hwi) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)] {
            for with_bias in [false, true] {
                let ep = BiasAct { bias: with_bias.then_some(&bias[..]), act };
                let (mut got, mut want) = (vec![f32::NAN; n * o * ohw], vec![f32::NAN; n * o * ohw]);
                conv2d_forward(&x, &wt, &mut got, &g, false, Some(ep));
                let input = ConvInput { parts: &[ConvPart::contiguous(&x, c, hwi)] };
                for (img, out_img) in want.chunks_mut(o * ohw).enumerate() {
                    let planes = input.planes(img, hwi);
                    for grp in 0..g.p.groups {
                        let cblk = &mut out_img[grp * og * ohw..(grp + 1) * og * ohw];
                        gemm_ex(
                            og,
                            ohw,
                            kdim,
                            &Strided::lhs(&wt, grp * og * kdim, kdim, 1),
                            &Im2Col { planes: &planes[grp * cg..(grp + 1) * cg], g },
                            cblk,
                            ohw,
                            false,
                            1,
                            None,
                        );
                        for r in 0..og {
                            ep.rows_from(grp * og).apply(r, &mut cblk[r * ohw..(r + 1) * ohw]);
                        }
                    }
                }
                assert_eq!(bits(&got), bits(&want), "case {i} act {act:?} bias {with_bias}");
            }
        }
    }
}

#[test]
fn stride_two_panels_match_shifted_rows_across_workers() {
    // With 13 output rows, padded widths 15 and 16 end in a partial and a full NR panel.
    // Both cases have a partial MR tile, multiple KC blocks and dropped columns.
    for (c, w) in [(33, 27), (64, 30)] {
        let g = geom(1, c, [25, w], 65, [3, 3], iso(2, 1, 1, 1));
        let (x, wt) = case_data(3, &g);
        let bias = data(g.o, 4);
        let run = || {
            let mut out = vec![f32::NAN; g.o * g.ohw()];
            conv2d_forward(&x, &wt, &mut out, &g, false, epi(Some(&bias), Some(UnaryOp::Silu)));
            assert!(out.iter().all(|v| v.is_finite()));
            bits(&out)
        };
        let reference = crate::with_grad(|| {
            assert!(!g.pack_shifted_panels());
            run()
        });
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let got = pool.install(|| {
                let _guard = crate::no_grad();
                #[cfg(target_arch = "x86_64")]
                assert_eq!(g.pack_shifted_panels(), crate::cpu::has_avx2_fma());
                run()
            });
            assert_eq!(got, reference, "width={w} threads={threads}");
        }
    }
}

#[test]
fn image_scratch_budget_does_not_change_results() {
    let conv_bits = |g: &ConvGeom| {
        let (x, wt, gy) =
            (data(g.n * g.c * g.h * g.w, 1), data(g.o * g.kdim(), 2), data(g.n * g.o * g.ohw(), 3));
        let (mut gw, mut y, mut gx) = (vec![0f32; wt.len()], vec![0f32; gy.len()], vec![0f32; x.len()]);
        conv2d_backward_weight(&x, &gy, &mut gw, g);
        conv2d_forward(&x, &wt, &mut y, g, false, None);
        conv2d_backward_input(&gy, &wt, &mut gx, g);
        [bits(&gw), bits(&y), bits(&gx)]
    };
    let with_budget = |floats: usize, g: &ConvGeom| {
        set_image_scratch_budget(floats);
        let r = conv_bits(g);
        set_image_scratch_budget(IMAGE_SCRATCH_BUDGET);
        r
    };
    for (i, (n, c, hw, o, k, p)) in [
        (5, 16, [21, 19], 24, [3, 3], iso(1, 1, 1, 1)),
        (5, 16, [21, 19], 24, [3, 3], iso(2, 1, 1, 1)),
        (4, 12, [17, 15], 8, [5, 5], iso(1, 4, 2, 2)),
        (3, 64, [9, 11], 24, [1, 1], iso(1, 0, 1, 1)),
        (6, 8, [30, 26], 16, [3, 3], iso(3, 2, 1, 1)),
        (64, 32, [40, 40], 32, [3, 3], iso(1, 1, 1, 1)),
        (64, 64, [20, 20], 64, [3, 3], iso(1, 1, 1, 1)),
    ]
    .into_iter()
    .enumerate()
    {
        let g = geom(n, c, hw, o, k, p);
        let (all, one) = (with_budget(usize::MAX, &g), shifted_scratch(&g).max(g.kdim() * g.ohw()).max(1));
        for budget in [IMAGE_SCRATCH_BUDGET, 1, 3 * one] {
            assert_eq!(with_budget(budget, &g), all, "case {i}, budget {budget}");
        }
    }
}

#[test]
fn winograd_f2_and_f4_reference_determinism_and_simd_parity() {
    use UnaryOp::*;
    let ones = |_: usize, g: &ConvGeom| (vec![1.0; g.n * g.c * g.h * g.w], vec![0.1; g.o * g.kdim()]);
    let b2: Bound = |x, wt, g, _| winograd_bound_for(2, 8.0, 9.0, x, wt, g);
    let b4: Bound = |x, wt, g, _| winograd_bound_for(4, 16.0, 140.0, x, wt, g);
    let cases = winograd_cases();
    check_with(&cases, case_data, b2, winograd, false);
    check_with(&[(1, 512, [4, 4], 8, [3, 3], iso(1, 0, 1, 1))], ones, b2, winograd, false);
    check_with(&cases, case_data, b4, winograd4, false);
    check_with(&[(1, 512, [6, 6], 8, [3, 3], iso(1, 0, 1, 1))], ones, b4, winograd4, false);
    check_with(&[(1, 512, [20, 20], 16, [3, 3], iso(1, 1, 1, 1))], ones, b4, winograd4, false);

    type FwdFn = fn(&[f32], &[f32], &mut [f32], &ConvGeom, Option<ChannelEpilogue<'_>>);
    let check_det = |sx: u32, sw: u32, ths: &[usize], fwd: FwdFn| {
        for (i, &(n, c, hw, o, k, prm)) in cases.iter().enumerate() {
            let g = geom(n, c, hw, o, k, prm);
            let (x, wt) = (data(n * c * hw[0] * hw[1], sx + i as u32), data(o * g.kdim(), sw + i as u32));
            let bias: Vec<f32> = (0..o).map(|c| c as f32 * 0.1 - 0.5).collect();
            let ep = epi(Some(&bias), Some(Silu));
            let run = |threads: usize| {
                let mut y = vec![f32::NAN; n * o * g.ohw()];
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| fwd(&x, &wt, &mut y, &g, ep));
                bits(&y)
            };
            let one = run(1);
            for &th in ths {
                assert_eq!(run(th), one, "case {i} threads {th}");
            }
            let (per, g1) = (c * hw[0] * hw[1], ConvGeom { n: 1, ..g });
            for img in 0..n {
                let mut y = vec![f32::NAN; o * g.ohw()];
                fwd(&x[img * per..(img + 1) * per], &wt, &mut y, &g1, ep);
                assert_eq!(bits(&y)[..], one[img * o * g.ohw()..(img + 1) * o * g.ohw()]);
            }
        }
    };
    check_det(70, 700, &[3, 4, 8, 28], winograd);
    check_det(80, 800, &[3, 4, 8, 28], winograd4);

    let check_simd = |shapes: &[(usize, usize, [usize; 2], usize)],
                      sx: u32,
                      sw: u32,
                      acts: &[(Option<bool>, Option<UnaryOp>)],
                      run_pair: SimdPairFn| {
        for (idx, &(n, c, hw, o)) in shapes.iter().enumerate() {
            let g = geom(n, c, hw, o, [3, 3], iso(1, 1, 1, 1));
            let (x, wt) = (data(n * c * hw[0] * hw[1], sx + idx as u32), data(o * g.kdim(), sw + idx as u32));
            let input = ConvInput { parts: &[ConvPart::contiguous(&x, c, hw[0] * hw[1])] };
            let (zeros, mut bias) =
                (vec![0.0f32; o], (0..o).map(|k| k as f32 * 0.17 - 0.5).collect::<Vec<_>>());
            if o > 1 {
                bias[1] = 0.0;
            }
            for &(b_mode, act) in acts {
                let ep = match (b_mode, act) {
                    (None, None) => None,
                    (bm, a) => epi(bm.map(|z| if z { &zeros[..] } else { &bias[..] }), a),
                };
                let (mut got, mut want) = (vec![f32::NAN; n * o * g.ohw()], vec![f32::NAN; n * o * g.ohw()]);
                run_pair(input, &wt, &g, ep, &mut got, &mut want);
                assert_eq!(
                    got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "shape {idx} {b_mode:?}/{act:?}"
                );
            }
        }
    };
    check_simd(
        &[
            (1, 4, [5, 5], 4),
            (1, 4, [7, 11], 6),
            (1, 8, [9, 15], 8),
            (1, 8, [13, 21], 8),
            (1, 8, [17, 27], 12),
            (1, 8, [19, 31], 8),
            (1, 8, [21, 35], 12),
            (1, 8, [25, 46], 8),
            (1, 8, [25, 50], 8),
            (1, 8, [11, 67], 8),
            (2, 16, [24, 80], 16),
        ],
        91,
        910,
        &[
            (None, None),
            (Some(true), None),
            (Some(false), None),
            (None, Some(Silu)),
            (Some(true), Some(Silu)),
            (Some(false), Some(Silu)),
            (None, Some(Relu)),
            (Some(true), Some(Relu)),
            (Some(false), Some(Relu)),
            (Some(false), Some(Sigmoid)),
        ],
        |inp, wt, g, ep, got, want| {
            let u = transform_weights4(wt, g.o, g.c);
            winograd4_forward(inp, wt, &u, got, g, ep);
            super::winograd4::winograd4_forward_scalar(inp, wt, &u, want, g, ep);
        },
    );
    check_simd(
        &[
            (1, 16, [15, 15], 8),
            (1, 16, [16, 17], 12),
            (1, 16, [19, 31], 8),
            (1, 16, [20, 32], 12),
            (1, 16, [13, 35], 8),
            (2, 16, [25, 67], 16),
        ],
        101,
        1010,
        &[
            (None, None),
            (Some(true), None),
            (Some(false), None),
            (None, Some(Silu)),
            (Some(false), Some(Silu)),
            (Some(false), Some(Relu)),
            (Some(false), Some(LeakyRelu(0.1))),
            (Some(false), Some(Hardswish)),
            (Some(false), Some(Sigmoid)),
        ],
        |inp, wt, g, ep, got, want| {
            let u = transform_weights(wt, g.o, g.c);
            winograd_forward(inp, &u, got, g, ep);
            super::winograd::winograd_forward_scalar(inp, &u, want, g, ep);
        },
    );
}

#[test]
fn depthwise_backward_col2im_and_simd_parity() {
    for (ci, (n, c, hw, o, k, p)) in [
        (2, 8, [17, 37], 8, [3, 3], iso(1, 1, 1, 8)),
        (2, 6, [15, 29], 12, [3, 3], iso(1, 1, 1, 6)),
        (2, 8, [17, 35], 8, [3, 3], iso(2, 1, 1, 8)),
        (1, 4, [13, 25], 4, [3, 3], iso(1, 2, 2, 4)),
        (2, 8, [17, 35], 12, [3, 3], iso(2, 1, 1, 1)),
        (1, 6, [11, 29], 8, [3, 3], iso(1, 3, 1, 1)),
    ]
    .into_iter()
    .enumerate()
    {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt, gy) = (
            data(n * c * hw[0] * hw[1], 201 + ci as u32),
            data(o * g.kdim(), 2010 + ci as u32),
            data(n * o * g.ohw(), 3010 + ci as u32),
        );
        let (mut gx, mut gw, mut ref_gx, mut ref_gw) =
            (vec![0f32; x.len()], vec![0f32; wt.len()], vec![0f64; x.len()], vec![0f64; wt.len()]);
        conv2d_backward_input(&gy, &wt, &mut gx, &g);
        conv2d_backward_weight(&x, &gy, &mut gw, &g);
        visit_taps(&g, |yi, xi, wi| {
            let gv = gy[yi] as f64;
            ref_gx[xi] += gv * wt[wi] as f64;
            ref_gw[wi] += gv * x[xi] as f64;
        });
        for (got_v, want_v) in [(&gx, &ref_gx), (&gw, &ref_gw)] {
            for (&got, &want) in got_v.iter().zip(want_v) {
                assert!((got as f64 - want).abs() <= 1e-4 * (1.0 + want.abs()), "case {ci}: {got} vs {want}");
            }
        }
    }

    let assert_dw_bits =
        |x: &[f32], wt: &[f32], g: &ConvGeom, init: f32, acc: bool, ep: Option<ChannelEpilogue<'_>>| {
            let input = ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] };
            let (mut got, mut want) = (vec![init; g.n * g.o * g.ohw()], vec![init; g.n * g.o * g.ohw()]);
            depthwise_forward(input, wt, &mut got, g, acc, ep);
            super::depthwise::depthwise_forward_scalar(input, wt, &mut want, g, acc, ep);
            assert_eq!(bits(&got), bits(&want));
        };
    for (ci, &(n, c, hw, o, k, p)) in [
        (1, 4, [5, 1], 4, [3, 3], iso(1, 1, 1, 4)),
        (1, 4, [5, 7], 4, [3, 3], iso(1, 1, 1, 4)),
        (1, 4, [7, 19], 4, [3, 3], iso(1, 1, 1, 4)),
        (2, 6, [9, 37], 12, [3, 3], iso(1, 1, 1, 6)),
        (1, 4, [8, 21], 4, [5, 5], iso(1, 2, 1, 4)),
        (1, 4, [9, 17], 4, [3, 3], iso(1, 2, 2, 4)),
        (1, 2, [3, 0], 2, [3, 3], params([1, 1], [1, 2], [1, 1], 2)),
    ]
    .iter()
    .enumerate()
    {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt) = (data(n * c * hw[0] * hw[1], 401 + ci as u32), data(o * g.kdim(), 4100 + ci as u32));
        let bias: Vec<f32> = (0..o).map(|j| if j % 2 == 0 { 0.0 } else { j as f32 * 0.2 - 0.5 }).collect();
        let input = ConvInput { parts: &[ConvPart::contiguous(&x, c, hw[0] * hw[1])] };
        let run_dw = |init: Vec<f32>, acc: bool, ep: Option<ChannelEpilogue<'_>>| {
            let (mut got, mut want) = (init.clone(), init);
            depthwise_forward(input, &wt, &mut got, &g, acc, ep);
            super::depthwise::depthwise_forward_scalar(input, &wt, &mut want, &g, acc, ep);
            for (&gv, &wv) in got.iter().zip(&want) {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                assert_eq!(gv.to_bits(), wv.to_bits());
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                assert!((gv - wv).abs() <= 1e-5 * (1.0 + wv.abs()));
            }
        };
        for ep in [
            None,
            epi(Some(&bias), None),
            epi(Some(&bias), Some(UnaryOp::Silu)),
            epi(Some(&bias), Some(UnaryOp::Relu)),
            epi(Some(&bias), Some(UnaryOp::Sigmoid)),
        ] {
            run_dw(vec![f32::NAN; n * o * g.ohw()], false, ep);
        }
        let prior: Vec<f32> = data(n * o * g.ohw(), 4200 + ci as u32)
            .into_iter()
            .map(|v| if v == 0.0 { 0.25 } else { v })
            .collect();
        run_dw(prior, true, None);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let g = geom(1, 2, [1, 1], 2, [1, 3], params([1, 1], [0, 1], [1, 1], 2));
        assert_dw_bits(&[1.0, 1.0], &[f32::INFINITY, 2.0, 1.0, 1.0, -1.0, 1.0], &g, f32::NAN, false, None);
        assert_dw_bits(&[0.0, 0.0], &[1.0, -1.0, 1.0, 1.0, -1.0, 1.0], &g, -0.0, true, None);
        assert_dw_bits(
            &vec![1.0; 2048],
            &[1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            &geom(1, 2, [1024, 1], 2, [1, 3], params([1, 1], [0, 1 << 21], [1, 1 << 21], 2)),
            f32::NAN,
            false,
            None,
        );
        assert_dw_bits(
            &[1.0; 6],
            &[1.0, 2.0, 3.0, 4.0],
            &geom(1, 2, [3, 1], 2, [2, 1], params([1, 1], [1 << 30, 0], [(1 << 31) - 1, 1], 2)),
            f32::NAN,
            false,
            None,
        );
    }
    let bias = [f32::NAN, -0.0];
    assert_dw_bits(
        &[-0.0; 40],
        &[1.0, 1.0],
        &geom(1, 2, [2, 10], 2, [1, 1], iso(1, 0, 1, 2)),
        f32::NAN,
        false,
        epi(Some(&bias), Some(UnaryOp::Relu)),
    );
    let check_nan_wino = |hw: [usize; 2], acts: &[UnaryOp], run_pair: SimdPairFn| {
        let g = geom(1, 4, hw, 2, [3, 3], iso(1, 1, 1, 1));
        let (x, w) = (vec![0.0; 4 * hw[0] * hw[1]], vec![0.0; 72]);
        let inp = ConvInput { parts: &[ConvPart::contiguous(&x, 4, hw[0] * hw[1])] };
        for &act in acts {
            let (mut got, mut want) = (vec![0.0; 2 * g.ohw()], vec![0.0; 2 * g.ohw()]);
            run_pair(inp, &w, &g, epi(Some(&bias), Some(act)), &mut got, &mut want);
            for (&gv, &wv) in got.iter().zip(&want) {
                assert!((wv.is_nan() && gv.is_nan()) || gv.to_bits() == wv.to_bits());
            }
        }
    };
    check_nan_wino([4, 10], &[UnaryOp::Relu, UnaryOp::Hardswish], |inp, w, g, ep, got, want| {
        let u = transform_weights(w, 2, 4);
        winograd_forward(inp, &u, got, g, ep);
        super::winograd::winograd_forward_scalar(inp, &u, want, g, ep);
    });
    check_nan_wino([4, 20], &[UnaryOp::Relu], |inp, w, g, ep, got, want| {
        let u = transform_weights4(w, 2, 4);
        winograd4_forward(inp, w, &u, got, g, ep);
        super::winograd4::winograd4_forward_scalar(inp, w, &u, want, g, ep);
    });
}
