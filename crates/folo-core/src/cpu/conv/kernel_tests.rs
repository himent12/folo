//! Unit tests of the conv kernels: depthwise, GEMM, and Winograd paths against independent `f64` references,
//! fused epilogue bit parity, scratch-budget invariance, and Winograd determinism / SIMD parity.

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
    params([s, s], [pad, pad], [d, d], g)
}

fn epi<'a>(bias: Option<&'a [f32]>, act: Option<UnaryOp>) -> Option<BiasAct<'a>> {
    Some(BiasAct { bias, act })
}

/// Independent `f64` forward conv reference: `(sum, Σ|terms|)` per output element.
fn reference(x: &[f32], wt: &[f32], g: &ConvGeom) -> Vec<(f64, f64)> {
    let (cg, og) = (g.cg(), g.og());
    let mut out = Vec::with_capacity(g.n * g.o * g.ohw());
    for img in 0..g.n {
        for oc in 0..g.o {
            let grp = oc / og;
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let (mut s, mut a) = (0f64, 0f64);
                    for ci in 0..cg {
                        let ic = grp * cg + ci;
                        for ky in 0..g.kh {
                            for kx in 0..g.kw {
                                let iy = (oy * g.p.stride[0] + ky * g.p.dilation[0]) as isize
                                    - g.p.padding[0] as isize;
                                let ix = (ox * g.p.stride[1] + kx * g.p.dilation[1]) as isize
                                    - g.p.padding[1] as isize;
                                if !(0..g.h as isize).contains(&iy) || !(0..g.w as isize).contains(&ix) {
                                    continue;
                                }
                                let xv = x[((img * g.c + ic) * g.h + iy as usize) * g.w + ix as usize] as f64;
                                let wv = wt[((oc * cg + ci) * g.kh + ky) * g.kw + kx] as f64;
                                s += xv * wv;
                                a += (xv * wv).abs();
                            }
                        }
                    }
                    out.push((s, a));
                }
            }
        }
    }
    out
}

fn case_data(i: usize, g: &ConvGeom) -> (Vec<f32>, Vec<f32>) {
    (data(g.n * g.c * g.h * g.w, 7 + i as u32), data(g.o * g.kdim(), 300 + i as u32))
}

fn direct_bound(_: &[f32], _: &[f32], g: &ConvGeom, want: &[(f64, f64)]) -> (Vec<f64>, f64) {
    let k = g.kdim() as f64 * EPS;
    (want.iter().map(|&(_, a)| k * a).collect(), k)
}

fn check(cases: &[Case]) {
    check_with(
        cases,
        case_data,
        direct_bound,
        |x, wt, out, g, epi| conv2d_forward(x, wt, out, g, false, epi),
        true,
    );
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
        for (e, act) in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)].into_iter().enumerate() {
            for with_bias in [false, true] {
                let epi = (with_bias || act.is_some())
                    .then_some(BiasAct { bias: with_bias.then_some(&bias[..]), act });
                let mut got = vec![f32::NAN; n * o * ohw];
                forward(&x, &wt, &mut got, &g, epi);
                for (q, ((&y, &(s, _)), &allow)) in got.iter().zip(&want).zip(&allow).enumerate() {
                    let b = if with_bias { bias[(q / ohw) % o] as f64 } else { 0.0 };
                    let t = s + b;
                    let (want, slope) = match act {
                        None => (t, 1.0),
                        Some(UnaryOp::Silu) => (silu(t), 1.1),
                        _ => (t.max(0.0), 1.0),
                    };
                    let act_err = if act.is_some() { 5e-7 * want.abs() + 1e-7 } else { 0.0 };
                    let tol = slope * (allow + bias_factor * b.abs()) + act_err;
                    assert!(
                        (y as f64 - want).abs() <= tol,
                        "case {i} ({g:?}) epi {e}/{with_bias} at {q}: {y} vs {want} (tol {tol})"
                    );
                }
            }
        }
        if !accumulate {
            continue;
        }
        let prior = data(n * o * ohw, 900 + i as u32);
        let mut got = prior.clone();
        conv2d_forward(&x, &wt, &mut got, &g, true, None);
        for (q, ((&y, &(s, a)), &p0)) in got.iter().zip(&want).zip(&prior).enumerate() {
            let want = s + p0 as f64;
            let tol = (g.kdim() as f64 + 1.0) * 1.2e-7 * (a + (p0 as f64).abs()) + 1e-7;
            assert!((y as f64 - want).abs() <= tol, "case {i} accumulate at {q}: {y} vs {want}");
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

#[test]
fn depthwise_matches_reference() {
    check(&[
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
    ]);
}

#[test]
fn gemm_paths_match_reference() {
    let mut cases = gemm_cases().to_vec();
    cases.push((1, 3, [17, 19], 11, [3, 3], iso(2, 1, 1, 1)));
    check(&cases);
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
                let epi = BiasAct { bias: with_bias.then_some(&bias[..]), act };
                let (mut got, mut want) = (vec![f32::NAN; n * o * ohw], vec![f32::NAN; n * o * ohw]);
                conv2d_forward(&x, &wt, &mut got, &g, false, Some(epi));
                let part = [ConvPart::contiguous(&x, c, hwi)];
                let input = ConvInput { parts: &part };
                for (img, out_img) in want.chunks_mut(o * ohw).enumerate() {
                    let planes = input.planes(img, hwi);
                    for grp in 0..g.p.groups {
                        let a = Strided::lhs(&wt, grp * og * kdim, kdim, 1);
                        let b = Im2Col { planes: &planes[grp * cg..(grp + 1) * cg], g };
                        let cblk = &mut out_img[grp * og * ohw..(grp + 1) * og * ohw];
                        gemm_ex(og, ohw, kdim, &a, &b, cblk, ohw, false, 1, None);
                        for r in 0..og {
                            epi.rows_from(grp * og).apply(r, &mut cblk[r * ohw..(r + 1) * ohw]);
                        }
                    }
                }
                assert_eq!(bits(&got), bits(&want), "case {i} ({g:?}) act {act:?} bias {with_bias}");
            }
        }
    }
}

fn conv_bits(g: &ConvGeom) -> Vec<Vec<u32>> {
    let (x, wt, gy) = (data(g.n * g.c * g.h * g.w, 1), data(g.o * g.kdim(), 2), data(g.n * g.o * g.ohw(), 3));
    let (mut gw, mut y, mut gx) = (vec![0f32; wt.len()], vec![0f32; gy.len()], vec![0f32; x.len()]);
    conv2d_backward_weight(&x, &gy, &mut gw, g);
    conv2d_forward(&x, &wt, &mut y, g, false, None);
    conv2d_backward_input(&gy, &wt, &mut gx, g);
    [gw, y, gx].into_iter().map(|v| bits(&v)).collect()
}

fn with_budget<T>(floats: usize, f: impl FnOnce() -> T) -> T {
    set_image_scratch_budget(floats);
    let r = f();
    set_image_scratch_budget(IMAGE_SCRATCH_BUDGET);
    r
}

#[test]
fn image_scratch_budget_does_not_change_results() {
    let cases: [Case; 7] = [
        (5, 16, [21, 19], 24, [3, 3], iso(1, 1, 1, 1)),
        (5, 16, [21, 19], 24, [3, 3], iso(2, 1, 1, 1)),
        (4, 12, [17, 15], 8, [5, 5], iso(1, 4, 2, 2)),
        (3, 64, [9, 11], 24, [1, 1], iso(1, 0, 1, 1)),
        (6, 8, [30, 26], 16, [3, 3], iso(3, 2, 1, 1)),
        (64, 32, [40, 40], 32, [3, 3], iso(1, 1, 1, 1)),
        (64, 64, [20, 20], 64, [3, 3], iso(1, 1, 1, 1)),
    ];
    for (i, (n, c, hw, o, k, p)) in cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let all = with_budget(usize::MAX, || conv_bits(&g));
        let one = shifted_scratch(&g).max(g.kdim() * g.ohw()).max(1);
        for budget in [IMAGE_SCRATCH_BUDGET, 1, 3 * one] {
            assert!(with_budget(budget, || conv_bits(&g)) == all, "case {i}, budget {budget}");
        }
    }
}

fn winograd_cases() -> Vec<Case> {
    let p = |pad: usize| params([1, 1], [pad, pad], [1, 1], 1);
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
        (1, 64, [40, 40], 64, [3, 3], p(1)),
        (1, 16, [80, 80], 32, [3, 3], p(1)),
    ]
}

fn winograd(x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, epi: Option<ChannelEpilogue<'_>>) {
    assert!(super::winograd::winograd_shape(g));
    let u = transform_weights(wt, g.o, g.c);
    let part = [ConvPart::contiguous(x, g.c, g.h * g.w)];
    winograd_forward(ConvInput { parts: &part }, &u, out, g, epi);
}

fn winograd4(x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, epi: Option<ChannelEpilogue<'_>>) {
    assert!(super::winograd::winograd_shape(g));
    let u = transform_weights4(wt, g.o, g.c);
    let part = [ConvPart::contiguous(x, g.c, g.h * g.w)];
    winograd4_forward(ConvInput { parts: &part }, wt, &u, out, g, epi);
}

/// Winograd error bound `(C + c_add) · 2^-23 · scale · Σ_c D_c · G_c` for tile size `tile` and patch `tile + 2`.
fn winograd_bound_for(
    tile: usize,
    c_add: f64,
    scale: f64,
    x: &[f32],
    wt: &[f32],
    g: &ConvGeom,
) -> (Vec<f64>, f64) {
    let (c, (th, tw), patch) = (g.c, (g.oh.div_ceil(tile), g.ow.div_ceil(tile)), tile + 2);
    let [ph, pw] = g.p.padding.map(|p| p as isize);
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

fn winograd_bound(x: &[f32], wt: &[f32], g: &ConvGeom, _: &[(f64, f64)]) -> (Vec<f64>, f64) {
    winograd_bound_for(2, 8.0, 9.0, x, wt, g)
}

fn winograd4_bound(x: &[f32], wt: &[f32], g: &ConvGeom, _: &[(f64, f64)]) -> (Vec<f64>, f64) {
    winograd_bound_for(4, 16.0, 140.0, x, wt, g)
}

fn check_winograd_ref(
    const_hw: [usize; 2],
    bound: Bound,
    forward: impl Fn(&[f32], &[f32], &mut [f32], &ConvGeom, Option<ChannelEpilogue<'_>>),
) {
    check_with(&winograd_cases(), case_data, bound, &forward, false);
    let ones = |_: usize, g: &ConvGeom| (vec![1.0; g.n * g.c * g.h * g.w], vec![0.1; g.o * g.kdim()]);
    check_with(&[(1, 512, const_hw, 8, [3, 3], iso(1, 0, 1, 1))], ones, bound, &forward, false);
}

#[test]
fn winograd_matches_reference() {
    check_winograd_ref([4, 4], winograd_bound, winograd);
}

#[test]
fn winograd4_matches_reference() {
    check_winograd_ref([6, 6], winograd4_bound, winograd4);
}

fn check_winograd_deterministic(
    seed_x: u32,
    seed_w: u32,
    thread_counts: &[usize],
    forward: impl Fn(&[f32], &[f32], &mut [f32], &ConvGeom, Option<ChannelEpilogue<'_>>) + Sync,
) {
    for (i, (n, c, hw, o, k, prm)) in winograd_cases().into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, prm);
        let (x, wt) = (data(n * c * hw[0] * hw[1], seed_x + i as u32), data(o * g.kdim(), seed_w + i as u32));
        let bias: Vec<f32> = (0..o).map(|c| c as f32 * 0.1 - 0.5).collect();
        let epi = Some(BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) });
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut y = vec![f32::NAN; n * o * g.ohw()];
            pool.install(|| forward(&x, &wt, &mut y, &g, epi));
            bits(&y)
        };
        let one = run(1);
        for &th in thread_counts {
            assert_eq!(run(th), one, "case {i} ({g:?}): depends on thread count {th}");
        }
        let (per, g1) = (c * hw[0] * hw[1], ConvGeom { n: 1, ..g });
        for img in 0..n {
            let mut y = vec![f32::NAN; o * g.ohw()];
            forward(&x[img * per..(img + 1) * per], &wt, &mut y, &g1, epi);
            assert_eq!(
                bits(&y)[..],
                one[img * o * g.ohw()..(img + 1) * o * g.ohw()],
                "case {i}: image {img}"
            );
        }
    }
}

#[test]
fn winograd_is_deterministic() {
    check_winograd_deterministic(70, 700, &[3, 28], winograd);
}

#[test]
fn winograd4_is_deterministic() {
    check_winograd_deterministic(80, 800, &[3, 8, 28], winograd4);
}

fn check_winograd_simd_parity(
    shapes: &[(usize, usize, [usize; 2], usize)],
    seed_x: u32,
    seed_w: u32,
    epis_of: impl for<'a> Fn(&'a [f32], &'a [f32]) -> Vec<Option<BiasAct<'a>>>,
    run_pair: impl Fn(ConvInput<'_>, &[f32], &ConvGeom, Option<ChannelEpilogue<'_>>, &mut [f32], &mut [f32]),
) {
    let p = params([1, 1], [1, 1], [1, 1], 1);
    for (idx, &(n, c, hw, o)) in shapes.iter().enumerate() {
        let g = geom(n, c, hw, o, [3, 3], p);
        let (x, wt) =
            (data(n * c * hw[0] * hw[1], seed_x + idx as u32), data(o * g.kdim(), seed_w + idx as u32));
        let part = [ConvPart::contiguous(&x, c, hw[0] * hw[1])];
        let input = ConvInput { parts: &part };
        let zeros = vec![0.0f32; o];
        let mut bias: Vec<f32> = (0..o).map(|k| k as f32 * 0.17 - 0.5).collect();
        if o > 1 {
            bias[1] = 0.0;
        }
        for (ei, epi) in epis_of(&zeros, &bias).into_iter().enumerate() {
            let (mut got, mut want) = (vec![f32::NAN; n * o * g.ohw()], vec![f32::NAN; n * o * g.ohw()]);
            run_pair(input, &wt, &g, epi, &mut got, &mut want);
            assert_eq!(
                got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits()),
                None,
                "shape {idx} ({n}x{c}->{o}@{hw:?}) epi {ei}"
            );
        }
    }
}

#[test]
fn winograd4_avx2_matches_scalar_bit_for_bit() {
    use UnaryOp::*;
    let shapes = [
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
    ];
    check_winograd_simd_parity(
        &shapes,
        91,
        910,
        |z, b| {
            vec![
                None,
                epi(Some(z), None),
                epi(Some(b), None),
                epi(None, Some(Silu)),
                epi(Some(z), Some(Silu)),
                epi(Some(b), Some(Silu)),
                epi(None, Some(Relu)),
                epi(Some(z), Some(Relu)),
                epi(Some(b), Some(Relu)),
                epi(Some(b), Some(Sigmoid)),
            ]
        },
        |input, wt, g, ep, got, want| {
            let u = transform_weights4(wt, g.o, g.c);
            winograd4_forward(input, wt, &u, got, g, ep);
            super::winograd4::winograd4_forward_scalar(input, wt, &u, want, g, ep);
        },
    );
}

#[test]
fn winograd2_avx2_matches_scalar_bitwise_across_epilogues() {
    use UnaryOp::*;
    let shapes = [
        (1, 16, [15, 15], 8),
        (1, 16, [16, 17], 12),
        (1, 16, [19, 31], 8),
        (1, 16, [20, 32], 12),
        (1, 16, [13, 35], 8),
        (2, 16, [25, 67], 16),
    ];
    check_winograd_simd_parity(
        &shapes,
        101,
        1010,
        |z, b| {
            vec![
                None,
                epi(Some(z), None),
                epi(Some(b), None),
                epi(None, Some(Silu)),
                epi(Some(b), Some(Silu)),
                epi(Some(b), Some(Relu)),
                epi(Some(b), Some(LeakyRelu(0.1))),
                epi(Some(b), Some(Hardswish)),
                epi(Some(b), Some(Sigmoid)),
            ]
        },
        |input, wt, g, ep, got, want| {
            let u = transform_weights(wt, g.o, g.c);
            winograd_forward(input, &u, got, g, ep);
            super::winograd::winograd_forward_scalar(input, &u, want, g, ep);
        },
    );
}

#[test]
fn depthwise_backward_and_col2im_match_naive() {
    let cases = [
        (2, 8, [17, 37], 8, [3, 3], iso(1, 1, 1, 8)),
        (2, 6, [15, 29], 12, [3, 3], iso(1, 1, 1, 6)),
        (2, 8, [17, 35], 8, [3, 3], iso(2, 1, 1, 8)),
        (1, 4, [13, 25], 4, [3, 3], iso(1, 2, 2, 4)),
        (2, 8, [17, 35], 12, [3, 3], iso(2, 1, 1, 1)),
        (1, 6, [11, 29], 8, [3, 3], iso(1, 3, 1, 1)),
    ];
    for (ci, (n, c, hw, o, k, p)) in cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt, gy) = (
            data(n * c * hw[0] * hw[1], 201 + ci as u32),
            data(o * g.kdim(), 2010 + ci as u32),
            data(n * o * g.ohw(), 3010 + ci as u32),
        );
        let (mut gx, mut gw) = (vec![0f32; x.len()], vec![0f32; wt.len()]);
        conv2d_backward_input(&gy, &wt, &mut gx, &g);
        conv2d_backward_weight(&x, &gy, &mut gw, &g);

        let ((cg, og), [sh, sw], [ph, pw], [dh, dw]) = (
            (g.cg(), g.og()),
            p.stride.map(|v| v as isize),
            p.padding.map(|v| v as isize),
            p.dilation.map(|v| v as isize),
        );
        let (mut ref_gx, mut ref_gw) = (vec![0f64; x.len()], vec![0f64; wt.len()]);
        for img in 0..n {
            for grp in 0..p.groups {
                for oi in 0..og {
                    let oc = grp * og + oi;
                    for ci_l in 0..cg {
                        let ic = grp * cg + ci_l;
                        for oy in 0..g.oh {
                            for ox in 0..g.ow {
                                let gval = gy[((img * o + oc) * g.oh + oy) * g.ow + ox] as f64;
                                for ky in 0..k[0] {
                                    let iy = oy as isize * sh - ph + ky as isize * dh;
                                    if !(0..hw[0] as isize).contains(&iy) {
                                        continue;
                                    }
                                    for kx in 0..k[1] {
                                        let ix = ox as isize * sw - pw + kx as isize * dw;
                                        if !(0..hw[1] as isize).contains(&ix) {
                                            continue;
                                        }
                                        let xi = ((img * c + ic) * hw[0] + iy as usize) * hw[1] + ix as usize;
                                        let wi = ((oc * cg + ci_l) * k[0] + ky) * k[1] + kx;
                                        ref_gx[xi] += gval * wt[wi] as f64;
                                        ref_gw[wi] += gval * x[xi] as f64;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (label, got_v, want_v) in [("gx", &gx, &ref_gx), ("gw", &gw, &ref_gw)] {
            for (i, (&got, &want)) in got_v.iter().zip(want_v).enumerate() {
                assert!(
                    (got as f64 - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "case {ci} {label}[{i}]: {got} vs {want}"
                );
            }
        }
    }
}

fn assert_dw_bits(
    x: &[f32],
    wt: &[f32],
    g: &ConvGeom,
    init: f32,
    acc: bool,
    epi: Option<ChannelEpilogue<'_>>,
) {
    let part = [ConvPart::contiguous(x, g.c, g.h * g.w)];
    let input = ConvInput { parts: &part };
    let (mut got, mut want) = (vec![init; g.n * g.o * g.ohw()], vec![init; g.n * g.o * g.ohw()]);
    depthwise_forward(input, wt, &mut got, g, acc, epi);
    super::depthwise::depthwise_forward_scalar(input, wt, &mut want, g, acc, epi);
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn depthwise_simd_matches_scalar_parity() {
    let cases = [
        (1, 4, [5, 1], 4, [3, 3], iso(1, 1, 1, 4)),
        (1, 4, [5, 7], 4, [3, 3], iso(1, 1, 1, 4)),
        (1, 4, [7, 19], 4, [3, 3], iso(1, 1, 1, 4)),
        (2, 6, [9, 37], 12, [3, 3], iso(1, 1, 1, 6)),
        (1, 4, [8, 21], 4, [5, 5], iso(1, 2, 1, 4)),
        (1, 4, [9, 17], 4, [3, 3], iso(1, 2, 2, 4)),
        (1, 2, [3, 0], 2, [3, 3], params([1, 1], [1, 2], [1, 1], 2)),
    ];
    let check_close = |got: &[f32], want: &[f32], label: &str| {
        for (q, (&gv, &wv)) in got.iter().zip(want).enumerate() {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            assert_eq!(gv.to_bits(), wv.to_bits(), "{label} at {q}: {gv} vs {wv}");
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            assert!((gv - wv).abs() <= 1e-5 * (1.0 + wv.abs()), "{label} at {q}: {gv} vs {wv}");
        }
    };
    for (ci, &(n, c, hw, o, k, p)) in cases.iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt) = (data(n * c * hw[0] * hw[1], 401 + ci as u32), data(o * g.kdim(), 4100 + ci as u32));
        let bias: Vec<f32> = (0..o).map(|j| if j % 2 == 0 { 0.0 } else { j as f32 * 0.2 - 0.5 }).collect();
        let part = [ConvPart::contiguous(&x, c, hw[0] * hw[1])];
        let input = ConvInput { parts: &part };
        let run_dw = |init: Vec<f32>, acc: bool, ep: Option<ChannelEpilogue<'_>>, label: &str| {
            let (mut got, mut want) = (init.clone(), init);
            depthwise_forward(input, &wt, &mut got, &g, acc, ep);
            super::depthwise::depthwise_forward_scalar(input, &wt, &mut want, &g, acc, ep);
            check_close(&got, &want, label);
        };
        let epis = [
            None,
            epi(Some(&bias), None),
            epi(Some(&bias), Some(UnaryOp::Silu)),
            epi(Some(&bias), Some(UnaryOp::Relu)),
            epi(Some(&bias), Some(UnaryOp::Sigmoid)),
        ];
        for (ei, ep) in epis.into_iter().enumerate() {
            run_dw(vec![f32::NAN; n * o * g.ohw()], false, ep, &format!("case {ci} epi {ei}"));
        }
        let prior: Vec<f32> = data(n * o * g.ohw(), 4200 + ci as u32)
            .into_iter()
            .map(|v| if v == 0.0 { 0.25 } else { v })
            .collect();
        run_dw(prior, true, None, &format!("case {ci} acc"));
    }

    #[cfg(target_arch = "wasm32")]
    {
        let g = geom(1, 2, [1, 1], 2, [1, 3], params([1, 1], [0, 1], [1, 1], 2));
        assert_dw_bits(&[1.0, 1.0], &[f32::INFINITY, 2.0, 1.0, 1.0, -1.0, 1.0], &g, f32::NAN, false, None);
        assert_dw_bits(&[0.0, 0.0], &[1.0, -1.0, 1.0, 1.0, -1.0, 1.0], &g, -0.0, true, None);
        let g_big = geom(1, 2, [1024, 1], 2, [1, 3], params([1, 1], [0, 1 << 21], [1, 1 << 21], 2));
        assert_dw_bits(&vec![1.0; 2 * 1024], &[1.0, 2.0, 3.0, -1.0, 0.5, 2.0], &g_big, f32::NAN, false, None);
        let g_vert = geom(1, 2, [3, 1], 2, [2, 1], params([1, 1], [1 << 30, 0], [(1 << 31) - 1, 1], 2));
        assert_dw_bits(&[1.0; 6], &[1.0, 2.0, 3.0, 4.0], &g_vert, f32::NAN, false, None);
    }

    // Fused ReLU and Hardswish with NaN and -0.0 bias across SIMD prefix and scalar tail lanes.
    let bias = [f32::NAN, -0.0];
    let g_wide = geom(1, 2, [2, 10], 2, [1, 1], iso(1, 0, 1, 2));
    assert_dw_bits(&[-0.0; 40], &[1.0, 1.0], &g_wide, f32::NAN, false, epi(Some(&bias), Some(UnaryOp::Relu)));

    let check_nan_wino = |hw: [usize; 2], acts: &[UnaryOp], run_pair: SimdPairFn| {
        let g = geom(1, 4, hw, 2, [3, 3], iso(1, 1, 1, 1));
        let (x, w) = (vec![0.0; 4 * hw[0] * hw[1]], vec![0.0; 72]);
        let part = [ConvPart::contiguous(&x, 4, hw[0] * hw[1])];
        for &act in acts {
            let (mut got, mut want) = (vec![0.0; 2 * g.ohw()], vec![0.0; 2 * g.ohw()]);
            run_pair(ConvInput { parts: &part }, &w, &g, epi(Some(&bias), Some(act)), &mut got, &mut want);
            for (q, (&gv, &wv)) in got.iter().zip(&want).enumerate() {
                assert!((wv.is_nan() && gv.is_nan()) || gv.to_bits() == wv.to_bits(), "{act:?} at {q}");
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
