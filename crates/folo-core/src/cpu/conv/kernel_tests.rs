//! Conv kernel unit tests: depthwise, GEMM, and Winograd F(2x2)/F(4x4) against `f64` references,
//! fused epilogue bit parity, scratch-budget invariance, determinism, and SIMD parity.

use super::im2col::Im2Col;
use super::shifted::shifted_scratch;
use super::small_c::uses_small_c;
use super::*;
use crate::backend::UnaryOp;
use crate::cpu::test_support::{
    assert_bits_eq, assert_close_f64_rel, assert_close_max, assert_same_slice, bits, hash_data, with_threads,
};

type Case = (usize, usize, [usize; 2], usize, [usize; 2], Conv2dParams);
type Bound = fn(&[f32], &[f32], &ConvGeom, &[(f64, f64)]) -> (Vec<f64>, f64);

const EPS: f64 = 1.0 / (1u64 << 23) as f64;

pub(super) fn geom(n: usize, c: usize, hw: [usize; 2], o: usize, k: [usize; 2], p: Conv2dParams) -> ConvGeom {
    let out = |i: usize, k: usize| (hw[i] + 2 * p.padding[i] - p.dilation[i] * (k - 1) - 1) / p.stride[i] + 1;
    ConvGeom { n, c, h: hw[0], w: hw[1], o, kh: k[0], kw: k[1], oh: out(0, k[0]), ow: out(1, k[1]), p }
}
pub(super) fn params(
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Conv2dParams {
    Conv2dParams { stride, padding, dilation, groups }
}
pub(super) fn iso(s: usize, pad: usize, d: usize, g: usize) -> Conv2dParams {
    params([s; 2], [pad; 2], [d; 2], g)
}
pub(super) fn epi<'a>(bias: Option<&'a [f32]>, act: Option<UnaryOp>) -> Option<BiasAct<'a>> {
    Some(BiasAct { bias, act })
}
pub(super) fn check_dw_vs_scalar(
    x: &[f32],
    wt: &[f32],
    g: &ConvGeom,
    init: Vec<f32>,
    acc: bool,
    ep: Option<ChannelEpilogue<'_>>,
    tol: Option<f32>,
) {
    let input = ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] };
    let (mut got, mut want) = (init.clone(), init);
    depthwise_forward(input, wt, &mut got, g, acc, ep);
    super::depthwise::depthwise_forward_scalar(input, wt, &mut want, g, acc, ep);
    match tol {
        None => assert_bits_eq(&got, &want, "dw bits"),
        Some(t) => assert_close_max(&got, &want, t, "dw"),
    }
}
fn case_data(i: usize, g: &ConvGeom) -> (Vec<f32>, Vec<f32>) {
    (hash_data(g.n * g.c * g.h * g.w, 7 + i as u32), hash_data(g.o * g.kdim(), 300 + i as u32))
}
fn direct_bound(_: &[f32], _: &[f32], g: &ConvGeom, want: &[(f64, f64)]) -> (Vec<f64>, f64) {
    let k = g.kdim() as f64 * EPS;
    (want.iter().map(|&(_, a)| k * a).collect(), k)
}

/// Walk every valid `(yi, xi, wi)` tap for `g` (shared by forward and backward `f64` references).
pub(super) fn visit_taps(g: &ConvGeom, mut f: impl FnMut(usize, usize, usize)) {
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
                                if (0..g.w as isize).contains(&ix) {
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
}

fn reference(x: &[f32], wt: &[f32], g: &ConvGeom) -> Vec<(f64, f64)> {
    let mut out = vec![(0f64, 0f64); g.n * g.o * g.ohw()];
    visit_taps(g, |yi, xi, wi| {
        let p = x[xi] as f64 * wt[wi] as f64;
        (out[yi].0, out[yi].1) = (out[yi].0 + p, out[yi].1 + p.abs());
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
        let (bias, ohw): (Vec<f32>, usize) = ((0..o).map(|c| c as f32 * 0.25 - 1.0).collect(), g.ohw());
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
            let prior = hash_data(n * o * ohw, 900 + i as u32);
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
    #[rustfmt::skip]
    let c = [
        (1, 20, [7, 9], 13, [1, 1], iso(1, 0, 1, 1)), (2, 300, [5, 7], 7, [1, 1], iso(1, 0, 1, 1)),
        (2, 8, [11, 13], 10, [3, 3], iso(1, 1, 1, 1)), (1, 40, [6, 7], 8, [3, 3], iso(1, 1, 1, 1)),
        (1, 8, [9, 9], 6, [3, 3], iso(1, 1, 1, 2)), (1, 6, [13, 15], 9, [3, 3], iso(2, 1, 1, 1)),
        (1, 5, [12, 9], 7, [3, 3], iso(2, 0, 1, 1)), (1, 6, [10, 11], 5, [5, 5], iso(2, 2, 1, 1)),
        (1, 5, [15, 14], 4, [3, 3], iso(2, 2, 2, 1)), (1, 5, [16, 17], 6, [3, 3], iso(3, 1, 1, 1)),
        (1, 6, [12, 13], 5, [3, 3], params([2, 1], [1, 1], [1, 1], 1)),
        (1, 6, [9, 14], 5, [3, 3], params([1, 2], [1, 1], [1, 1], 1)),
    ];
    c
}

fn winograd_cases() -> Vec<Case> {
    #[rustfmt::skip]
    let specs = [
        (1, 1, [1, 1], 1, 1), (1, 2, [1, 2], 3, 1), (1, 3, [2, 2], 1, 1), (2, 5, [7, 9], 7, 1),
        (1, 4, [3, 3], 5, 0), (1, 4, [6, 5], 3, 0), (1, 3, [4, 7], 2, 3), (1, 7, [33, 35], 9, 1),
        (1, 2, [5, 300], 3, 1), (1, 300, [6, 7], 13, 1), (3, 32, [20, 20], 64, 1), (1, 192, [20, 20], 192, 1),
        (1, 256, [20, 20], 64, 1), (1, 192, [20, 20], 32, 1), (1, 64, [40, 40], 64, 1), (1, 16, [80, 80], 32, 1),
    ];
    specs.into_iter().map(|(n, c, hw, o, pad)| (n, c, hw, o, [3, 3], iso(1, pad, 1, 1))).collect()
}

fn run_wino(f4: bool, x: &[f32], wt: &[f32], out: &mut [f32], g: &ConvGeom, ep: Option<ChannelEpilogue<'_>>) {
    assert!(super::winograd::winograd_shape(g));
    let inp = ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] };
    if f4 {
        winograd4_forward(inp, wt, &transform_weights4(wt, g.o, g.c), out, g, ep);
    } else {
        winograd_forward(inp, &transform_weights(wt, g.o, g.c), out, g, ep);
    }
}

fn run_wino_pair(
    f4: bool,
    inp: ConvInput<'_>,
    wt: &[f32],
    g: &ConvGeom,
    ep: Option<ChannelEpilogue<'_>>,
    got: &mut [f32],
    want: &mut [f32],
) {
    if f4 {
        let u = transform_weights4(wt, g.o, g.c);
        winograd4_forward(inp, wt, &u, got, g, ep);
        super::winograd4::winograd4_forward_scalar(inp, wt, &u, want, g, ep);
    } else {
        let u = transform_weights(wt, g.o, g.c);
        winograd_forward(inp, &u, got, g, ep);
        super::winograd::winograd_forward_scalar(inp, &u, want, g, ep);
    }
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
    #[rustfmt::skip]
    let mut cases = vec![
        (1, 64, [80, 80], 64, [3, 3], iso(1, 1, 1, 64)), (1, 256, [20, 20], 256, [3, 3], iso(1, 1, 1, 256)),
        (2, 3, [1, 1], 3, [3, 3], iso(1, 1, 1, 3)), (1, 2, [5, 7], 2, [3, 3], iso(1, 1, 1, 2)),
        (1, 3, [9, 37], 3, [3, 3], iso(1, 1, 1, 3)), (1, 2, [6, 41], 2, [5, 5], iso(1, 2, 1, 2)),
        (1, 2, [4, 3], 2, [5, 7], params([1, 1], [3, 4], [1, 1], 2)), (1, 3, [11, 19], 3, [3, 3], iso(1, 2, 2, 3)),
        (2, 2, [8, 9], 4, [3, 3], iso(1, 1, 1, 2)), (1, 4, [7, 13], 4, [1, 5], params([1, 1], [0, 2], [1, 1], 4)),
        (1, 3, [10, 10], 3, [3, 3], iso(1, 0, 1, 3)), (1, 3, [12, 17], 3, [3, 3], iso(2, 1, 1, 3)),
        (1, 2, [9, 8], 4, [3, 3], params([2, 1], [1, 1], [1, 1], 2)),
        (1, 2, [3, 0], 2, [1, 1], params([1, 1], [0, 1], [1, 1], 2)),
        (2, 2, [3, 0], 4, [3, 3], params([1, 1], [1, 2], [1, 1], 2)), (1, 3, [17, 19], 11, [3, 3], iso(2, 1, 1, 1)),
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
        let (x, wt) =
            (hash_data(n * c * hw[0] * hw[1], 40 + i as u32), hash_data(o * g.kdim(), 500 + i as u32));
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
                        (0..og)
                            .for_each(|r| ep.rows_from(grp * og).apply(r, &mut cblk[r * ohw..(r + 1) * ohw]));
                    }
                }
                assert_bits_eq(&got, &want, &format!("case {i} act {act:?} bias {with_bias}"));
            }
        }
    }
}

#[test]
fn pointwise_bias_only_head_reuses_inference_weights() {
    use crate::Tensor;

    let p = iso(1, 0, 1, 1);
    let g = geom(1, 64, [20, 20], 80, [1, 1], p);
    let (x, w) = case_data(8, &g);
    let x = Tensor::from_vec(x, [1, g.c, g.h, g.w]).unwrap();
    let w = Tensor::from_vec(w, [g.o, g.c, 1, 1]).unwrap();
    let mut bias = hash_data(g.o, 5);
    bias[..2].copy_from_slice(&[0.0, -0.0]);
    let bias = Tensor::from_vec(bias, [g.o]).unwrap();
    let run = || bits(&x.conv2d_with(&w, Some(&bias), &p).unwrap().to_vec::<f32>().unwrap());
    let before = pointwise_pack_count();
    let reference = crate::with_grad(run);
    assert_eq!(pointwise_pack_count(), before);
    crate::with_no_grad(|| {
        assert_eq!(run(), reference);
        assert_eq!(run(), reference);
        assert_eq!(pointwise_pack_count() - before, usize::from(fast_pointwise(&g)));
    });
}

#[test]
fn packed_pointwise_matches_unpacked_across_parts_groups_and_workers() {
    // A 20x20 plane has 25 full panels. Split the channels inside both a group and a KC block,
    // and keep a gap between images in each part, as for a channel slice of a batched activation.
    for (n, groups, k, m, hw, act) in [
        (1, 1, 32, 32, [16, 16], None),
        (1, 1, 48, 64, [20, 20], Some(UnaryOp::Silu)),
        (1, 1, 96, 128, [20, 32], Some(UnaryOp::Silu)),
        (2, 2, 260, 32, [20, 20], Some(UnaryOp::Silu)),
        (1, 1, 528, 37, [16, 16], Some(UnaryOp::Silu)),
        (1, 1, 528, 37, [16, 16], None),
    ] {
        let g = geom(n, groups * k, hw, groups * m, [1, 1], iso(1, 0, 1, groups));
        let (a, b) = (k - 7, g.c - (k - 7));
        let plane = g.ohw();
        let left = hash_data(n * (a + 1) * plane, 268);
        let right = hash_data(n * (b + 1) * plane, 351);
        let parts = [
            ConvPart { data: &left, offset: plane, img_stride: (a + 1) * plane, c: a },
            ConvPart { data: &right, offset: 0, img_stride: (b + 1) * plane, c: b },
        ];
        let weights = hash_data(g.o * k, 434);
        let packed = pack_pointwise_weights(&weights, &g);
        let bias = hash_data(g.o, 575);
        let run = |pa: Option<&[f32]>| {
            let mut out = vec![f32::NAN; n * g.o * plane];
            conv2d_forward_parts_with_packed(
                ConvInput { parts: &parts },
                &weights,
                pa,
                &mut out,
                &g,
                false,
                epi(Some(&bias), act),
            );
            assert!(out.iter().all(|v| v.is_finite()));
            bits(&out)
        };
        let expected = run(None);
        for threads in [1, 4] {
            let got = with_threads(threads, || crate::with_no_grad(|| run(Some(&packed))));
            assert_eq!(got, expected, "{k} -> {m}, {groups} groups, {threads} threads");
        }
    }
}

#[test]
fn narrow_direct_panels_match_shifted_rows() {
    // Both sizes cross KC boundaries. Include a partial six-row strip,
    // and an expanded decoder input large enough to split K in general GEMM.
    for (side, c, o, act) in [
        (8, 192, 187, Some(UnaryOp::Silu)),
        (8, 384, 192, None),
        (16, 128, 128, None),
        (16, 256, 128, Some(UnaryOp::Gelu)),
    ] {
        let g = geom(1, c, [side; 2], o, [3; 2], iso(1, 1, 1, 1));
        let ((x, wt), bias) = (case_data(6, &g), hash_data(o, 7));
        let run = || {
            let mut out = vec![f32::NAN; o * g.ohw()];
            conv2d_forward(&x, &wt, &mut out, &g, false, epi(Some(&bias), act));
            assert!(out.iter().all(|v| v.is_finite()));
            out
        };
        let reference = crate::with_grad(|| {
            assert!(!g.pack_shifted_panels());
            run()
        });
        for threads in [1, 4] {
            let got = with_threads(threads, || {
                let _guard = crate::no_grad();
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    g.pack_shifted_panels(),
                    crate::cpu::has_avx2_fma() && !crate::cpu::gemm::uses_avx512()
                );
                run()
            });
            assert_bits_eq(&got, &reference, &format!("side={side} c={c} threads={threads}"));
        }
    }
}

#[test]
fn narrow_panels_cover_offset_outputs_and_packed_weight_fallback() {
    let _ng = crate::no_grad();
    for (batch, c, hw, o) in [
        (2, 192, [8, 8], 192),
        (1, 192, [8, 16], 192),
        (1, 127, [16, 16], 128),
        (1, 385, [8, 8], 192),
        (1, 192, [8, 8], 193),
    ] {
        assert!(!geom(batch, c, hw, o, [3; 2], iso(1, 1, 1, 1)).pack_shifted_panels());
    }
    // Force the row driver directly so AVX-512 hosts also exercise the two
    // AVX2 loads. Ordinary convolution gives the paired kernel precedence.
    for side in [8, 16] {
        let g = geom(1, 129, [side; 2], 131, [3; 2], iso(1, 1, 1, 1));
        let (x, wt) = case_data(9, &g);
        let planes = x.chunks_exact(g.ohw()).collect::<Vec<_>>();
        let ordinary = ShiftedRows::new(&planes, &g, false);
        let narrow = ShiftedRows::build(&planes, &g, false, true);
        assert_bits_eq(&narrow.buf, &ordinary.buf, "narrow halo and plane slack");
        let (m, k, len) = (g.o, g.kdim(), g.o * g.ohw());
        for a in [Strided::lhs(&wt, 0, k, 1), Strided::lhs(&wt, 0, 1, m)] {
            let run = |sr: &ShiftedRows, pack, out: &mut [f32]| {
                let b = RowPtrs { rows: &sr.rows, n: sr.n, pack };
                gemm_rows(m, k, &a, &b, out, sr.map, 4, None);
            };
            let mut expected = vec![f32::NAN; len];
            run(&ordinary, false, &mut expected);
            assert!(expected.iter().all(|x| x.is_finite()));
            for offset in [0, 4] {
                let mut buf = vec![f32::NAN; len + 36];
                let start = 16 + buf.as_ptr().align_offset(64) + offset;
                let (prefix, rest) = buf.split_at_mut(start);
                let (out, suffix) = rest.split_at_mut(len);
                run(&narrow, true, out);
                assert_bits_eq(out, &expected, "narrow output");
                assert!(prefix.iter().chain(suffix.iter()).all(|x| x.is_nan()));
            }
        }
    }
}

#[test]
fn narrow_input_gradient_preserves_row_boundaries_and_nonfinite_values() {
    // Autograd runs backward under no_grad. Its flipped stride-one convolution
    // uses the same direct panels, with the channel counts swapped and no bias.
    for side in [8, 16] {
        let g = geom(1, 131, [side; 2], 129, [3; 2], iso(1, 1, 1, 1));
        let wt = hash_data(g.o * g.kdim(), 72);
        let mut gy = hash_data(g.o * g.ohw(), 73);
        gy[..2].copy_from_slice(&[-0., 0.]);
        gy[side - 1] = f32::INFINITY;
        gy[side] = f32::NEG_INFINITY;
        *gy.last_mut().unwrap() = f32::NAN;
        let run = || {
            let mut gx = vec![f32::NAN; g.c * g.ohw()];
            conv2d_backward_input(&gy, &wt, &mut gx, &g);
            gx
        };
        let expected = crate::with_grad(run);
        assert!(expected.iter().any(|x| x.is_finite()));
        assert!(expected.iter().any(|x| x.is_infinite()));
        assert!(expected.iter().any(|x| x.is_nan()));
        for workers in [1, 4] {
            let got = with_threads(workers, || crate::with_no_grad(run));
            assert_same_slice(&got, &expected, "narrow input gradient");
        }
    }
}

#[test]
fn stride_two_panels_match_shifted_rows_across_workers() {
    for (c, w) in [(33, 27), (64, 30)] {
        let g = geom(1, c, [25, w], 65, [3, 3], iso(2, 1, 1, 1));
        let ((x, wt), bias) = (case_data(3, &g), hash_data(g.o, 4));
        let run = || {
            let mut out = vec![f32::NAN; g.o * g.ohw()];
            conv2d_forward(&x, &wt, &mut out, &g, false, epi(Some(&bias), Some(UnaryOp::Silu)));
            assert!(out.iter().all(|v| v.is_finite()));
            out
        };
        let reference = crate::with_grad(|| {
            assert!(!g.pack_shifted_panels());
            run()
        });
        for threads in [1, 4] {
            let got = with_threads(threads, || {
                let _guard = crate::no_grad();
                #[cfg(target_arch = "x86_64")]
                assert_eq!(g.pack_shifted_panels(), crate::cpu::has_avx2_fma());
                run()
            });
            assert_bits_eq(&got, &reference, &format!("width={w} threads={threads}"));
        }
    }
}

#[test]
fn image_scratch_budget_does_not_change_results() {
    let with_budget = |floats: usize, g: &ConvGeom| {
        set_image_scratch_budget(floats);
        let (x, wt, gy) = (
            hash_data(g.n * g.c * g.h * g.w, 1),
            hash_data(g.o * g.kdim(), 2),
            hash_data(g.n * g.o * g.ohw(), 3),
        );
        let (mut gw, mut y, mut gx) = (vec![0f32; wt.len()], vec![0f32; gy.len()], vec![0f32; x.len()]);
        conv2d_backward_weight(&x, &gy, &mut gw, g);
        conv2d_forward(&x, &wt, &mut y, g, false, None);
        conv2d_backward_input(&gy, &wt, &mut gx, g);
        set_image_scratch_budget(IMAGE_SCRATCH_BUDGET);
        [bits(&gw), bits(&y), bits(&gx)]
    };
    #[rustfmt::skip]
    let cases = [
        (5, 16, [21, 19], 24, [3, 3], iso(1, 1, 1, 1)), (5, 16, [21, 19], 24, [3, 3], iso(2, 1, 1, 1)),
        (4, 12, [17, 15], 8, [5, 5], iso(1, 4, 2, 2)), (3, 64, [9, 11], 24, [1, 1], iso(1, 0, 1, 1)),
        (6, 8, [30, 26], 16, [3, 3], iso(3, 2, 1, 1)), (64, 32, [40, 40], 32, [3, 3], iso(1, 1, 1, 1)),
        (64, 64, [20, 20], 64, [3, 3], iso(1, 1, 1, 1)),
    ];
    for (i, (n, c, hw, o, k, p)) in cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let (all, one) = (with_budget(usize::MAX, &g), shifted_scratch(&g).max(g.kdim() * g.ohw()).max(1));
        for budget in [IMAGE_SCRATCH_BUDGET, 1, 3 * one] {
            assert_eq!(with_budget(budget, &g), all, "case {i}, budget {budget}");
        }
    }
}

#[test]
fn transformed_planes_start_in_different_l1_sets() {
    for (channels, tb) in (1..=512).flat_map(|c| (1..=8).map(move |w| (c, 16 * w))) {
        let stride = super::winograd::plane_stride(channels, tb);
        assert!(stride >= channels * tb && stride % 16 == 0);
        // 64 sets of 64 bytes, and at most 36 planes.
        let sets: std::collections::HashSet<_> = (0..36).map(|plane| plane * stride / 16 % 64).collect();
        assert_eq!(sets.len(), 36, "{channels} channels, {tb} tiles");
    }
}

#[test]
fn winograd_f2_and_f4_reference_determinism_and_simd_parity() {
    use UnaryOp::*;
    let ones = |_: usize, g: &ConvGeom| (vec![1.0; g.n * g.c * g.h * g.w], vec![0.1; g.o * g.kdim()]);
    let b2: Bound = |x, wt, g, _| winograd_bound_for(2, 8.0, 9.0, x, wt, g);
    let b4: Bound = |x, wt, g, _| winograd_bound_for(4, 16.0, 140.0, x, wt, g);
    let cases = winograd_cases();
    for (f4, bnd) in [(false, b2), (true, b4)] {
        check_with(&cases, case_data, bnd, |x, w, o, g, e| run_wino(f4, x, w, o, g, e), false);
    }
    for (f4, bnd, hw, o, pad) in
        [(false, b2, [4, 4], 8, 0), (true, b4, [6, 6], 8, 0), (true, b4, [20, 20], 16, 1)]
    {
        check_with(
            &[(1, 512, hw, o, [3, 3], iso(1, pad, 1, 1))],
            ones,
            bnd,
            |x, w, out, g, e| run_wino(f4, x, w, out, g, e),
            false,
        );
    }

    for (f4, sx, sw) in [(false, 70u32, 700u32), (true, 80, 800)] {
        for (i, &(n, c, hw, o, k, prm)) in cases.iter().enumerate() {
            let g = geom(n, c, hw, o, k, prm);
            let (x, wt) =
                (hash_data(n * c * hw[0] * hw[1], sx + i as u32), hash_data(o * g.kdim(), sw + i as u32));
            let bias: Vec<f32> = (0..o).map(|c| c as f32 * 0.1 - 0.5).collect();
            let ep = epi(Some(&bias), Some(Silu));
            let run = |threads: usize| {
                let mut y = vec![f32::NAN; n * o * g.ohw()];
                with_threads(threads, || run_wino(f4, &x, &wt, &mut y, &g, ep));
                y
            };
            let one = run(1);
            for th in [3, 4, 8, 28] {
                assert_bits_eq(&run(th), &one, &format!("case {i} f4={f4} threads {th}"));
            }
            let (per, g1) = (c * hw[0] * hw[1], ConvGeom { n: 1, ..g });
            for img in 0..n {
                let mut y = vec![f32::NAN; o * g.ohw()];
                run_wino(f4, &x[img * per..(img + 1) * per], &wt, &mut y, &g1, ep);
                assert_bits_eq(&y, &one[img * o * g.ohw()..(img + 1) * o * g.ohw()], "per-image");
            }
        }
    }

    #[rustfmt::skip]
    let f4_shapes = [
        (1, 4, [5, 5], 4), (1, 4, [7, 11], 6), (1, 8, [9, 15], 8), (1, 8, [13, 21], 8),
        (1, 8, [17, 27], 12), (1, 8, [19, 31], 8), (1, 8, [21, 35], 12), (1, 8, [25, 46], 8),
        (1, 8, [25, 50], 8), (1, 8, [11, 67], 8), (2, 16, [24, 80], 16),
        // Five tiles per row. A vector can cross two row boundaries, and the last
        // block has padded lanes. A block starting mid-row needs both input halos.
        (1, 16, [20, 20], 13), (1, 16, [36, 40], 12),
    ];
    #[rustfmt::skip]
    let f2_shapes = [
        (1, 16, [15, 15], 8), (1, 16, [16, 17], 12), (1, 16, [19, 31], 8),
        (1, 16, [20, 32], 12), (1, 16, [13, 35], 8), (2, 16, [25, 67], 16),
        // Full F(2x2) tiles with row ends inside vectors and inside blocks.
        (1, 16, [12, 10], 13), (1, 16, [20, 20], 12),
    ];
    #[rustfmt::skip]
    let common = [
        (None, None), (Some(true), None), (Some(false), None), (None, Some(Silu)),
        (Some(false), Some(Silu)), (Some(false), Some(Relu)), (Some(false), Some(Sigmoid)),
    ];
    for (f4, shapes, sx, sw, extra) in [
        (
            true,
            &f4_shapes[..],
            91u32,
            910u32,
            &[(Some(true), Some(Silu)), (None, Some(Relu)), (Some(true), Some(Relu))][..],
        ),
        (
            false,
            &f2_shapes[..],
            101,
            1010,
            &[(Some(false), Some(LeakyRelu(0.1))), (Some(false), Some(Hardswish))][..],
        ),
    ] {
        for (idx, &(n, c, hw, o)) in shapes.iter().enumerate() {
            let g = geom(n, c, hw, o, [3, 3], iso(1, 1, 1, 1));
            let (x, wt) =
                (hash_data(n * c * hw[0] * hw[1], sx + idx as u32), hash_data(o * g.kdim(), sw + idx as u32));
            let input = ConvInput { parts: &[ConvPart::contiguous(&x, c, hw[0] * hw[1])] };
            let (zeros, mut bias) =
                (vec![0.0f32; o], (0..o).map(|k| k as f32 * 0.17 - 0.5).collect::<Vec<_>>());
            if o > 1 {
                bias[1] = 0.0;
            }
            for &(b_mode, act) in common.iter().chain(extra) {
                let ep = (b_mode.is_some() || act.is_some())
                    .then_some(BiasAct { bias: b_mode.map(|z| if z { &zeros[..] } else { &bias[..] }), act });
                let (mut got, mut want) = (vec![f32::NAN; n * o * g.ohw()], vec![f32::NAN; n * o * g.ohw()]);
                run_wino_pair(f4, input, &wt, &g, ep, &mut got, &mut want);
                assert_bits_eq(&got, &want, &format!("f4={f4} shape {idx} {b_mode:?}/{act:?}"));
            }
        }
    }
}

#[test]
fn depthwise_backward_col2im_and_simd_parity() {
    #[rustfmt::skip]
    let bwd_cases = [
        (2, 8, [17, 37], 8, [3, 3], iso(1, 1, 1, 8)), (2, 6, [15, 29], 12, [3, 3], iso(1, 1, 1, 6)),
        (2, 8, [17, 35], 8, [3, 3], iso(2, 1, 1, 8)), (1, 4, [13, 25], 4, [3, 3], iso(1, 2, 2, 4)),
        (2, 8, [17, 35], 12, [3, 3], iso(2, 1, 1, 1)), (1, 6, [11, 29], 8, [3, 3], iso(1, 3, 1, 1)),
    ];
    for (ci, (n, c, hw, o, k, p)) in bwd_cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt, gy) = (
            hash_data(n * c * hw[0] * hw[1], 201 + ci as u32),
            hash_data(o * g.kdim(), 2010 + ci as u32),
            hash_data(n * o * g.ohw(), 3010 + ci as u32),
        );
        let (mut gx, mut gw, mut ref_gx, mut ref_gw) =
            (vec![0f32; x.len()], vec![0f32; wt.len()], vec![0f64; x.len()], vec![0f64; wt.len()]);
        conv2d_backward_input(&gy, &wt, &mut gx, &g);
        conv2d_backward_weight(&x, &gy, &mut gw, &g);
        visit_taps(&g, |yi, xi, wi| {
            let gv = gy[yi] as f64;
            (ref_gx[xi], ref_gw[wi]) = (ref_gx[xi] + gv * wt[wi] as f64, ref_gw[wi] + gv * x[xi] as f64);
        });
        assert_close_f64_rel(&gx, &ref_gx, 1e-4, &format!("gx {ci}"));
        assert_close_f64_rel(&gw, &ref_gw, 1e-4, &format!("gw {ci}"));
    }

    let tol = if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) { None } else { Some(1e-5) };
    #[rustfmt::skip]
    let dw_cases = [
        (1, 4, [5, 1], 4, [3, 3], iso(1, 1, 1, 4)), (1, 4, [5, 7], 4, [3, 3], iso(1, 1, 1, 4)),
        (1, 4, [7, 19], 4, [3, 3], iso(1, 1, 1, 4)), (2, 6, [9, 37], 12, [3, 3], iso(1, 1, 1, 6)),
        (1, 4, [8, 21], 4, [5, 5], iso(1, 2, 1, 4)), (1, 4, [9, 17], 4, [3, 3], iso(1, 2, 2, 4)),
        (1, 2, [3, 0], 2, [3, 3], params([1, 1], [1, 2], [1, 1], 2)),
    ];
    for (ci, (n, c, hw, o, k, p)) in dw_cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        let (x, wt) =
            (hash_data(n * c * hw[0] * hw[1], 401 + ci as u32), hash_data(o * g.kdim(), 4100 + ci as u32));
        let bias: Vec<f32> = (0..o).map(|j| if j % 2 == 0 { 0.0 } else { j as f32 * 0.2 - 0.5 }).collect();
        for ep in [
            None,
            epi(Some(&bias), None),
            epi(Some(&bias), Some(UnaryOp::Silu)),
            epi(Some(&bias), Some(UnaryOp::Relu)),
            epi(Some(&bias), Some(UnaryOp::Sigmoid)),
        ] {
            check_dw_vs_scalar(&x, &wt, &g, vec![f32::NAN; n * o * g.ohw()], false, ep, tol);
        }
        let prior: Vec<f32> = hash_data(n * o * g.ohw(), 4200 + ci as u32)
            .into_iter()
            .map(|v| if v == 0.0 { 0.25 } else { v })
            .collect();
        check_dw_vs_scalar(&x, &wt, &g, prior, true, None, tol);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let g1 = geom(1, 2, [1, 1], 2, [1, 3], params([1, 1], [0, 1], [1, 1], 2));
        let g3 = geom(1, 2, [1024, 1], 2, [1, 3], params([1, 1], [0, 1 << 21], [1, 1 << 21], 2));
        let g4 = geom(1, 2, [3, 1], 2, [2, 1], params([1, 1], [1 << 30, 0], [(1 << 31) - 1, 1], 2));
        for (g, x, wt, init, acc) in [
            (g1, vec![1.0, 1.0], vec![f32::INFINITY, 2.0, 1.0, 1.0, -1.0, 1.0], f32::NAN, false),
            (g1, vec![0.0, 0.0], vec![1.0, -1.0, 1.0, 1.0, -1.0, 1.0], -0.0, true),
            (g3, vec![1.0; 2048], vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0], f32::NAN, false),
            (g4, vec![1.0; 6], vec![1.0, 2.0, 3.0, 4.0], f32::NAN, false),
        ] {
            check_dw_vs_scalar(&x, &wt, &g, vec![init; 2 * g.ohw()], acc, None, None);
        }
    }
    let (bias, gn) = ([f32::NAN, -0.0], geom(1, 2, [2, 10], 2, [1, 1], iso(1, 0, 1, 2)));
    check_dw_vs_scalar(
        &[-0.0; 40],
        &[1.0, 1.0],
        &gn,
        vec![f32::NAN; 2 * gn.ohw()],
        false,
        epi(Some(&bias), Some(UnaryOp::Relu)),
        None,
    );
    for (f4, hw, acts) in [
        (false, [4usize, 10usize], &[UnaryOp::Relu, UnaryOp::Hardswish][..]),
        (true, [4, 20], &[UnaryOp::Relu]),
    ] {
        let (g, x, w) =
            (geom(1, 4, hw, 2, [3, 3], iso(1, 1, 1, 1)), vec![0.0; 4 * hw[0] * hw[1]], vec![0.0; 72]);
        let inp = ConvInput { parts: &[ConvPart::contiguous(&x, 4, hw[0] * hw[1])] };
        for &act in acts {
            let (mut got, mut want) = (vec![0.0; 2 * g.ohw()], vec![0.0; 2 * g.ohw()]);
            run_wino_pair(f4, inp, &w, &g, epi(Some(&bias), Some(act)), &mut got, &mut want);
            assert_same_slice(&got, &want, "nan wino");
        }
    }
}
