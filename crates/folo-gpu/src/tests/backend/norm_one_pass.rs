//! The single-pass LayerNorm / RMSNorm backward (`norm_bwd_one_pass`) against the two-pass route and the CPU, where it
//! takes over from that route, and the finishing pass it shares (`split_col_sum_finish`).

use folo_core::{DType, Tensor};

use super::fixtures::{
    assert_close_t, assert_registered, cpu_f32, f16_dtypes, f16_round, f32_t, f32_v, force_no_subgroups,
    g_vec, lift, randn, randn_w, to_dev, trace_ops,
};
use crate::kernels::use_subgroups;
use crate::tests::{alloc_private_dev, read_pod, upload_pod};

const ONE_PASS: &str = "norm_bwd_one_pass";
const FINISH: &str = "split_col_sum_finish";

/// `[dx, dweight, dbias]` of LayerNorm, or `[dx, dweight]` of RMSNorm.
fn norm_grads(rms: bool, x: &Tensor, w: &Tensor, b: &Tensor, g: &Tensor) -> Vec<Tensor> {
    let y = if rms { x.rms_norm(Some(w), 1e-5) } else { x.layer_norm(Some(w), Some(b), 1e-5) };
    let gr = y.unwrap().backward_with(g).unwrap();
    let leaves: &[&Tensor] = if rms { &[x, w] } else { &[x, w, b] };
    leaves.iter().map(|t| gr.get(t).unwrap().clone()).collect()
}

#[test]
fn one_pass_norm_backward_matches_two_pass_and_cpu() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    // Rows around the point where one pass takes over, chunks of 1 to 4 rows, widths of 1 to 8 units per lane, and
    // the first `vec4` and scalar rows too wide for it.
    let shapes: &[(usize, usize)] = &[
        (255, 64),
        (256, 64),
        (257, 384),
        (513, 1),
        (600, 130),
        (1031, 768),
        (1540, 36),
        (300, 1024),
        (300, 1028),
        (300, 255),
        (300, 257),
    ];
    for (i, &(n, d)) in shapes.iter().enumerate() {
        let seed = 5200 + 10 * i as u64;
        let (x, w) = (randn(&[n, d], seed).add_scalar(0.3).unwrap(), randn_w(&[d], seed + 1));
        let (b, g) = (randn(&[d], seed + 2), randn(&[n, d], seed + 3));
        let units = if d % 4 == 0 { d / 4 } else { d };
        let one_pass = n >= 256 && units <= 256 && use_subgroups(&ctx);
        for rms in [false, true] {
            for &dt in f16_dtypes(dev) {
                let half = dt == DType::F16;
                let what = format!("{n}x{d} rms={rms} {dt:?}");
                let q = |t: &Tensor| if half { f16_round(t) } else { t.clone() };
                let cpu_leaf = |t: &Tensor| t.detach().requires_grad_();
                let want = norm_grads(rms, &cpu_leaf(&q(&x)), &cpu_leaf(&w), &cpu_leaf(&b), &q(&g));
                let run = |portable: bool| {
                    let _p = force_no_subgroups(portable);
                    let (xg, wg, bg) =
                        (lift(&x, dev, dt), lift(&w, dev, DType::F32), lift(&b, dev, DType::F32));
                    let gg = to_dev(&g, dev, dt);
                    trace_ops(&ctx, || norm_grads(rms, &xg, &wg, &bg, &gg))
                };
                let ((one, ops), (two, ops_two)) = (run(false), run(true));
                assert_eq!(ops.contains(&ONE_PASS), one_pass, "{what}: {ops:?}");
                assert!(!ops_two.contains(&ONE_PASS), "{what}: {ops_two:?}");
                // The sums over `n` rows of order one: the reference itself is good to about `n * eps`.
                let (atol, rtol) = if half { (2e-2, 1e-2) } else { (1e-3, 1e-3) };
                for ((o, t), (c, name)) in one.iter().zip(&two).zip(want.iter().zip(["dx", "dw", "db"])) {
                    assert_eq!(o.dtype(), t.dtype(), "{what} {name}");
                    assert_close_t(&f32_t(o), &cpu_f32(c), atol, rtol, &format!("{what} {name} vs CPU"));
                    assert_close_t(&f32_t(o), &f32_t(t), atol, rtol, &format!("{what} {name} vs two-pass"));
                }
            }
        }
    }
    assert_registered(&ctx);
}

/// A row that is not finite must not change the other rows' `dx`, a large common offset must not leak into it, and
/// repeated runs must agree to the bit.
#[test]
fn one_pass_norm_backward_edges() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !use_subgroups(&ctx) {
        return;
    }
    let (n, d) = (700usize, 40usize);
    let (w, b, g) = (randn_w(&[d], 5301), randn(&[d], 5302), randn(&[n, d], 5303));
    let mut xv = f32_v(&randn(&[n, d], 5300));
    // Rows 0 and 5 hold a NaN, row 6 an infinity, row 7 is constant and row 8 sits on a large offset. The first
    // element is also what lanes past the end of a row load (and must drop).
    xv[0] = f32::NAN;
    xv[5 * d + 3] = f32::NAN;
    xv[6 * d + 39] = f32::INFINITY;
    xv[7 * d..8 * d].fill(2.5);
    xv[8 * d..9 * d].iter_mut().for_each(|v| *v += 1e4);
    let run = |portable: bool| {
        let _p = force_no_subgroups(portable);
        let x = g_vec(xv.clone(), [n, d], dev).requires_grad_();
        let (wg, bg, gg) =
            (lift(&w, dev, DType::F32), lift(&b, dev, DType::F32), to_dev(&g, dev, DType::F32));
        let (r, ops) = trace_ops(&ctx, || norm_grads(false, &x, &wg, &bg, &gg));
        assert_eq!(ops.contains(&ONE_PASS), !portable);
        r.iter().map(f32_v).collect::<Vec<_>>()
    };
    let (one, two) = (run(false), run(true));
    for (r, (o, t)) in one[0].chunks(d).zip(two[0].chunks(d)).enumerate() {
        let what = |c: usize| format!("dx row {r} col {c}: {} vs {}", o[c], t[c]);
        for c in 0..d {
            assert_eq!(o[c].is_nan(), t[c].is_nan(), "{}", what(c));
            // A constant row has `rstd = 1 / sqrt(eps)`, which scales its rounding errors too.
            let tol = if r == 7 { 5e-2 } else { 1e-3 };
            assert!(o[c].is_nan() || (o[c] - t[c]).abs() <= tol + 1e-3 * t[c].abs(), "{}", what(c));
        }
        assert!(
            [0, 5, 6].contains(&r) || o.iter().all(|v| v.is_finite()),
            "row {r} caught a neighbour's NaN"
        );
    }
    // `dbias` is the column sum of `g`, whatever `x` holds; `dweight` sums over the broken rows.
    let want_db = f32_v(&g.sum([0], false).unwrap());
    for (c, (o, t)) in one[2].iter().zip(&want_db).enumerate() {
        assert!((o - t).abs() <= 1e-3 + 1e-4 * t.abs(), "db col {c}: {o} vs {t}");
    }
    for (c, (o, t)) in one[1].iter().zip(&two[1]).enumerate() {
        assert_eq!(o.is_nan(), t.is_nan(), "dw col {c}: {o} vs {t}");
    }
    let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
    let first = bits(&one);
    for rep in 0..8 {
        assert_eq!(bits(&run(false)), first, "repeat {rep}");
    }

    // A NaN in the gradient's first element stays in row 0 of `dx` and column 0 of the parameter gradients.
    let mut gv = f32_v(&g);
    gv[0] = f32::NAN;
    let x = lift(&randn(&[n, d], 5304), dev, DType::F32);
    let (wg, bg) = (lift(&w, dev, DType::F32), lift(&b, dev, DType::F32));
    let r = norm_grads(false, &x, &wg, &bg, &g_vec(gv, [n, d], dev));
    assert!(f32_v(&r[0])[d..].iter().all(|v| v.is_finite()), "dx past row 0");
    for (name, t) in [("dw", &r[1]), ("db", &r[2])] {
        let v = f32_v(t);
        assert!(v[0].is_nan() && v[1..].iter().all(|x| x.is_finite()), "{name}: {v:?}");
    }
}

/// `split_col_sum_finish` against a CPU sum: one and two buffers, `vec4` and scalar columns, and split counts around
/// its 8-thread by 4-row stride.
#[test]
fn split_col_sum_finish_sums_every_partial_row() {
    let Some((ctx, _)) = alloc_private_dev() else { return };
    for splits in [2usize, 7, 8, 9, 24, 25, 31, 32, 33, 64, 100, 511] {
        for cols in [1usize, 31, 33, 128, 132, 520] {
            // Whole numbers, so that the order of the sum cannot matter.
            let part = |k: usize| -> Vec<f32> {
                (0..splits * cols).map(|i| ((i * 31 + k * 17) % 97) as f32 - 48.0).collect()
            };
            let sum = |v: &[f32]| -> Vec<f32> {
                (0..cols).map(|c| (0..splits).map(|s| v[s * cols + c]).sum()).collect()
            };
            let (a, b) = (part(1), part(2));
            let (pa, pb) = (upload_pod(&ctx, &a), upload_pod(&ctx, &b));
            for (use_a, use_b) in [(true, true), (true, false), (false, true)] {
                let bytes = (cols * 4) as u64;
                let (oa, ob) = (ctx.alloc(bytes).unwrap(), ctx.alloc(bytes).unwrap());
                let parts = (use_a.then_some(pa.raw()), use_b.then_some(pb.raw()));
                let outs = (use_a.then_some(oa.raw()), use_b.then_some(ob.raw()));
                crate::kernels::split_sum::split_col_sum_finish(&ctx, parts, outs, splits, cols).unwrap();
                for (on, out, want) in [(use_a, &oa, &a), (use_b, &ob, &b)] {
                    if on {
                        let got: Vec<f32> = read_pod(&ctx, out.raw(), cols);
                        assert_eq!(got, sum(want), "{FINISH} splits={splits} cols={cols}");
                    }
                }
            }
        }
    }
}
