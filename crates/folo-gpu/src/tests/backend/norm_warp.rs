//! The one-row-per-subgroup norm forwards (`WARP_ROW`): which rows take them, parity with the CPU around every width
//! limit, and F16 rows, which skip the rescaling of extreme rows.

use folo_core::{DType, Device, Tensor, no_grad};
use half::f16;

use super::fixtures::{
    assert_close_t, dev, f16_dtypes, f16_round, f32_t, f32_v, force_no_subgroups, randn, randn_w, to_dev,
};
use crate::backend::try_norm_residual_affine;
use crate::kernels::use_subgroups;
use crate::tests::alloc_private_dev;

/// Each forward that shares the shader, with the most units per lane it takes for F32 rows.
const OPS: [(&str, usize); 4] =
    [("layer_norm", 8), ("rms_norm", 6), ("layer_norm_adaln", 8), ("norm_res", 6)];

/// `op` on `x` with F32 weight-like `w` and bias-like `b`. The residual is `x + 0`, so its norm is LayerNorm.
fn run(op: &str, x: &Tensor, w: &Tensor, b: &Tensor, eps: f32) -> Tensor {
    let one = |t: &Tensor| t.to_dtype(x.dtype()).unwrap().reshape([1, 1, t.numel()]).unwrap();
    match op {
        "layer_norm" => x.layer_norm(Some(w), Some(b), eps),
        "rms_norm" => x.rms_norm(Some(w), eps),
        "layer_norm_adaln" => x.layer_norm_adaln(None, None, Some(&one(w)), Some(&one(b)), eps),
        _ => {
            let zero = x.mul_scalar(0.0).unwrap();
            try_norm_residual_affine(x, &zero, None, None, Some(w), Some(b), eps, false, x.dtype())
                .map(|r| r.expect("a fused kernel").1)
        }
    }
    .unwrap()
}

#[test]
fn narrow_rows_and_many_wide_ones_take_one_subgroup_and_match_cpu() {
    // A context of its own, so that the traces hold no other test's dispatches.
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    let _ng = no_grad();
    // Scalar and `vec4` rows on both sides of 1, 4, 6 and 8 units per lane, few of them and enough of them.
    let widths = [31, 33, 127, 129, 191, 193, 255, 257, 512, 516, 768, 772, 1000, 1024, 1028];
    let few = widths.map(|d| (3, d)).into_iter().chain([(511, 516), (511, 129)]);
    let many = widths[2..].iter().map(|&d| (513, d));
    for (i, (rows, d)) in few.chain(many).enumerate() {
        let seed = 9100 + 10 * i as u64;
        let x = randn(&[1, rows, d], seed).add_scalar(0.3).unwrap();
        let (w, b) = (randn_w(&[d], seed + 1), randn(&[d], seed + 2));
        let (wg, bg) = (to_dev(&w, dev, DType::F32), to_dev(&b, dev, DType::F32));
        let cols = if d % 4 == 0 { d / 4 } else { d }.div_ceil(32);
        let enough = cols <= 4 || rows >= 512;
        for &dt in f16_dtypes(dev) {
            let half = dt == DType::F16;
            let q = |t: &Tensor| if half { f16_round(t) } else { t.clone() };
            let (xc, xg) = (q(&x), to_dev(&x, dev, dt));
            for (op, f32_cols) in OPS {
                if op == "norm_res" && ctx.caps().max_storage_buffers < 8 {
                    continue;
                }
                let what = format!("{op} {rows}x{d} {dt:?}");
                let want = match op {
                    "rms_norm" => xc.rms_norm(Some(&w), 1e-5),
                    "layer_norm_adaln" => {
                        xc.layer_norm(Some(&q(&w).add_scalar(1.0).unwrap()), Some(&q(&b)), 1e-5)
                    }
                    _ => xc.layer_norm(Some(&w), Some(&b), 1e-5),
                }
                .unwrap();
                let (atol, rtol) = if half { (6e-3, 5e-3) } else { (3e-4, 3e-4) };
                for portable in [false, true] {
                    let _fg = force_no_subgroups(portable);
                    ctx.trace_begin();
                    let got = run(op, &xg, &wg, &bg, 1e-5);
                    let trace = ctx.trace_end();
                    assert_eq!(got.dtype(), dt, "{what}");
                    assert_close_t(&f32_t(&got), &want, atol, rtol, &format!("{what} portable={portable}"));
                    let spec = &trace.last().unwrap().spec;
                    let warp = use_subgroups(&ctx) && enough && cols <= if half { 8 } else { f32_cols };
                    assert_eq!(spec.contains("WARP_ROW=1"), warp, "{what}: {spec}");
                    assert_eq!(spec.contains(&format!("COLS={cols}")), warp, "{what}: {spec}");
                    assert_eq!(spec.contains("F16_ROW=1"), warp && half, "{what}: {spec}");
                }
            }
        }
    }
}

/// Rows of `d` F16 values that need care: equal values, equal but for one F16 step, the largest and smallest values.
fn f16_edge_rows(d: usize) -> Vec<Vec<f32>> {
    let val = |bits: u16| f16::from_bits(bits).to_f32();
    let (max, tiny) = (val(0x7bff), val(1));
    let mut rows = vec![vec![0.0; d], vec![-0.0; d], vec![max; d], vec![-max; d], vec![tiny; d]];
    for bits in (1..0x7bff).step_by(97) {
        rows.push(vec![val(bits); d]);
        // The odd one out also comes first, where the kernel takes its offsets from.
        for at in [0, d / 3] {
            let mut row = vec![-val(bits); d];
            row[at] = -val(bits + 1);
            rows.push(row);
        }
    }
    for (a, b) in [(max, -max), (max, 0.0), (tiny, 0.0), (tiny, -tiny), (max, tiny)] {
        rows.push((0..d).map(|i| if i % 2 == 0 { a } else { b }).collect());
        rows.push((0..d).map(|i| if i == d - 1 { a } else { b }).collect());
    }
    rows
}

fn upload_f16(rows: &[Vec<f32>], dev: Device) -> Tensor {
    let d = rows[0].len();
    to_dev(&Tensor::from_vec(rows.concat(), [1, rows.len(), d]).unwrap(), dev, DType::F16)
}

/// A constant row must give exactly 0 although its mean is rounded, and every other row must match F64 arithmetic.
#[test]
fn f16_rows_without_rescaling_are_right_at_the_edges() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let ctx = crate::GpuContext::shared().unwrap();
    let _ng = no_grad();
    // Most GPUs divide exactly by 384 and 768 but not by 250, 1000 or 1020.
    for d in [250usize, 384, 1000, 1020] {
        let rows = f16_edge_rows(d);
        assert!(rows.len() >= 512, "too few rows for wide ones to take one subgroup");
        let x = upload_f16(&rows, dev);
        let (one, zero) =
            (Tensor::ones([d]).to_device(dev).unwrap(), Tensor::zeros([d]).to_device(dev).unwrap());
        for (op, _) in OPS {
            if op == "norm_res" && ctx.caps().max_storage_buffers < 8 {
                continue;
            }
            // AdaLN multiplies by `1 + scale`.
            let w = if op == "layer_norm_adaln" { &zero } else { &one };
            for portable in [false, true] {
                let _fg = force_no_subgroups(portable);
                let got = f32_v(&f32_t(&run(op, &x, w, &zero, 1e-5)));
                for (row, got) in rows.iter().zip(got.chunks(d)) {
                    let mean =
                        |f: &dyn Fn(f64) -> f64| row.iter().map(|&v| f(v as f64)).sum::<f64>() / d as f64;
                    let mu = if op == "rms_norm" { 0.0 } else { mean(&|v| v) };
                    let rstd = 1.0 / (mean(&|v| (v - mu).powi(2)) + 1e-5f32 as f64).sqrt();
                    let constant = op != "rms_norm" && row.iter().all(|v| v == &row[0]);
                    for (i, (&x, &y)) in row.iter().zip(got).enumerate() {
                        let want = if constant { 0.0 } else { (x as f64 - mu) * rstd };
                        let tol = if constant { 0.0 } else { 6e-3 + 1e-3 * want.abs() };
                        assert!(
                            (y as f64 - want).abs() <= tol,
                            "{op} d={d} portable={portable} row {}, {}.. at {i}: got {y}, want {want}",
                            row[0],
                            row[1]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn f16_rows_keep_nan_and_infinity_to_themselves() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let _ng = no_grad();
    let (d, inf) = (1000, f32::INFINITY);
    let plain: Vec<f32> = (0..d).map(|i| (i % 7) as f32 - 3.0).collect();
    let mut rows = Vec::new();
    for bad in
        [&[(0, f32::NAN)][..], &[(999, f32::NAN)], &[(0, inf)], &[(500, -inf)], &[(3, inf), (700, -inf)]]
    {
        let mut row = plain.clone();
        bad.iter().for_each(|&(i, v)| row[i] = v);
        rows.extend([plain.clone(), row]);
    }
    rows.resize(601, plain);
    let x = upload_f16(&rows, dev);
    let (w, b) = (Tensor::ones([d]).to_device(dev).unwrap(), Tensor::zeros([d]).to_device(dev).unwrap());
    let norm = |x: &Tensor| f32_v(&f32_t(&x.layer_norm(Some(&w), Some(&b), 1e-5).unwrap()));
    let alone = norm(&upload_f16(&vec![rows[0].clone(); 512], dev));
    let y = norm(&x);
    for (r, y) in y.chunks(d).enumerate() {
        let clean = r % 2 == 0 || r > 10;
        assert!(y.iter().all(|v| if clean { v.is_finite() } else { v.is_nan() }), "row {r}");
        assert!(!clean || y == &alone[..d], "row {r} differs from a batch without bad rows");
    }

    // `eps = 0` keeps the full kernel, where a constant row is 0 / 0.
    let x = upload_f16(&[vec![vec![1.5; d]; 511], rows[..1].to_vec()].concat(), dev);
    ctx.trace_begin();
    let y = f32_v(&f32_t(&x.layer_norm(None, None, 0.0).unwrap()));
    let trace = ctx.trace_end();
    assert!(!trace.last().unwrap().spec.contains("F16_ROW"));
    let (constant, plain) = y.split_at(511 * d);
    assert!(constant.iter().all(|v| v.is_nan()) && plain.iter().all(|v| v.is_finite()));
}
