//! `try_vit_qkv_bias_flash_attn`: the `qkv` layer's bias added by the head split and its gradient summed by the pack,
//! against adding it before [`try_vit_qkv_flash_attn`] on the GPU and on the CPU.

use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::{
    try_vit_qkv_bias_flash_attn, try_vit_qkv_bias_flash_attn_key_mask, try_vit_qkv_flash_attn,
    try_vit_qkv_flash_attn_key_mask,
};

use crate::{
    TEST_LOCK, TcDevs, assert_close, assert_registered, check_grad, f32_bits, full_on,
    gpu_finite_diff_sampled, leaf, op_names, private_dev, private_no_f16_dev, randn, rounded, rounded_leaf,
    to_dev, to_f32_t, trace_ops, zeros_on,
};

type Win = Option<(usize, usize, usize, usize, usize)>;

/// `(label, b, n, heads, head_dim, window)`: `vec4` and odd head widths, one and several column groups, few and many
/// rows (the bias gradient splits its rows from 256 on), global and windowed with and without register tokens.
const CASES: &[(&str, usize, usize, usize, usize, Win)] = &[
    ("global vec4", 2, 16, 6, 64, None),
    ("global odd", 2, 11, 3, 10, None),
    ("global split", 3, 100, 12, 64, None),
    ("window r=0", 2, 64, 6, 64, Some((8, 8, 4, 4, 0))),
    ("window r=4 split", 5, 68, 6, 64, Some((8, 8, 4, 4, 4))),
    ("window odd r=2", 2, 26, 3, 10, Some((4, 6, 2, 3, 2))),
    ("window odd split", 11, 26, 5, 7, Some((4, 6, 2, 3, 2))),
];

#[test]
fn vit_qkv_bias_matches_a_separate_add() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some(tc) = TcDevs::new() else { return };
    if tc.ctx_tc.caps().max_storage_buffers < 8 {
        return;
    }
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };

    for (ci, &(label, b, n, heads, hd, win)) in CASES.iter().enumerate() {
        let (c, scale, seed) = (heads * hd, (hd as f32).powf(-0.5), 16100 + 10 * ci as u64);
        let qkv_c = randn(&[b, n, 3 * c], seed).mul_scalar(0.4).unwrap();
        let bias_c = randn(&[3 * c], seed + 1).mul_scalar(0.3).unwrap();
        let go_c = randn(&[b, n, c], seed + 2).mul_scalar(0.4).unwrap();
        for (mode, dev, dt, _, _) in tc.parity_targets(1e-3, 3e-2) {
            let tol = if dt == DType::F16 { 3e-2 } else { 1e-3 };
            for bias_dt in [DType::F32, DType::F16] {
                if bias_dt == DType::F16 && !tc.has_f16() {
                    continue;
                }
                let what = format!("{label} {mode} bias {bias_dt:?}");
                let go = to_dev(&go_c, dev, dt);
                let (q_ref, b_ref) = (leaf(&qkv_c, dev, dt), leaf(&bias_c, dev, bias_dt));
                let sum = q_ref.add(&b_ref.to_dtype(dt).unwrap()).unwrap();
                let y_ref = try_vit_qkv_flash_attn(&sum, heads, scale, win).unwrap().unwrap();
                let g_ref = y_ref.backward_with(&go).unwrap();

                let (q, bias) = (leaf(&qkv_c, dev, dt), leaf(&bias_c, dev, bias_dt));
                let y =
                    try_vit_qkv_bias_flash_attn(&q, Some(&bias), heads, scale, win).unwrap().expect("fused");
                assert_eq!(y.dtype(), dt);
                assert_close(&y, &y_ref, tol, tol, &format!("fwd {what}"));
                let g = y.backward_with(&go).unwrap();
                assert_eq!(g.get(&bias).unwrap().dtype(), bias_dt, "{what}");
                check_grad(&g, &g_ref, &q, &q_ref, tol, tol, &format!("d_qkv {what}"));
                // The reference sums in `F16` when `dt` is `F16`, over all rows.
                check_grad(&g, &g_ref, &bias, &b_ref, 2.0 * tol, 2.0 * tol, &format!("d_bias {what}"));
                // The bias gradient is the column sum of the gradient the pack wrote.
                let rows = to_f32_t(g.get(&q).unwrap()).reshape([b * n, 3 * c]).unwrap();
                let col_sum = rows.sum([0], false).unwrap();
                let atol = if dt == DType::F16 { 1e-2 } else { 1e-4 };
                let db = to_f32_t(g.get(&bias).unwrap());
                assert_close(&db, &col_sum, atol, 1e-2, &format!("d_bias is the column sum {what}"));

                // An `F32` gradient of an `F16` output takes the `F32` backward for a bias sum, and none without.
                if dt == DType::F16 {
                    let go32 = to_dev(&go_c, dev, DType::F32);
                    let back = |bias: &Tensor| {
                        let y =
                            try_vit_qkv_bias_flash_attn(&q, Some(bias), heads, scale, win).unwrap().unwrap();
                        y.backward_with(&go32).unwrap()
                    };
                    let (g32, g32_q) = (back(&bias), back(&bias.detach()));
                    check_grad(&g32, &g_ref, &q, &q_ref, tol, tol, &format!("d_qkv of F32 {what}"));
                    check_grad(
                        &g32,
                        &g_ref,
                        &bias,
                        &b_ref,
                        2.0 * tol,
                        2.0 * tol,
                        &format!("d_bias of F32 {what}"),
                    );
                    check_grad(&g32_q, &g_ref, &q, &q_ref, tol, tol, &format!("d_qkv alone of F32 {what}"));
                }
            }
        }

        // The CPU reference, on the path that needs no `shader-f16`.
        let (q_cpu, b_cpu) = (rounded_leaf(&qkv_c, DType::F32), rounded_leaf(&bias_c, DType::F32));
        if win.is_none() {
            let sum = q_cpu.add(&b_cpu).unwrap();
            let part = |off: usize| {
                let p = sum.narrow(2, off, c).unwrap().reshape([b, n, heads, hd]).unwrap();
                p.transpose(1, 2).unwrap().contiguous().unwrap()
            };
            let y_cpu =
                Tensor::flash_attn_with(&part(0), &part(c), &part(2 * c), scale, false, 0, true).unwrap();
            let y_cpu = y_cpu.reshape([b, n, c]).unwrap();
            let g_cpu = y_cpu.backward_with(&rounded(&go_c, DType::F32)).unwrap();
            let (q, bias) = (leaf(&qkv_c, dev_nof16, DType::F32), leaf(&bias_c, dev_nof16, DType::F32));
            let y = try_vit_qkv_bias_flash_attn(&q, Some(&bias), heads, scale, win).unwrap().expect("!f16");
            let g = y.backward_with(&to_dev(&go_c, dev_nof16, DType::F32)).unwrap();
            assert_close(&y, &y_cpu, 1e-3, 1e-3, &format!("fwd {label} vs CPU"));
            check_grad(&g, &g_cpu, &q, &q_cpu, 1e-3, 1e-3, &format!("d_qkv {label} vs CPU"));
            check_grad(&g, &g_cpu, &bias, &b_cpu, 2e-3, 2e-3, &format!("d_bias {label} vs CPU"));
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn vit_qkv_bias_finite_differences_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let sc = 8.0f32.powf(-0.5);
    for (tag, shape, heads, win) in [
        ("fd global vec4", [1usize, 6, 48], 2usize, None),
        ("fd window vec4 reg=2", [1, 18, 48], 2, Some((4, 4, 2, 2, 2))),
        ("fd window odd reg=1", [1, 13, 36], 2, Some((2, 6, 2, 3, 1))),
    ] {
        let f32_on = |t: Tensor, s: f32| to_dev(&t.mul_scalar(s).unwrap(), dev, DType::F32);
        let (qkv, bias) = (f32_on(randn(&shape, 16301), 0.35), f32_on(randn(&[shape[2]], 16302), 0.3));
        let w = f32_on(randn(&[shape[0], shape[1], shape[2] / 3], 16303), 0.5);
        gpu_finite_diff_sampled(
            &[qkv, bias],
            |v| {
                let y = try_vit_qkv_bias_flash_attn(&v[0], Some(&v[1]), heads, sc, win).unwrap().unwrap();
                y.mul(&w).unwrap()
            },
            Some(48),
            5e-3,
            tag,
        );
    }

    let win = Some((8, 8, 4, 4, 4));
    let (qkv, bias) =
        (leaf(&randn(&[8, 68, 96], 16311), dev, DType::F32), leaf(&randn(&[96], 16312), dev, DType::F32));
    let go = to_dev(&randn(&[8, 68, 32], 16313), dev, DType::F32);

    // One split, one pack, and the finish of the split bias sum. Either gradient alone, and none, also work.
    let attn = |q: &Tensor, b: &Tensor| try_vit_qkv_bias_flash_attn(q, Some(b), 4, sc, win).unwrap().unwrap();
    let (y, fwd) = trace_ops(&ctx, || attn(&qkv, &bias));
    assert_eq!(op_names(&fwd)[0], "vit_qkv_split_bias");
    let (g, bwd) = trace_ops(&ctx, || y.backward_with(&go).unwrap());
    let names = op_names(&bwd);
    assert_eq!(names[names.len() - 2..], ["vit_qkv_pack_bias_bwd", "split_col_sum_finish"], "{names:?}");
    let (bits_q, bits_b) = (f32_bits(g.get(&qkv).unwrap()), f32_bits(g.get(&bias).unwrap()));
    for rep in 0..8 {
        let g2 = attn(&qkv, &bias).backward_with(&go).unwrap();
        assert_eq!(f32_bits(g2.get(&qkv).unwrap()), bits_q, "vit_qkv_bias d_qkv rep {rep}");
        assert_eq!(f32_bits(g2.get(&bias).unwrap()), bits_b, "vit_qkv_bias d_bias rep {rep}");
    }
    let (frozen_q, frozen_b) = (qkv.detach(), bias.detach());
    let g_q = attn(&qkv, &frozen_b).backward_with(&go).unwrap();
    assert!(g_q.get(&frozen_b).is_none());
    assert_eq!(f32_bits(g_q.get(&qkv).unwrap()), bits_q, "d_qkv with a frozen bias");
    let g_b = attn(&frozen_q, &bias).backward_with(&go).unwrap();
    assert!(g_b.get(&frozen_q).is_none());
    assert_eq!(f32_bits(g_b.get(&bias).unwrap()), bits_b, "d_bias with a frozen input");
    let y_ng = with_no_grad(|| attn(&qkv, &bias));
    assert_eq!(f32_bits(&y_ng), f32_bits(&y), "no_grad forward");

    // A NaN stays in its batch image, and reaches the bias gradient.
    let mut v = qkv.to_vec::<f32>().unwrap();
    v[3 * 68 * 96 + 50 * 96 + 7] = f32::NAN;
    let q_nan = to_dev(&Tensor::from_vec(v, [8, 68, 96]).unwrap(), dev, DType::F32).requires_grad_();
    let g_nan = attn(&q_nan, &bias).backward_with(&go).unwrap();
    let dq = g_nan.get(&q_nan).unwrap().to_vec::<f32>().unwrap();
    for (img, part) in dq.chunks(68 * 96).enumerate() {
        assert_eq!(part.iter().any(|x| x.is_nan()), img == 3, "image {img}");
    }
    assert!(g_nan.get(&bias).unwrap().to_vec::<f32>().unwrap().iter().any(|x| x.is_nan()));

    // Refused without computing anything: a bias of another shape or device, and no tokens.
    let short = zeros_on([95], DType::F32, dev);
    assert!(try_vit_qkv_bias_flash_attn(&qkv, Some(&short), 4, sc, win).unwrap().is_none());
    assert!(try_vit_qkv_bias_flash_attn(&qkv, Some(&randn(&[96], 1)), 4, sc, win).unwrap().is_none());
    let empty = zeros_on([0, 68, 96], DType::F32, dev);
    assert!(try_vit_qkv_bias_flash_attn(&empty, Some(&bias), 4, sc, win).unwrap().is_none());

    // The `F32` sum of an `F16` gradient may exceed the `F16` range: 1024 rows of up to 128 reach 131072.
    if ctx.caps().shader_f16 {
        let (q, b) =
            (zeros_on([1, 1024, 12], DType::F16, dev).requires_grad_(), zeros_on([12], DType::F32, dev));
        let b = b.requires_grad_();
        let y = try_vit_qkv_bias_flash_attn(&q, Some(&b), 1, 0.5, None).unwrap().unwrap();
        let g = y.backward_with(&full_on([1, 1024, 4], 128.0, DType::F16, dev)).unwrap();
        let db = g.get(&b).unwrap().to_vec::<f32>().unwrap();
        assert!(db[8..].iter().all(|v| (v - 131072.0).abs() < 1400.0), "dV column sums: {:?}", &db[8..]);
    }
    assert_registered(&ctx, "vit_qkv_bias");
}

/// Padded windows: the bias also reaches the masked rows, and neither they nor an `F32` gradient of an `F16` input
/// (which takes the backward's `F32` route) change what a separate add gives. The outputs agree to the bit, because
/// both round `qkv + bias` once, also where the attention itself runs in `F32` for want of `shader-f16`.
#[test]
fn vit_qkv_bias_key_mask_matches_a_separate_add() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some(tc) = TcDevs::new() else { return };
    if tc.ctx_tc.caps().max_storage_buffers < 8 {
        return;
    }
    let Some((dev_nof16, _ctx_nof16)) = private_no_f16_dev() else { return };
    let sc = 16.0f32.powf(-0.5);
    // `(windows, batch, tokens, heads, head_dim)`, below and above the 256 rows from which the bias sum splits.
    for (ci, &(num_win, b, n, heads, hd)) in
        [(4usize, 8usize, 20usize, 3usize, 64usize), (4, 24, 21, 3, 10)].iter().enumerate()
    {
        let (c3, seed) = (3 * heads * hd, 16500 + 10 * ci as u64);
        let mask: Vec<f32> =
            (0..num_win * n).map(|i| if (i / n) % 2 == 1 && i % n >= n / 2 { -1e9 } else { 0.0 }).collect();
        let mask = Tensor::from_vec(mask, [num_win, n]).unwrap();
        let qkv_c = randn(&[b, n, c3], seed).mul_scalar(0.4).unwrap();
        let bias_c = randn(&[c3], seed + 1).mul_scalar(0.3).unwrap();
        let go_c = randn(&[b, n, c3 / 3], seed + 2).mul_scalar(0.4).unwrap();
        let mut runs: Vec<_> = Vec::new();
        for (mode, dev, dt, _, _) in tc.parity_targets(1e-3, 3e-2) {
            runs.push((mode.to_string(), dev, dt, dt));
            runs.push((format!("{mode}, F32 gradient"), dev, dt, DType::F32));
        }
        runs.push(("F16 without shader-f16".into(), dev_nof16, DType::F16, DType::F16));
        for (mode, dev, dt, g_dt) in runs {
            let tol = if dt == DType::F16 { 3e-2 } else { 1e-3 };
            let (m, go) = (to_dev(&mask, dev, DType::F32), to_dev(&go_c, dev, g_dt));
            let attn = |q: &Tensor, b: &Tensor| {
                try_vit_qkv_bias_flash_attn_key_mask(q, Some(b), heads, &m, sc).unwrap()
            };
            for bias_dt in [DType::F32, DType::F16] {
                let what = format!("{num_win}x{b}x{n}x{c3} {mode} bias {bias_dt:?}");
                let (q, bias) = (leaf(&qkv_c, dev, dt), leaf(&bias_c, dev, bias_dt));
                if bias_dt == DType::F16 && (dev == dev_nof16 || !tc.has_f16()) {
                    assert!(attn(&q, &bias).is_none(), "{what}: no kernel can read the bias");
                    continue;
                }
                let (q_ref, b_ref) = (leaf(&qkv_c, dev, dt), leaf(&bias_c, dev, bias_dt));
                // In `F32`, rounded once: a device without `shader-f16` refuses to add `F16`.
                let sum = to_f32_t(&q_ref).add(&to_f32_t(&b_ref)).unwrap().to_dtype(dt).unwrap();
                let y_ref = try_vit_qkv_flash_attn_key_mask(&sum, heads, &m, sc).unwrap().unwrap();
                let g_ref = y_ref.backward_with(&go).unwrap();
                let y = attn(&q, &bias).expect("fused");
                let g = y.backward_with(&go).unwrap();
                assert_eq!(f32_bits(&to_f32_t(&y)), f32_bits(&to_f32_t(&y_ref)), "masked fwd {what}");
                assert_eq!(g.get(&bias).unwrap().dtype(), bias_dt, "{what}");
                check_grad(&g, &g_ref, &q, &q_ref, tol, tol, &format!("masked d_qkv {what}"));
                check_grad(&g, &g_ref, &bias, &b_ref, 2.0 * tol, 2.0 * tol, &format!("masked d_bias {what}"));

                // Either gradient alone.
                let bits = |t: &Tensor| f32_bits(&to_f32_t(t));
                let (frozen_q, frozen_b) = (q.detach(), bias.detach());
                let g_q = attn(&q, &frozen_b).unwrap().backward_with(&go).unwrap();
                assert!(g_q.get(&frozen_b).is_none());
                assert_eq!(bits(g_q.get(&q).unwrap()), bits(g.get(&q).unwrap()), "{what}: bias frozen");
                let g_b = attn(&frozen_q, &bias).unwrap().backward_with(&go).unwrap();
                assert!(g_b.get(&frozen_q).is_none());
                assert_eq!(bits(g_b.get(&bias).unwrap()), bits(g.get(&bias).unwrap()), "{what}: qkv frozen");
            }
        }
        let (q, m) = (leaf(&qkv_c, dev_nof16, DType::F32), to_dev(&mask, dev_nof16, DType::F32));
        let short = zeros_on([c3 - 1], DType::F32, dev_nof16);
        assert!(try_vit_qkv_bias_flash_attn_key_mask(&q, Some(&short), heads, &m, sc).unwrap().is_none());
    }
}

/// An `F32` gradient of an `F16` attention keeps its width up to the bias sum: `1e5` is infinite in `F16`, as is the
/// `d_qkv` it leads to, but the sum over the tokens is an `F32` number.
#[test]
fn vit_qkv_bias_sums_an_f32_gradient_beyond_the_f16_range() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some(tc) = TcDevs::new() else { return };
    if tc.ctx_tc.caps().max_storage_buffers < 8 {
        return;
    }
    let Some((dev_nof16, _ctx_nof16)) = private_no_f16_dev() else { return };
    let (b, heads, hd, big) = (4usize, 2usize, 16usize, 1e5f32);
    let c = heads * hd;
    let check = |what: &str, dev, n: usize, attn: &dyn Fn(&Tensor, &Tensor) -> Tensor| {
        let q = zeros_on([b, n, 3 * c], DType::F16, dev).requires_grad_();
        let bias = zeros_on([3 * c], DType::F32, dev).requires_grad_();
        let y = attn(&q, &bias);
        assert_eq!(y.dtype(), DType::F16, "{what}");
        let g = y.backward_with(&full_on([b, n, c], big, DType::F32, dev)).unwrap();
        // Zero `Q` and `K` attend evenly, so every value takes one token's share of the gradient.
        let db = g.get(&bias).unwrap().to_vec::<f32>().unwrap();
        let want = (b * n) as f32 * big;
        assert!(db[2 * c..].iter().all(|v| (v - want).abs() <= 1e-3 * want), "{what}: {:?}", &db[2 * c..]);
        assert!(db[..2 * c].iter().all(|v| *v == 0.0), "{what}: {:?}", &db[..2 * c]);
        let dq = to_f32_t(g.get(&q).unwrap()).to_vec::<f32>().unwrap();
        assert!(dq.chunks(3 * c).all(|r| r[2 * c..].iter().all(|v| *v == f32::INFINITY)), "{what}: d_qkv");
    };
    for (mode, dev, dt, _, _) in tc.parity_targets(1e-3, 3e-2) {
        if dt == DType::F16 {
            for win in [None, Some((8, 8, 4, 4, 0))] {
                check(&format!("{mode} window {win:?}"), dev, 64, &|q, bias| {
                    try_vit_qkv_bias_flash_attn(q, Some(bias), heads, 0.25, win).unwrap().unwrap()
                });
            }
        }
    }
    let masked_devs = tc.parity_targets(1e-3, 3e-2).into_iter().filter(|t| t.2 == DType::F16);
    for (mode, dev) in
        masked_devs.map(|t| (t.0.to_string(), t.1)).chain([("no shader-f16".into(), dev_nof16)])
    {
        let mask = zeros_on([2, 20], DType::F32, dev);
        check(&format!("{mode} masked"), dev, 20, &|q, bias| {
            try_vit_qkv_bias_flash_attn_key_mask(q, Some(bias), heads, &mask, 0.25).unwrap().unwrap()
        });
    }
}
