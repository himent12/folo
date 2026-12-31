//! GEMM tests: every transpose combination, odd sizes, batches, bias + activation, f16.

use super::{
    Rng, assert_close, close, draw, empty, f16_dtypes, gpu, private_gpu, sg_guard, tensor, trace_names,
    upload_tensor, zeros,
};
use crate::kernels::gemm::{self, BatchStrides, GemmBias, GemmDesc, TileConfig as TC};
use crate::{DType, UnaryOp};

pub(super) const TRANS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

pub(super) fn operand_len(s: &BatchStrides, b: (usize, usize), rows: usize, cols: usize, ld: usize) -> usize {
    s.offset + s.outer * (b.0 - 1) + s.inner * (b.1 - 1) + (rows - 1) * ld + cols
}

pub(super) fn strided_desc(dtype: DType) -> GemmDesc {
    GemmDesc {
        dtype,
        batch: (2, 3),
        a: BatchStrides { offset: 4, outer: 0, inner: 24 * 20 },
        ldb: 44,
        b: BatchStrides { offset: 0, outer: 3 * 20 * 44, inner: 20 * 44 },
        c: BatchStrides { offset: 8, outer: 3 * 24 * 40, inner: 24 * 40 },
        ..GemmDesc::new(24, 40, 20, false, false, 2)
    }
}

pub(super) fn gemm_inputs(d: &GemmDesc, bias_dt: DType, rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (ar, ac) = if d.trans_a { (d.k, d.m) } else { (d.m, d.k) };
    let (br, bc) = if d.trans_b { (d.n, d.k) } else { (d.k, d.n) };
    let batches = d.batch.0 * d.batch.1;
    let blen = match d.bias {
        GemmBias::None => 1,
        GemmBias::Row => d.bias_strides.offset + d.m * batches,
        GemmBias::Col => d.bias_strides.offset + d.n * batches,
    };
    let a = draw(rng, operand_len(&d.a, d.batch, ar, ac, d.lda), 1.0, d.dtype);
    let b = draw(rng, operand_len(&d.b, d.batch, br, bc, d.ldb), 1.0, d.dtype);
    (a, b, draw(rng, blen, 1.0, bias_dt))
}

pub(crate) fn cpu_gemm(d: &GemmDesc, a: &[f32], b: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let mut c = vec![0f32; operand_len(&d.c, d.batch, d.m, d.n, d.ldc)];
    for b1 in 0..d.batch.0 {
        for b2 in 0..d.batch.1 {
            let oa = d.a.offset + b1 * d.a.outer + b2 * d.a.inner;
            let ob = d.b.offset + b1 * d.b.outer + b2 * d.b.inner;
            let oc = d.c.offset + b1 * d.c.outer + b2 * d.c.inner;
            let obias = d.bias_strides.offset + b1 * d.bias_strides.outer + b2 * d.bias_strides.inner;
            for i in 0..d.m {
                for j in 0..d.n {
                    let mut s = 0f64;
                    for k in 0..d.k {
                        let av = if d.trans_a { a[oa + k * d.lda + i] } else { a[oa + i * d.lda + k] };
                        let bv = if d.trans_b { b[ob + j * d.ldb + k] } else { b[ob + k * d.ldb + j] };
                        s += av as f64 * bv as f64;
                    }
                    let mut v = s as f32 * d.alpha;
                    match d.bias {
                        GemmBias::Row => v += bias.unwrap()[obias + i],
                        GemmBias::Col => v += bias.unwrap()[obias + j],
                        GemmBias::None => {}
                    }
                    c[oc + i * d.ldc + j] = d.act.apply(v);
                }
            }
        }
    }
    c
}

fn run(d: &GemmDesc, cfg: Option<TC>, seed: u64) {
    let ctx = gpu!();
    if d.dtype == DType::F16 && !ctx.caps().shader_f16 {
        return;
    }
    let (a, b, bias) = gemm_inputs(d, d.dtype, &mut Rng::new(seed));
    let want = cpu_gemm(d, &a, &b, Some(&bias));
    let (ga, gb) = (upload_tensor(&ctx, &a, d.dtype), upload_tensor(&ctx, &b, d.dtype));
    let (gbias, gc) = (upload_tensor(&ctx, &bias, d.dtype), zeros(&ctx, want.len(), d.dtype));
    let bp = (d.bias != GemmBias::None).then(|| gbias.raw());
    match cfg {
        Some(cfg) => gemm::gemm_with_config(&ctx, d, ga.raw(), gb.raw(), bp, gc.raw(), cfg).unwrap(),
        None => gemm::gemm(&ctx, d, ga.raw(), gb.raw(), bp, gc.raw()).unwrap(),
    }
    let (atol, rtol) = if d.dtype == DType::F16 { (2e-3, 2e-3) } else { (2e-5 * (d.k as f32).sqrt(), 1e-5) };
    close(&gc.to_vec().unwrap(), &want, atol, rtol);
}

#[test]
fn gemm_all_transposes_odd_sizes() {
    let cfgs = [
        TC::SMALL,
        TC::SMALL_16K,
        TC::MEDIUM,
        TC::LARGE,
        TC::TALL_16K,
        TC::SMALL_8X8,
        TC::ROWS32,
        TC::HALF,
        TC::ROWS16,
        TC::DEEP,
    ];
    let shapes = [(1, 1, 1), (3, 5, 7), (67, 45, 33), (130, 129, 17), (64, 64, 64), (128, 256, 48)];
    for (seed, (m, n, k)) in shapes.into_iter().enumerate() {
        for (ta, tb) in TRANS {
            cfgs.into_iter().for_each(|cfg| run(&GemmDesc::new(m, n, k, ta, tb, 1), Some(cfg), seed as u64));
        }
    }
    for (ta, tb) in TRANS {
        for (seed, (m, n, k)) in [(101u64, (67, 64, 32)), (102, (64, 67, 32)), (103, (64, 64, 35))] {
            run(&GemmDesc::new(m, n, k, ta, tb, 1), Some(TC::SMALL), seed);
        }
    }
}

#[test]
fn gemm_vec4_aligned_with_ragged_tiles() {
    for (ta, tb) in TRANS {
        for (n, cfg, seed) in [(68, TC::LARGE, 7), (68, TC::SMALL, 8), (260, TC::MEDIUM, 9)] {
            run(&GemmDesc::new(132, n, 52, ta, tb, 1), Some(cfg), seed);
        }
        // Sides that are no powers of two.
        for (bm, bn, bk, tm, tn) in [(24, 16, 12, 4, 4), (40, 32, 20, 8, 4), (28, 16, 28, 4, 4)] {
            run(&GemmDesc::new(132, 68, 52, ta, tb, 1), Some(TC { bm, bn, bk, tm, tn }), 10);
            run(&GemmDesc::new(67, 45, 33, ta, tb, 1), Some(TC { bm, bn, bk, tm, tn }), 11);
        }
    }
}

#[test]
fn gemm_batched_and_strided() {
    run(&GemmDesc::new(33, 20, 12, false, false, 3), None, 11);
    run(&GemmDesc::new(32, 64, 16, true, true, 5), None, 12);
    let mut d = strided_desc(DType::F32);
    run(&d, None, 13);
    d.a.offset = 3;
    run(&d, Some(TC::LARGE), 14);
}

#[test]
fn gemm_bias_activation_alpha() {
    let base = GemmDesc { alpha: 0.5, ..GemmDesc::new(70, 50, 30, false, false, 1) };
    run(&GemmDesc { bias: GemmBias::Row, act: UnaryOp::Silu, ..base.clone() }, None, 21);
    run(&GemmDesc { bias: GemmBias::Col, act: UnaryOp::Relu, ..base }, Some(TC::LARGE), 22);
    let bias_strides = BatchStrides { offset: 0, outer: 64, inner: 0 };
    let base2 = GemmDesc::new(64, 64, 32, false, true, 2);
    run(&GemmDesc { bias: GemmBias::Col, bias_strides, act: UnaryOp::LeakyRelu(0.1), ..base2 }, None, 23);
}

#[test]
fn gemm_f16() {
    for (ta, tb) in [(false, false), (true, true)] {
        run(&GemmDesc { dtype: DType::F16, ..GemmDesc::new(96, 72, 40, ta, tb, 2) }, None, 31);
        let b = GemmDesc::new(37, 29, 19, ta, tb, 1);
        let d = GemmDesc { dtype: DType::F16, bias: GemmBias::Row, act: UnaryOp::Sigmoid, ..b };
        run(&d, Some(TC::LARGE), 32);
    }
}

#[test]
fn matmul_tensor_api() {
    let (ctx, mut rng) = (gpu!(), Rng::new(41));
    let (a, b) = (rng.vec(30, -1.0, 1.0), rng.vec(40, -1.0, 1.0));
    let (ga, gb) = (tensor(&ctx, &a, &[2, 3, 5]), tensor(&ctx, &b, &[2, 5, 4]));
    let got = ga.matmul(&gb).unwrap();
    assert_eq!(got.shape(), &[2, 3, 4]);
    let want = cpu_gemm(&GemmDesc::new(3, 4, 5, false, false, 2), &a, &b, None);
    close(&got.to_vec().unwrap(), &want, 1e-5, 1e-5);
    let (gw, gbt) = (tensor(&ctx, &b[..20], &[5, 4]), tensor(&ctx, &b[..20], &[4, 5]));
    let outs = [(false, ga.matmul(&gw).unwrap()), (true, ga.matmul_t(&gbt, false, true).unwrap())];
    for (tb, got) in outs {
        let d = GemmDesc { b: BatchStrides::default(), ..GemmDesc::new(3, 4, 5, false, tb, 2) };
        close(&got.to_vec().unwrap(), &cpu_gemm(&d, &a, &b[..20], None), 1e-5, 1e-5);
    }
    assert!(ga.matmul(&ga).is_err());
}

#[test]
fn gemm_rejects_bad_configs_and_sizes() {
    let ctx = gpu!();
    let (buf, d) = (zeros(&ctx, 4096, DType::F32), GemmDesc::new(36, 36, 16, false, false, 1));
    let bads =
        [(36, 144, 16, 8, 4), (64, 64, 16, 0, 4), (0, 64, 16, 4, 4), (64, 64, 6, 4, 4), (4096, 64, 16, 4, 4)];
    for (bm, bn, bk, tm, tn) in bads {
        let cfg = TC { bm, bn, bk, tm, tn };
        assert!(!cfg.valid());
        assert!(gemm::gemm_with_config(&ctx, &d, buf.raw(), buf.raw(), None, buf.raw(), cfg).is_err());
    }
    assert!([TC::LARGE, TC::MEDIUM, TC::SMALL, TC::SMALL_8X8, TC::SMALL_16K].iter().all(TC::valid));
    for (m, n, k) in [(1usize << 40, 1 << 40, 1 << 40), (usize::MAX, 1, 1), (128, 128, 128)] {
        let d = GemmDesc::new(m, n, k, false, false, 1);
        assert!(gemm::gemm(&ctx, &d, buf.raw(), buf.raw(), None, buf.raw()).is_err());
    }
}

#[test]
fn gemm_k_zero_skips_loads_and_applies_epilogue() {
    let (ctx, mut rng) = (gpu!(), Rng::new(71));
    for &dt in f16_dtypes(&ctx) {
        for (m, n, cfg) in [(64, 64, Some(TC::SMALL)), (13, 17, None)] {
            let bias = draw(&mut rng, m, 1.0, dt);
            let b0 = GemmDesc::new(m, n, 0, false, false, 2);
            let d = GemmDesc { dtype: dt, bias: GemmBias::Row, act: UnaryOp::Silu, ..b0 };
            let (gb, gc, dm) = (upload_tensor(&ctx, &bias, dt), empty(&ctx, 2 * m * n, dt), ctx.dummy());
            match cfg {
                Some(cfg) => gemm::gemm_with_config(&ctx, &d, dm, dm, Some(gb.raw()), gc.raw(), cfg).unwrap(),
                None => gemm::gemm(&ctx, &d, dm, dm, Some(gb.raw()), gc.raw()).unwrap(),
            }
            let row: Vec<f32> = bias.iter().flat_map(|&v| std::iter::repeat_n(d.act.apply(v), n)).collect();
            let want = [row.as_slice(), row.as_slice()].concat();
            let (atol, rtol) = if dt == DType::F16 { (2e-3, 2e-3) } else { (1e-5, 1e-5) };
            close(&gc.to_vec().unwrap(), &want, atol, rtol);
        }
    }
}

/// Checks a GEMM against the f64 CPU reference with a NaN-poisoned output buffer (verifying untouched
/// slack/padding stays NaN and every active element is overwritten accurately).
fn run_poisoned(
    ctx: &crate::GpuContext,
    d: &GemmDesc,
    out: DType,
    seed: u64,
    dispatch: impl FnOnce(&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer),
) {
    let (a, b, bias) = gemm_inputs(d, out, &mut Rng::new(seed));
    let want_raw = cpu_gemm(d, &a, &b, Some(&bias));
    let mut touched = vec![false; want_raw.len()];
    for b1 in 0..d.batch.0 {
        for b2 in 0..d.batch.1 {
            let oc = d.c.offset + b1 * d.c.outer + b2 * d.c.inner;
            (0..d.m).for_each(|i| touched[oc + i * d.ldc..oc + i * d.ldc + d.n].fill(true));
        }
    }
    let poison = vec![f32::NAN; want_raw.len()];
    let (ga, gb) = (upload_tensor(ctx, &a, d.dtype), upload_tensor(ctx, &b, d.dtype));
    let (gbias, gc) = (upload_tensor(ctx, &bias, out), upload_tensor(ctx, &poison, out));
    let bp = (d.bias != GemmBias::None).then(|| gbias.raw());
    dispatch(ga.raw(), gb.raw(), bp, gc.raw());
    let got = gc.to_vec().unwrap();
    let want: Vec<f32> = want_raw.iter().zip(&touched).map(|(&w, &t)| if t { w } else { f32::NAN }).collect();
    let (atol, rtol) = if out == DType::F16 {
        (3e-3 + 2e-4 * (d.k as f32).sqrt(), 3e-3)
    } else if d.dtype == DType::F16 {
        (2e-4 * (d.k as f32).sqrt(), 2e-3)
    } else {
        (2e-5 * (d.k as f32).sqrt(), 1e-5)
    };
    assert_close(&got, &want, atol, rtol, &format!("{d:?} out={out:?}"));
}

#[test]
fn gemm_thin_subgroups_and_portable_parity() {
    let ctx = gpu!();
    let shapes = [
        (1, 1, 64),
        (1, 3, 65),
        (1, 256, 256),
        (1, 1536, 256),
        (2, 5, 96),
        (3, 17, 129),
        (4, 64, 680),
        (5, 33, 64),
        (6, 48, 128),
        (7, 19, 128),
        (8, 256, 256),
        // Below MIN_THIN_K falls back cleanly to compact GEMM.
        (1, 64, 63),
    ];
    let epilogues = [
        (1.0, GemmBias::None, UnaryOp::Identity),
        (0.75, GemmBias::Col, UnaryOp::Silu),
        (-1.25, GemmBias::Row, UnaryOp::Gelu),
        (0.0, GemmBias::Col, UnaryOp::Relu),
    ];
    for portable in [false, true] {
        let _sg = sg_guard(portable);
        for &dt in f16_dtypes(&ctx) {
            let outs: &[DType] = if dt == DType::F16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
            for &out in outs {
                for (i, &(m, n, k)) in shapes.iter().enumerate() {
                    let (alpha, bias, act) = epilogues[i % epilogues.len()];
                    let d =
                        GemmDesc { dtype: dt, alpha, bias, act, ..GemmDesc::new(m, n, k, false, true, 1) };
                    let expect_thin = m <= gemm::thin::MAX_THIN_M && k >= gemm::thin::MIN_THIN_K;
                    assert_eq!(gemm::thin::thin_eligible(&ctx, &d, out, false), expect_thin);
                    if out != dt && !expect_thin {
                        // Verify `try_encode_thin` declines cleanly below `MIN_THIN_K` for F16->F32 too.
                        let dm = ctx.dummy();
                        assert!(!gemm::thin::try_encode_thin(&ctx, &d, out, dm, dm, dm, dm, false).unwrap());
                        continue;
                    }
                    run_poisoned(&ctx, &d, out, 200 + i as u64, |a, b, bp, c| {
                        if out == dt {
                            gemm::gemm(&ctx, &d, a, b, bp, c).unwrap();
                        } else {
                            let ran = gemm::thin::try_encode_thin(
                                &ctx,
                                &d,
                                out,
                                a,
                                b,
                                bp.unwrap_or(ctx.dummy()),
                                c,
                                false,
                            )
                            .unwrap();
                            assert!(ran);
                        }
                    });
                }
            }
        }
        // Batched & strided thin-M (non-zero offsets, padded lda/ldb/ldc, batched bias strides, scalar & vec4).
        for &(a_off, b_off, ldc, k) in &[(4, 8, 20, 128), (3, 5, 19, 67)] {
            let d = GemmDesc {
                batch: (2, 3),
                lda: k + 4,
                ldb: k + 8,
                ldc,
                a: BatchStrides { offset: a_off, outer: 3 * 3 * (k + 4), inner: 3 * (k + 4) },
                b: BatchStrides { offset: b_off, outer: 3 * 17 * (k + 8), inner: 17 * (k + 8) },
                c: BatchStrides { offset: 5, outer: 3 * 3 * ldc, inner: 3 * ldc },
                bias: GemmBias::Col,
                bias_strides: BatchStrides { offset: 2, outer: 3 * 17, inner: 17 },
                alpha: 0.5,
                act: UnaryOp::Silu,
                ..GemmDesc::new(3, 17, k, false, true, 2)
            };
            assert!(gemm::thin::thin_eligible(&ctx, &d, DType::F32, false));
            run_poisoned(&ctx, &d, DType::F32, 260 + k as u64, |a, b, bp, c| {
                gemm::gemm(&ctx, &d, a, b, bp, c).unwrap();
            });
        }
    }
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}

#[test]
fn gemm_thin_nan_inf_propagation() {
    let ctx = gpu!();
    for portable in [false, true] {
        let _sg = sg_guard(portable);
        let d = GemmDesc::new(3, 5, 68, false, true, 1);
        let mut a = vec![0.25f32; d.m * d.k];
        let mut b = vec![0.5f32; d.n * d.k];
        a[10] = f32::NAN; // row 0 -> NaN across all cols
        a[d.k + 2] = f32::INFINITY; // row 1 -> +Inf (or -Inf if b negative)
        b[3 * d.k + 2] = -2.0; // col 3, row 1 -> -Inf
        b[4 * d.k + 2] = 0.0; // col 4, row 1 -> Inf * 0 = NaN
        let (ga, gb, gc) = (
            upload_tensor(&ctx, &a, DType::F32),
            upload_tensor(&ctx, &b, DType::F32),
            upload_tensor(&ctx, &vec![f32::NAN; d.m * d.n], DType::F32),
        );
        gemm::gemm(&ctx, &d, ga.raw(), gb.raw(), None, gc.raw()).unwrap();
        let got = gc.to_vec().unwrap();
        for (col, &val) in got.iter().enumerate().take(d.n) {
            assert!(val.is_nan(), "portable={portable} row 0 col {col}: {val}");
        }
        assert_eq!(got[d.n], f32::INFINITY);
        assert_eq!(got[d.n + 3], f32::NEG_INFINITY);
        assert!(got[d.n + 4].is_nan());
        for (col, &val) in got[2 * d.n..3 * d.n].iter().enumerate() {
            assert!(val.is_finite(), "row 2 col {col}: {val}");
        }
    }
}

#[test]
fn gemm_plain_split_k_parity_and_edges() {
    let ctx = gpu!();
    // Shapes that trigger plain Split-K (dense C, total_elems >= 4096, low occupancy, long K).
    let cases = [
        (64, 64, 680, false, true, 1, 1.0, GemmBias::Col, UnaryOp::Identity),
        (64, 67, 683, false, false, 1, 0.5, GemmBias::Row, UnaryOp::Silu),
        (128, 64, 1024, true, false, 1, -0.75, GemmBias::Col, UnaryOp::Gelu),
        (32, 64, 512, false, true, 2, 1.25, GemmBias::Col, UnaryOp::Relu),
        (64, 64, 680, true, true, 1, 0.5, GemmBias::None, UnaryOp::Identity),
    ];
    for &dt in f16_dtypes(&ctx) {
        for (i, &(m, n, k, ta, tb, batch, alpha, bias, act)) in cases.iter().enumerate() {
            let bias_strides = if batch > 1 && bias == GemmBias::Col {
                BatchStrides { offset: 3, outer: n, inner: 0 }
            } else {
                BatchStrides::default()
            };
            let d = GemmDesc {
                dtype: dt,
                alpha,
                bias,
                bias_strides,
                act,
                ..GemmDesc::new(m, n, k, ta, tb, batch)
            };
            let cfg = gemm::pick_config(&ctx, &d);
            let (splits, _) = gemm::split::plan(&d, (cfg.bm, cfg.bn, cfg.bk), false);
            assert!(splits > 1, "expected split-K for {d:?} with {cfg:?}");
            run_poisoned(&ctx, &d, dt, 300 + i as u64, |a, b, bp, c| {
                gemm::gemm(&ctx, &d, a, b, bp, c).unwrap();
            });
        }
    }
    // Non-dense C (non-zero offset or padded ldc) must cleanly skip Split-K and remain exact.
    let strided_c = GemmDesc {
        ldc: 72,
        c: BatchStrides { offset: 4, outer: 64 * 72, inner: 0 },
        ..GemmDesc::new(64, 64, 680, false, true, 1)
    };
    assert_eq!(gemm::split::plan(&strided_c, (32, 32, 16), false).0, 1);
    run_poisoned(&ctx, &strided_c, DType::F32, 340, |a, b, bp, c| {
        gemm::gemm(&ctx, &strided_c, a, b, bp, c).unwrap();
    });
    // Split-K with NaN and +/-Inf propagation across chunks.
    let d_nf = GemmDesc::new(64, 64, 680, false, true, 1);
    let mut a = vec![0.1f32; d_nf.m * d_nf.k];
    let mut b = vec![0.2f32; d_nf.n * d_nf.k];
    a[500] = f32::NAN; // late K chunk
    a[d_nf.k + 10] = f32::INFINITY; // early K chunk
    b[2 * d_nf.k + 10] = -1.0;
    let (ga, gb, gc) = (
        upload_tensor(&ctx, &a, DType::F32),
        upload_tensor(&ctx, &b, DType::F32),
        upload_tensor(&ctx, &vec![f32::NAN; d_nf.m * d_nf.n], DType::F32),
    );
    gemm::gemm(&ctx, &d_nf, ga.raw(), gb.raw(), None, gc.raw()).unwrap();
    let got = gc.to_vec().unwrap();
    assert!(got[0].is_nan());
    assert_eq!(got[d_nf.n], f32::INFINITY);
    assert_eq!(got[d_nf.n + 2], f32::NEG_INFINITY);
    assert!(got[2 * d_nf.n].is_finite());
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}

#[test]
fn compact_gemm_configs_valid_and_pick_bounds() {
    let ctx = gpu!();
    for cfg in [
        TC::COMPACT_32X64,
        TC::COMPACT_32X32,
        TC::COMPACT_32X16,
        TC::COMPACT_16X32_BK32,
        TC::COMPACT_16X32,
        TC::WIDE_16K,
        TC::TALL_16K,
    ] {
        assert!(cfg.valid(), "{cfg:?}");
        assert!(cfg.workgroup_bytes() <= 16_384, "{cfg:?} must fit 16 KiB WebGPU limit");
    }
    // Wide N with small M must never exceed 65535 workgroups on X (even on 16/32 KiB devices via WIDE_16K).
    let wide = GemmDesc::new(8, 3_000_000, 64, false, false, 1);
    let cfg_w = gemm::pick_config(&ctx, &wide);
    assert!(wide.n.div_ceil(cfg_w.bn as usize) <= 65_535, "{cfg_w:?}");
    let wide32 = GemmDesc::new(24, 5_000_000, 64, false, false, 1);
    let cfg_w32 = gemm::pick_config(&ctx, &wide32);
    assert!(wide32.n.div_ceil(cfg_w32.bn as usize) <= 65_535, "{cfg_w32:?}");
    // Small spatial conv plane picks compact tiles, while huge M respects MAX_WG.
    let p5 = GemmDesc::new(256, 4, 2304, false, false, 1);
    assert_eq!(gemm::pick_config_conv(&ctx, &p5), TC::COMPACT_32X16);
    let p4 = GemmDesc::new(128, 16, 1152, false, false, 1);
    assert_eq!(gemm::pick_config_conv(&ctx, &p4), TC::COMPACT_32X16);
    let huge_m = GemmDesc::new(3_000_000, 16, 64, false, false, 1);
    assert!(huge_m.m.div_ceil(gemm::pick_config_conv(&ctx, &huge_m).bm as usize) <= 65_535);
}

#[test]
fn gemm_dispatch_routing_traces_thin_and_split_k() {
    let ctx = private_gpu!();
    // Thin-M (M = 1, 6, 8; K >= 64; trans_b) routes to `gemm_thin`.
    for &(m, n, k) in &[(1, 256, 256), (6, 48, 128), (8, 256, 256)] {
        let d = GemmDesc::new(m, n, k, false, true, 1);
        let (a, b, c) =
            (zeros(&ctx, m * k, DType::F32), zeros(&ctx, n * k, DType::F32), zeros(&ctx, m * n, DType::F32));
        let ops = trace_names(&ctx, || gemm::gemm(&ctx, &d, a.raw(), b.raw(), None, c.raw()).unwrap());
        assert_eq!(ops, ["gemm_thin"], "expected gemm_thin for {m}x{n}x{k}, got {ops:?}");
    }
    // Below MIN_THIN_K falls back cleanly to regular `gemm`.
    let d_short = GemmDesc::new(1, 64, 63, false, true, 1);
    let (a, b, c) =
        (zeros(&ctx, 63, DType::F32), zeros(&ctx, 64 * 63, DType::F32), zeros(&ctx, 64, DType::F32));
    let ops = trace_names(&ctx, || gemm::gemm(&ctx, &d_short, a.raw(), b.raw(), None, c.raw()).unwrap());
    assert_eq!(ops, ["gemm"], "expected regular gemm for K=63, got {ops:?}");
    // Long-K low-occupancy dense GEMM routes to regular `gemm` + `gemm_split_finish`.
    let d_split = GemmDesc::new(64, 64, 680, false, true, 1);
    let (a, b, c) = (
        zeros(&ctx, 64 * 680, DType::F32),
        zeros(&ctx, 64 * 680, DType::F32),
        zeros(&ctx, 64 * 64, DType::F32),
    );
    let ops = trace_names(&ctx, || gemm::gemm(&ctx, &d_split, a.raw(), b.raw(), None, c.raw()).unwrap());
    assert_eq!(ops, ["gemm", "gemm_split_finish"], "expected split-K for 64x64x680, got {ops:?}");
}
