//! GEMM tests: every transpose combination, odd sizes, batches, bias + activation, f16.

use super::{Rng, close, draw, empty, f16_dtypes, gpu, tensor, upload_tensor, zeros};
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
    let cfgs = [TC::SMALL, TC::SMALL_16K, TC::MEDIUM, TC::LARGE, TC::LARGE_BK16, TC::ROWS32, TC::ROWS16];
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
    assert!([TC::LARGE_BK16, TC::LARGE, TC::MEDIUM, TC::SMALL, TC::SMALL_16K].iter().all(TC::valid));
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
