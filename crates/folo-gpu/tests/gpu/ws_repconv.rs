//! GPU integration tests for fused `WsQARepConv3x3::effective_weight` folding (`try_ws_repconv_fold` / `ws_repconv_fold`):
//! - Forward & backward parity vs unfused `pad + add + eye` across F32, F16, `has_gamma_id` true/false,
//!   shapes `{1, 7, 16, 64, 256, 512}`, non-contiguous / offset views, AMP mixed-dtype upstream grads, and `!shader_f16`
//! - Zero-copy `dw3x3`, partial `requires_grad`, zero-dim, `poison_uninit`, `NaN`/`Inf` & `F16` overflow clamping
//! - Finite-difference gradient checks on GPU (`has_gamma_id` true & false)
//! - `ForwardPlans` bit-exact replay, single-dispatch fwd & bwd collapse, `GradScaler`, zero tape VRAM growth, and precompile registry.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_no_grad};
use folo_gpu::{ForwardPlans, try_ws_repconv_fold, ws_repconv_fold};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, assert_registered, f16_bits, f32_bits,
    f32s, gpu_finite_diff_check, leaf, leaf_opt, private_dev, private_no_f16_dev, quant_f16, to_dev,
    trace_ops,
};

fn ref_ws_repconv_fold(
    w3x3: &Tensor,
    w1x3: &Tensor,
    w3x1: &Tensor,
    w1x1: &Tensor,
    gamma_id: Option<&Tensor>,
) -> Tensor {
    let mut w = w3x3.clone();
    w = w.add(&w1x3.pad(&[(1, 1), (0, 0)], 0.0).unwrap()).unwrap();
    w = w.add(&w3x1.pad(&[(0, 0), (1, 1)], 0.0).unwrap()).unwrap();
    w = w.add(&w1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
    if let Some(g) = gamma_id {
        let c = w3x3.dims()[0];
        let eye = with_no_grad(|| Tensor::eye(c).to_device(g.device()).unwrap().to_dtype(g.dtype()).unwrap());
        let id_1x1 = g.reshape([c, 1]).unwrap().mul(&eye).unwrap().reshape([c, c, 1, 1]).unwrap();
        w = w.add(&id_1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
    }
    w
}

struct Branches {
    w3x3: Tensor,
    w1x3: Tensor,
    w3x1: Tensor,
    w1x1: Tensor,
    gamma_id: Option<Tensor>,
}

fn rand_branches(seed: u64, co: usize, ci: usize, has_gid: bool) -> Branches {
    let mut rng = Rng::seed(seed);
    Branches {
        w3x3: Tensor::randn([co, ci, 3, 3], 0.0, 0.5, &mut rng),
        w1x3: Tensor::randn([co, ci, 1, 3], 0.0, 0.5, &mut rng),
        w3x1: Tensor::randn([co, ci, 3, 1], 0.0, 0.5, &mut rng),
        w1x1: Tensor::randn([co, ci, 1, 1], 0.0, 0.5, &mut rng),
        gamma_id: has_gid.then(|| Tensor::randn([co], 1.0, 0.4, &mut rng)),
    }
}

#[test]
fn ws_repconv_parity_f32_f16_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // 1. F32 & F16 parity across small, odd, non-square, and large channel shapes (up to 512x512).
    let cases = [
        (1usize, 1usize, true),
        (1, 1, false),
        (1, 16, false),
        (7, 13, false),
        (16, 16, true),
        (16, 16, false),
        (64, 64, true),
        (64, 256, false),
        (256, 256, true),
        (512, 512, true),
    ];
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dts {
        for (i, &(co, ci, has_gid)) in cases.iter().enumerate() {
            let br = rand_branches(1000 + i as u64, co, ci, has_gid);
            let mut rng = Rng::seed(2000 + i as u64);
            let upstream = Tensor::randn([co, ci, 3, 3], 0.0, 0.7, &mut rng);

            // Reference in F32 on CPU (with F16-quantised inputs when dt == F16 so F32 accumulation is exact).
            let q = |t: &Tensor| if dt == DType::F16 { quant_f16(t) } else { t.detach() };
            let r33 = q(&br.w3x3).requires_grad_();
            let r13 = q(&br.w1x3).requires_grad_();
            let r31 = q(&br.w3x1).requires_grad_();
            let r11 = q(&br.w1x1).requires_grad_();
            let rg = br.gamma_id.as_ref().map(|g| q(g).requires_grad_());
            let w_ref = ref_ws_repconv_fold(&r33, &r13, &r31, &r11, rg.as_ref());
            let up_ref = q(&upstream);
            let g_ref = w_ref.backward_with(&up_ref).unwrap();

            // Fused GPU
            let g33 = leaf(&br.w3x3, dev, dt);
            let g13 = leaf(&br.w1x3, dev, dt);
            let g31 = leaf(&br.w3x1, dev, dt);
            let g11 = leaf(&br.w1x1, dev, dt);
            let gg = leaf_opt(br.gamma_id.as_ref(), dev, dt);
            let w_gpu = ws_repconv_fold(&g33, &g13, &g31, &g11, gg.as_ref()).unwrap();
            assert_eq!(w_gpu.dtype(), dt);
            assert_eq!(w_gpu.dims(), &[co, ci, 3, 3]);

            let up_gpu = to_dev(&upstream, dev, dt);
            let g_gpu = w_gpu.backward_with(&up_gpu).unwrap();

            let lbl = format!("ws_repconv {dt} {co}x{ci} gid={has_gid}");
            if dt == DType::F32 {
                // Bit-exact forward & backward in F32!
                assert_eq!(f32_bits(&w_gpu), f32_bits(&w_ref), "{lbl} fwd bits");
                for (name, gt, rt) in [
                    ("dw3x3", g_gpu.get(&g33).unwrap(), g_ref.get(&r33).unwrap()),
                    ("dw1x3", g_gpu.get(&g13).unwrap(), g_ref.get(&r13).unwrap()),
                    ("dw3x1", g_gpu.get(&g31).unwrap(), g_ref.get(&r31).unwrap()),
                    ("dw1x1", g_gpu.get(&g11).unwrap(), g_ref.get(&r11).unwrap()),
                ] {
                    assert_eq!(gt.dtype(), DType::F32);
                    assert_eq!(f32_bits(gt), f32_bits(rt), "{lbl} {name} bits");
                }
                if let (Some(g_leaf), Some(r_leaf)) = (&gg, &rg) {
                    assert_eq!(
                        f32_bits(g_gpu.get(g_leaf).unwrap()),
                        f32_bits(g_ref.get(r_leaf).unwrap()),
                        "{lbl} dgamma_id bits"
                    );
                }
            } else {
                // F16: single F32->F16 rounding matches quantized CPU F32 reference to 1 ULP; backward is bit-exact!
                let w_ref_f16 = w_ref.to_dtype(DType::F16).unwrap();
                assert_eq!(f16_bits(&w_gpu), f16_bits(&w_ref_f16), "{lbl} fwd f16 bits");
                for (name, gt, rt) in [
                    ("dw3x3", g_gpu.get(&g33).unwrap(), g_ref.get(&r33).unwrap()),
                    ("dw1x3", g_gpu.get(&g13).unwrap(), g_ref.get(&r13).unwrap()),
                    ("dw3x1", g_gpu.get(&g31).unwrap(), g_ref.get(&r31).unwrap()),
                    ("dw1x1", g_gpu.get(&g11).unwrap(), g_ref.get(&r11).unwrap()),
                ] {
                    assert_eq!(gt.dtype(), DType::F16);
                    assert_eq!(
                        f16_bits(gt),
                        f16_bits(&rt.to_dtype(DType::F16).unwrap()),
                        "{lbl} {name} f16 bits"
                    );
                }
                if let (Some(g_leaf), Some(r_leaf)) = (&gg, &rg) {
                    let dg = g_gpu.get(g_leaf).unwrap();
                    assert_eq!(dg.dtype(), DType::F16);
                    assert_eq!(
                        f16_bits(dg),
                        f16_bits(&g_ref.get(r_leaf).unwrap().to_dtype(DType::F16).unwrap()),
                        "{lbl} dgamma_id f16 bits"
                    );
                }
            }

            // dw3x3 must be zero-copy (shares exact storage with dense matching-dtype upstream grad)!
            assert!(g_gpu.get(&g33).unwrap().same_storage(&up_gpu), "{lbl}: dw3x3 should be zero-copy");
        }
    }

    // 2. Non-contiguous transposed & offset-narrow inputs + non-contiguous upstream grad + mixed AMP grad dtype.
    {
        let (co, ci) = (12usize, 12usize);
        let br = rand_branches(3001, co, ci, true);
        let mut rng = Rng::seed(3002);
        let up_cpu = Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut rng);

        // Build non-contiguous / non-zero-offset views backed by larger buffers.
        let w33_src = to_dev(&br.w3x3.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32)
            .detach()
            .requires_grad_();
        let w33_v = w33_src.transpose(0, 1).unwrap();
        let w13_pad = Tensor::cat(&[&Tensor::zeros([2, ci, 1, 3]), &br.w1x3], 0).unwrap();
        let w13_src = leaf(&w13_pad, dev, DType::F32);
        let w13_v = w13_src.narrow(0, 2, co).unwrap();
        let w31_src = to_dev(&br.w3x1.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32)
            .detach()
            .requires_grad_();
        let w31_v = w31_src.transpose(0, 1).unwrap();
        let w11_v = leaf(&br.w1x1, dev, DType::F32);
        let g_pad = Tensor::cat(&[&Tensor::zeros([3]), br.gamma_id.as_ref().unwrap()], 0).unwrap();
        let g_src = leaf(&g_pad, dev, DType::F32);
        let g_v = g_src.narrow(0, 3, co).unwrap();

        let w_gpu = ws_repconv_fold(&w33_v, &w13_v, &w31_v, &w11_v, Some(&g_v)).unwrap();
        let w_ref = ref_ws_repconv_fold(&br.w3x3, &br.w1x3, &br.w3x1, &br.w1x1, br.gamma_id.as_ref());
        assert_eq!(f32_bits(&w_gpu), f32_bits(&w_ref), "non-contig fwd");

        // Non-contiguous transposed upstream gradient!
        let up_t = to_dev(&up_cpu.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(0, 1)
            .unwrap();
        let g_gpu = w_gpu.backward_with(&up_t).unwrap();

        let r33 = br.w3x3.detach().requires_grad_();
        let r13 = br.w1x3.detach().requires_grad_();
        let r31 = br.w3x1.detach().requires_grad_();
        let r11 = br.w1x1.detach().requires_grad_();
        let rg = br.gamma_id.as_ref().unwrap().detach().requires_grad_();
        let g_ref = ref_ws_repconv_fold(&r33, &r13, &r31, &r11, Some(&rg)).backward_with(&up_cpu).unwrap();

        assert_eq!(
            f32_bits(&g_gpu.get(&w33_src).unwrap().transpose(0, 1).unwrap()),
            f32_bits(g_ref.get(&r33).unwrap())
        );
        assert_eq!(
            f32_bits(&g_gpu.get(&w13_src).unwrap().narrow(0, 2, co).unwrap()),
            f32_bits(g_ref.get(&r13).unwrap())
        );
        assert_eq!(
            f32_bits(&g_gpu.get(&w31_src).unwrap().transpose(0, 1).unwrap()),
            f32_bits(g_ref.get(&r31).unwrap())
        );
        assert_eq!(f32_bits(g_gpu.get(&w11_v).unwrap()), f32_bits(g_ref.get(&r11).unwrap()));
        assert_eq!(
            f32_bits(&g_gpu.get(&g_src).unwrap().narrow(0, 3, co).unwrap()),
            f32_bits(g_ref.get(&rg).unwrap())
        );

        // Mixed-dtype upstream grad (AMP F32/F16 interop).
        if ctx.caps().shader_f16 {
            let f16_33 = leaf(&br.w3x3, dev, DType::F16);
            let f16_13 = leaf(&br.w1x3, dev, DType::F16);
            let f16_31 = leaf(&br.w3x1, dev, DType::F16);
            let f16_11 = leaf(&br.w1x1, dev, DType::F16);
            let f16_g = leaf(br.gamma_id.as_ref().unwrap(), dev, DType::F16);
            let w16 = ws_repconv_fold(&f16_33, &f16_13, &f16_31, &f16_11, Some(&f16_g)).unwrap();
            let up32 = to_dev(&up_cpu, dev, DType::F32);
            let g16 = w16.backward_with(&up32).unwrap();
            assert_eq!(g16.get(&f16_33).unwrap().dtype(), DType::F16);
            assert_eq!(g16.get(&f16_g).unwrap().dtype(), DType::F16);
            assert_close(g16.get(&f16_g).unwrap(), g_ref.get(&rg).unwrap(), 2e-3, 2e-3, "amp mixed grad");
        }
    }

    // 3. `!shader_f16` device: F32 runs fused with exact parity; F16 returns Ok(None) cleanly; CPU returns Ok(None).
    {
        let br = rand_branches(3100, 8, 8, true);
        assert!(
            try_ws_repconv_fold(&br.w3x3, &br.w1x3, &br.w3x1, &br.w1x1, br.gamma_id.as_ref())
                .unwrap()
                .is_none()
        );
        if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
            assert!(!ctx_nf.caps().shader_f16);
            let g33 = leaf(&br.w3x3, dev_nf, DType::F32);
            let g13 = leaf(&br.w1x3, dev_nf, DType::F32);
            let g31 = leaf(&br.w3x1, dev_nf, DType::F32);
            let g11 = leaf(&br.w1x1, dev_nf, DType::F32);
            let gg = leaf(br.gamma_id.as_ref().unwrap(), dev_nf, DType::F32);
            let w_nf = try_ws_repconv_fold(&g33, &g13, &g31, &g11, Some(&gg)).unwrap().unwrap();
            let w_ref = ref_ws_repconv_fold(&br.w3x3, &br.w1x3, &br.w3x1, &br.w1x1, br.gamma_id.as_ref());
            assert_eq!(f32_bits(&w_nf), f32_bits(&w_ref), "!f16 f32 parity");
            let gs = w_nf.sum_all().unwrap().backward().unwrap();
            assert_eq!(f32s(gs.get(&gg).unwrap()), vec![1.0; 8]);

            // F16 on `!shader_f16` falls back gracefully (`Ok(None)`), never fails wgpu validation.
            let h33 = to_dev(&br.w3x3, dev_nf, DType::F16);
            let h13 = to_dev(&br.w1x3, dev_nf, DType::F16);
            let h31 = to_dev(&br.w3x1, dev_nf, DType::F16);
            let h11 = to_dev(&br.w1x1, dev_nf, DType::F16);
            let hg = to_dev(br.gamma_id.as_ref().unwrap(), dev_nf, DType::F16);
            assert!(try_ws_repconv_fold(&h33, &h13, &h31, &h11, Some(&hg)).unwrap().is_none());
            assert!(matches!(
                ws_repconv_fold(&h33, &h13, &h31, &h11, Some(&hg)),
                Err(CoreError::NotSupported { .. })
            ));
            ctx_nf.sync().unwrap();
            assert_registered(&ctx_nf, "ws_repconv !f16");
        }
    }
    assert_registered(&ctx, "ws_repconv parity");
}

#[test]
fn ws_repconv_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let mut rng = Rng::seed(4100);
    for &(co, ci, has_gid) in &[(3usize, 3usize, true), (3, 4, false)] {
        let br = rand_branches(4101 + ci as u64, co, ci, has_gid);
        let proj = Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let mut ins = vec![
            to_dev(&br.w3x3, dev, DType::F32),
            to_dev(&br.w1x3, dev, DType::F32),
            to_dev(&br.w3x1, dev, DType::F32),
            to_dev(&br.w1x1, dev, DType::F32),
        ];
        if let Some(g) = &br.gamma_id {
            ins.push(to_dev(g, dev, DType::F32));
        }
        gpu_finite_diff_check(
            &ins,
            |xs| ws_repconv_fold(&xs[0], &xs[1], &xs[2], &xs[3], xs.get(4)).unwrap().mul(&proj).unwrap(),
            1e-3,
            &format!("ws_repconv fd {co}x{ci} gid={has_gid}"),
        );
    }
}

#[test]
fn ws_repconv_edge_cases_nan_inf_grad_scaler_partial_grad_and_poison() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // 1. NaN / ±Inf propagation in F32 & F16, plus F16 overflow clamping [65504, 65520) -> 65504, >= 65520 -> Inf.
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dts {
        let mut v33 = vec![1.0f32; 4 * 4 * 9];
        let mut v13 = vec![0.5f32; 4 * 4 * 3];
        let mut v31 = vec![0.25f32; 4 * 4 * 3];
        let mut v11 = vec![0.125f32; 4 * 4];
        let mut vg = vec![2.0f32; 4];

        v33[0] = f32::NAN; // corner (0,0) of pair 0
        v33[2] = f32::NEG_INFINITY; // corner (0,2) of pair 0
        v13[0] = f32::INFINITY; // (1,0) of pair 0
        v31[3 + 2] = f32::NAN; // (2,1) of pair 1
        v11[2] = f32::INFINITY; // (1,1) of pair 2
        vg[3] = f32::NAN; // diagonal (3,3) center ONLY

        let t33 = leaf(&Tensor::from_vec(v33.clone(), [4, 4, 3, 3]).unwrap(), dev, dt);
        let t13 = leaf(&Tensor::from_vec(v13.clone(), [4, 4, 1, 3]).unwrap(), dev, dt);
        let t31 = leaf(&Tensor::from_vec(v31.clone(), [4, 4, 3, 1]).unwrap(), dev, dt);
        let t11 = leaf(&Tensor::from_vec(v11.clone(), [4, 4, 1, 1]).unwrap(), dev, dt);
        let tg = leaf(&Tensor::from_vec(vg.clone(), [4]).unwrap(), dev, dt);

        let w = ws_repconv_fold(&t33, &t13, &t31, &t11, Some(&tg)).unwrap();
        let wv = f32s(&w);
        assert!(wv[0].is_nan());
        assert!(wv[2].is_infinite() && wv[2] < 0.0);
        assert!(wv[3].is_infinite() && wv[3] > 0.0);
        assert!(wv[9 + 7].is_nan());
        assert!(wv[2 * 9 + 4].is_infinite() && wv[2 * 9 + 4] > 0.0);
        // Diagonal (3,3) is idx = 3*4 + 3 = 15; off-diagonal (3,0) is idx = 12 and MUST remain finite!
        assert!(wv[15 * 9 + 4].is_nan());
        assert!(wv[12 * 9 + 4].is_finite(), "off-diagonal (3,0) must not be poisoned by gamma_id[3]=NaN");

        // Backward NaN / Inf propagation.
        let mut up = vec![1.0f32; 4 * 4 * 9];
        up[3] = f32::NAN; // -> dw1x3[0]
        up[9 + 1] = f32::INFINITY; // -> dw3x1[3]
        up[15 * 9 + 4] = f32::NEG_INFINITY; // -> dw1x3[46], dw3x1[46], dw1x1[15], dgamma_id[3]
        let up_t = to_dev(&Tensor::from_vec(up, [4, 4, 3, 3]).unwrap(), dev, dt);
        let gs = w.backward_with(&up_t).unwrap();
        assert_nan_pattern_matches(gs.get(&t33).unwrap(), &up_t, 0.0, 0.0, "bwd nan dw3x3");
        assert!(f32s(gs.get(&t13).unwrap())[0].is_nan());
        assert!(f32s(gs.get(&t31).unwrap())[3].is_infinite());
        let dgv = f32s(gs.get(&tg).unwrap());
        assert!(dgv[0] == 1.0 && dgv[1] == 1.0 && dgv[2] == 1.0 && dgv[3].is_infinite() && dgv[3] < 0.0);

        if dt == DType::F16 {
            // F16 overflow boundary: 65504 + 12 = 65516 (< 65520 -> clamps to 65504); 65504 + 32 = 65536 (>= 65520 -> +Inf).
            let mut a33 = vec![0.0f32; 2 * 2 * 9];
            let mut a11 = vec![0.0f32; 2 * 2];
            a33[4] = 65_504.0;
            a11[0] = 12.0;
            a33[9 + 4] = 65_504.0;
            a11[1] = 32.0;
            a33[18 + 4] = -65_504.0;
            a11[2] = -32.0;
            let o = ws_repconv_fold(
                &to_dev(&Tensor::from_vec(a33, [2, 2, 3, 3]).unwrap(), dev, DType::F16),
                &Tensor::zeros_with([2, 2, 1, 3], DType::F16, dev).unwrap(),
                &Tensor::zeros_with([2, 2, 3, 1], DType::F16, dev).unwrap(),
                &to_dev(&Tensor::from_vec(a11, [2, 2, 1, 1]).unwrap(), dev, DType::F16),
                None,
            )
            .unwrap();
            let ov = f32s(&o);
            assert_eq!(ov[4], 65_504.0, "65516 should round/clamp to max finite f16");
            assert!(ov[9 + 4].is_infinite() && ov[9 + 4] > 0.0, "65536 should overflow to +Inf");
            assert!(ov[18 + 4].is_infinite() && ov[18 + 4] < 0.0, "-65536 should overflow to -Inf");
        }
    }

    // 2. GradScaler high loss scale (16384.0 / 65536.0) in F16 & F32.
    {
        let br = rand_branches(5010, 32, 32, true);
        let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
        let g33 = leaf(&br.w3x3, dev, dt);
        let g13 = leaf(&br.w1x3, dev, dt);
        let g31 = leaf(&br.w3x1, dev, dt);
        let g11 = leaf(&br.w1x1, dev, dt);
        let gg = leaf(br.gamma_id.as_ref().unwrap(), dev, dt);
        let w = ws_repconv_fold(&g33, &g13, &g31, &g11, Some(&gg)).unwrap();
        let up = Tensor::full_with([32, 32, 3, 3], 1.0, dt, dev).unwrap();
        let scaled = if dt == DType::F16 {
            up.mul_scalar(16_384.0).unwrap()
        } else {
            up.mul_scalar(65_536.0).unwrap()
        };
        let gs = w.backward_with(&scaled).unwrap();
        let want = if dt == DType::F16 { 16_384.0 } else { 65_536.0 };
        for p in [&g33, &g13, &g31, &g11, &gg] {
            let v = f32s(gs.get(p).unwrap());
            assert!(v.iter().all(|&x| x == want), "GradScaler mismatch: got {:?}", &v[..v.len().min(4)]);
        }
    }

    // 3. Partial requires_grad (only w3x3 -> 0 bwd dispatches; only gamma_id; none -> !requires_grad).
    {
        let br = rand_branches(5020, 8, 8, true);
        let w33 = leaf(&br.w3x3, dev, DType::F32);
        let w13 = to_dev(&br.w1x3, dev, DType::F32);
        let w31 = to_dev(&br.w3x1, dev, DType::F32);
        let w11 = to_dev(&br.w1x1, dev, DType::F32);
        let wg = to_dev(br.gamma_id.as_ref().unwrap(), dev, DType::F32);
        let out = ws_repconv_fold(&w33, &w13, &w31, &w11, Some(&wg)).unwrap();
        let up = Tensor::full_with([8, 8, 3, 3], 1.0, DType::F32, dev).unwrap();
        let (gs, ops) = trace_ops(&ctx, || out.backward_with(&up).unwrap());
        let names: Vec<_> = ops.iter().map(|o| o.name).collect();
        assert!(names.is_empty(), "only-w3x3 bwd should launch 0 kernels, got {names:?}");
        assert!(gs.get(&w33).is_some() && gs.get(&w13).is_none() && gs.get(&wg).is_none());

        let wg_only = wg.detach().requires_grad_();
        let out2 = ws_repconv_fold(&w33.detach(), &w13, &w31, &w11, Some(&wg_only)).unwrap();
        let gs2 = out2.backward_with(&up).unwrap();
        assert!(gs2.get(&w33).is_none() && gs2.get(&wg_only).is_some());
        assert_eq!(f32s(gs2.get(&wg_only).unwrap()), vec![1.0; 8]);

        let out_ng = ws_repconv_fold(&w33.detach(), &w13, &w31, &w11, Some(&wg)).unwrap();
        assert!(!out_ng.requires_grad());
    }

    // 4. Zero-dim tensors & validation error paths.
    {
        let z33 = Tensor::zeros_with([0, 4, 3, 3], DType::F32, dev).unwrap().requires_grad_();
        let z13 = Tensor::zeros_with([0, 4, 1, 3], DType::F32, dev).unwrap().requires_grad_();
        let z31 = Tensor::zeros_with([0, 4, 3, 1], DType::F32, dev).unwrap().requires_grad_();
        let z11 = Tensor::zeros_with([0, 4, 1, 1], DType::F32, dev).unwrap().requires_grad_();
        let out = ws_repconv_fold(&z33, &z13, &z31, &z11, None).unwrap();
        assert_eq!(out.dims(), &[0, 4, 3, 3]);
        let gs = out.backward_with(&Tensor::zeros_with([0, 4, 3, 3], DType::F32, dev).unwrap()).unwrap();
        assert_eq!(gs.get(&z13).unwrap().dims(), &[0, 4, 1, 3]);

        // Shape / gamma_id / device / dtype error checks.
        let br = rand_branches(5030, 4, 8, false);
        let a33 = to_dev(&br.w3x3, dev, DType::F32);
        let a13 = to_dev(&br.w1x3, dev, DType::F32);
        let a31 = to_dev(&br.w3x1, dev, DType::F32);
        let a11 = to_dev(&br.w1x1, dev, DType::F32);
        let bad_gid = Tensor::full_with([4], 1.0, DType::F32, dev).unwrap();
        assert!(try_ws_repconv_fold(&a33, &a13, &a31, &a11, Some(&bad_gid)).is_err());
        assert!(try_ws_repconv_fold(&a33, &br.w1x3, &a31, &a11, None).is_err());
        assert!(try_ws_repconv_fold(&a33, &a31, &a31, &a11, None).is_err());
        if ctx.caps().shader_f16 {
            let a13_f16 = to_dev(&br.w1x3, dev, DType::F16);
            assert!(try_ws_repconv_fold(&a33, &a13_f16, &a31, &a11, None).is_err());
        }
    }
}

#[test]
fn ws_repconv_forward_plans_dispatch_collapse_and_zero_tape_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };

    // 1. Single-dispatch forward (1 dispatch) & backward (1 dispatch) + ForwardPlans bit-exact replay.
    let br = rand_branches(6001, 64, 64, true);
    let g33 = leaf(&br.w3x3, dev, dt);
    let g13 = leaf(&br.w1x3, dev, dt);
    let g31 = leaf(&br.w3x1, dev, dt);
    let g11 = leaf(&br.w1x1, dev, dt);
    let gg = leaf(br.gamma_id.as_ref().unwrap(), dev, dt);

    let (w_fwd, fwd_ops) = trace_ops(&ctx, || ws_repconv_fold(&g33, &g13, &g31, &g11, Some(&gg)).unwrap());
    assert_eq!(fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["ws_repconv_fold_fwd"]);

    let up = Tensor::full_with([64, 64, 3, 3], 1.0, dt, dev).unwrap();
    let (_grads, bwd_ops) = trace_ops(&ctx, || w_fwd.backward_with(&up).unwrap());
    assert_eq!(bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["ws_repconv_fold_bwd"]);

    let (d33, d13, d31, d11, dg) = (g33.detach(), g13.detach(), g31.detach(), g11.detach(), gg.detach());
    let direct = with_no_grad(|| ws_repconv_fold(&d33, &d13, &d31, &d11, Some(&dg)).unwrap());
    let plans = ForwardPlans::with_enabled(true);
    let run_plan = || {
        with_no_grad(|| {
            plans
                .run::<CoreError>(
                    &[32u64],
                    &d33,
                    &|f| {
                        f(&d13);
                        f(&d31);
                        f(&d11);
                        f(&dg);
                    },
                    |x| Ok(vec![ws_repconv_fold(x, &d13, &d31, &d11, Some(&dg))?]),
                )
                .unwrap()
        })
    };
    let (_r1, r2) = (run_plan(), run_plan());
    assert!(plans.refusal().is_none());
    ctx.sync().unwrap();
    let (rep0, disp0) = (plans.replays(), ctx.work_stats().dispatches);
    let r3 = run_plan();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - disp0), (rep0 + 1, 1));
    assert_eq!(f32_bits(&r2[0]), f32_bits(&direct));
    assert_eq!(f32_bits(&r3[0]), f32_bits(&r2[0]));

    // 2. Zero tape VRAM growth check across a realistic stack of large blocks (folo2-l 256x256 x 14).
    // Because `ws_repconv_fold` pins ZERO input or output buffers on the autograd tape, dropping `w_eff`
    // after consuming it (e.g. `sum_all()` or AMP `conv2d_with`) leaves ~0 bytes on the tape!
    {
        let mut layers = Vec::with_capacity(14);
        for i in 0..14 {
            let b = rand_branches(7000 + i as u64, 256, 256, true);
            layers.push((
                leaf(&b.w3x3, dev, DType::F32),
                leaf(&b.w1x3, dev, DType::F32),
                leaf(&b.w3x1, dev, DType::F32),
                leaf(&b.w1x1, dev, DType::F32),
                leaf(b.gamma_id.as_ref().unwrap(), dev, DType::F32),
            ));
        }
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;

        let mut loss_ref = Tensor::zeros_with([], DType::F32, dev).unwrap();
        for (w33, w13, w31, w11, g) in &layers {
            let w_eff = ref_ws_repconv_fold(w33, w13, w31, w11, Some(g));
            loss_ref = loss_ref.add(&w_eff.sum_all().unwrap()).unwrap();
        }
        ctx.sync().unwrap();
        let ref_tape_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop(loss_ref);
        ctx.sync().unwrap();

        let base_fused = ctx.vram_stats().live_bytes;
        let mut loss_fused = Tensor::zeros_with([], DType::F32, dev).unwrap();
        for (w33, w13, w31, w11, g) in &layers {
            let w_eff = ws_repconv_fold(w33, w13, w31, w11, Some(g)).unwrap();
            loss_fused = loss_fused.add(&w_eff.sum_all().unwrap()).unwrap();
        }
        ctx.sync().unwrap();
        let fused_tape_delta = ctx.vram_stats().live_bytes.saturating_sub(base_fused);
        drop(loss_fused);
        ctx.sync().unwrap();

        assert!(
            ref_tape_delta > 3 * 1024 * 1024 && fused_tape_delta <= 4096,
            "expected zero fused tape growth (only scalar loss): ref={ref_tape_delta}B vs fused={fused_tape_delta}B"
        );
    }

    // 3. No ModifiedInPlace false positive since linear fold pins no storage cells.
    {
        let br = rand_branches(7100, 8, 8, true);
        let w33 = leaf(&br.w3x3, dev, DType::F32);
        let w13 = leaf(&br.w1x3, dev, DType::F32);
        let w31 = leaf(&br.w3x1, dev, DType::F32);
        let w11 = leaf(&br.w1x1, dev, DType::F32);
        let wg = leaf(br.gamma_id.as_ref().unwrap(), dev, DType::F32);
        let l = ws_repconv_fold(&w33, &w13, &w31, &w11, Some(&wg)).unwrap().sum_all().unwrap();
        {
            let _ng = no_grad();
            w33.copy_from(&w33.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(l.backward().is_ok());
    }
    assert_registered(&ctx, "ws_repconv plans+vram");
}
