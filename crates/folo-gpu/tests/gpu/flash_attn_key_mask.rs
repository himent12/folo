//! GPU integration tests for key-padding masked FlashAttention-2 (`try_flash_attn_key_mask`,
//! `try_vit_qkv_flash_attn_key_mask`): parity, non-divisible ViT windows, zero-leakage, dead tiles,
//! causal empty rows, `GradScaler`, FD checks, `ForwardPlans`, `ModifiedInPlace`, `PoisonGuard`,
//! storage-slot/preflight caps, determinism, VRAM audit, and mixed-dtype/non-contiguous edges.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Grads, Tensor, with_no_grad};
use folo_gpu::{try_flash_attn_key_mask, try_vit_qkv_flash_attn_key_mask};

use super::{
    PoisonGuard, PreflightCapGuard, SlotsCapGuard, TEST_LOCK, TcDevs, assert_all_zero, assert_bwd_coop_ops,
    assert_deterministic, assert_modified_in_place, assert_plan_replays, assert_registered, check_grad,
    check_grads, check_unscaled_grads, close, dev_randn, f32_bits, f32s, float_dtypes,
    gpu_finite_diff_sampled, gpu_vec, leaf, maybe_leaf, measure_vram_delta, private_dev, private_no_f16_dev,
    to_dev, trace_ops, zeros_on,
};

fn vit_window_mask(gh: usize, gw: usize, ws: usize, nreg: usize) -> (usize, usize, Vec<f32>) {
    let (wh, ww) = (ws.min(gh), ws.min(gw));
    let (nwh, nww) = (gh.div_ceil(wh), gw.div_ceil(ww));
    let (nw, seq) = (nwh * nww, nreg + wh * ww);
    let mut m = vec![0.0f32; nw * seq];
    for wy in 0..nwh {
        for wx in 0..nww {
            let base = (wy * nww + wx) * seq;
            for (ry, rx) in (0..wh).flat_map(|ry| (0..ww).map(move |rx| (ry, rx))) {
                if wy * wh + ry >= gh || wx * ww + rx >= gw {
                    m[base + nreg + ry * ww + rx] = -1e9;
                }
            }
        }
    }
    (nw, seq, m)
}

fn rand_mask(nw: usize, nkv: usize, causal: bool, rng: &mut Rng) -> Vec<f32> {
    let mut m = vec![0.0f32; nw * nkv];
    for w in 0..nw {
        let mut any = false;
        for k in 0..nkv {
            if w > 0 && !(causal && k == 0) && rng.next_f32() < 0.35 {
                m[w * nkv + k] = -1e9;
            } else {
                any = true;
            }
        }
        if !any && nkv > 0 {
            m[w * nkv] = 0.0;
        }
    }
    m
}

fn masked_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &[f32],
    nw: usize,
    (scale, causal, past, bnhd): (f32, bool, usize, bool),
) -> Tensor {
    let ((bt, h, nq, _), (_, _, nkv, _)) = (q.dims4().unwrap(), k.dims4().unwrap());
    let mut sc = q.mul_scalar(scale).unwrap().matmul(&k.transpose(-2, -1).unwrap()).unwrap();
    let (mut am, mut empty) = (vec![0.0f32; bt * h * nq * nkv], vec![false; bt * h * nq]);
    for b in 0..bt {
        let w = b % nw;
        for hi in 0..h {
            for qi in 0..nq {
                let (row, mut ok) = ((b * h + hi) * nq + qi, 0usize);
                for ki in 0..nkv {
                    let km = mask[w * nkv + ki];
                    if (causal && ki > past + qi) || km.is_nan() || km < 0.0 {
                        am[row * nkv + ki] = f32::NEG_INFINITY;
                    } else {
                        ok += 1;
                    }
                }
                if ok == 0 {
                    empty[row] = true;
                    am[row * nkv..(row + 1) * nkv].fill(0.0);
                }
            }
        }
    }
    sc = sc.add(&Tensor::from_vec(am, [bt, h, nq, nkv]).unwrap()).unwrap();
    let mut p = sc.softmax(-1).unwrap();
    if empty.iter().any(|&x| x) {
        let keep: Vec<f32> = empty.into_iter().map(|e| if e { 0.0 } else { 1.0 }).collect();
        p = p.mul(&Tensor::from_vec(keep, [bt, h, nq, 1]).unwrap()).unwrap();
    }
    let out = p.matmul(v).unwrap();
    if bnhd { out.transpose(1, 2).unwrap().contiguous().unwrap() } else { out }
}

fn fa_mask(q: &Tensor, k: &Tensor, v: &Tensor, m: &Tensor, c: (f32, bool, usize, bool)) -> Tensor {
    try_flash_attn_key_mask(q, k, v, m, c.0, c.1, c.2, c.3).unwrap().unwrap()
}

fn up_qkv([q, k, v, go]: [&Tensor; 4], mv: &[f32], ms: [usize; 2], dev: Device, dt: DType) -> [Tensor; 5] {
    [
        leaf(q, dev, dt),
        leaf(k, dev, dt),
        leaf(v, dev, dt),
        to_dev(go, dev, dt),
        gpu_vec(mv.to_vec(), ms, dev, DType::F32),
    ]
}

fn mk_qkv(
    (bt, h, nq, nkv, hd): (usize, usize, usize, usize, usize),
    mv: &[f32],
    nw: usize,
    cfg: (f32, bool, usize, bool),
    (qs, gs): (f32, f32),
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Grads) {
    let q = Tensor::randn([bt, h, nq, hd], 0.0, qs, rng).requires_grad_();
    let k = Tensor::randn([bt, h, nkv, hd], 0.0, qs, rng).requires_grad_();
    let v = Tensor::randn([bt, h, nkv, hd], 0.0, qs, rng).requires_grad_();
    let o = masked_ref(&q, &k, &v, mv, nw, cfg);
    let go = Tensor::randn(o.dims(), 0.0, gs, rng);
    let gr = o.backward_with(&go).unwrap();
    (q, k, v, o, go, gr)
}

#[test]
fn flash_attn_key_mask_parity_f32_f16_tc_nontc_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let mut rng = Rng::seed(4101);

    for &(bi, nw, h, nq, nkv, hd, causal, past, bnhd) in &[
        (1usize, 1usize, 2usize, 1usize, 1usize, 16usize, false, 0usize, false),
        (2, 3, 2, 13, 13, 32, false, 0, true),
        (2, 4, 4, 36, 36, 48, false, 0, true),
        (1, 3, 4, 49, 49, 64, true, 0, false),
        (2, 2, 2, 16, 24, 64, true, 8, true),
        (1, 2, 2, 1, 40, 32, false, 0, true),
        (1, 2, 2, 40, 1, 32, false, 0, true),
        (1, 2, 2, 36, 36, 128, false, 0, false),
        (1, 2, 2, 13, 13, 10, true, 0, true),
        (1, 2, 2, 9, 9, 160, false, 0, false),
    ] {
        let (bt, sc) = (bi * nw, (hd as f32).powf(-0.5));
        let mv = rand_mask(nw, nkv, causal, &mut rng);
        let cfg = (sc, causal, past, bnhd);
        let (qc, kc, vc, oref, goc, gr) = mk_qkv((bt, h, nq, nkv, hd), &mv, nw, cfg, (0.7, 0.5), &mut rng);
        let nf = (hd == 32 || hd == 64).then_some((dev_nof16, &*ctx_nof16));
        for (mn, dev, ctx, dt, is_tc) in tc.all_runs(nf, hd <= 128 && hd.is_multiple_of(16)) {
            let tag = format!("mask {mn} {nq}x{nkv} hd={hd} c={causal}");
            let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kc, &vc, &goc], &mv, [nw, nkv], dev, dt);
            let (og, fops) = trace_ops(ctx, || fa_mask(&qg, &kg, &vg, &mg, cfg));
            assert_eq!(og.dtype(), dt, "{tag}");
            if ctx.caps().shader_f16 || dt == DType::F32 {
                assert_eq!(fops.len(), 1, "{tag}");
                let nm = fops[0].name;
                if is_tc {
                    assert_eq!(nm, "flash_attn_fwd_coop_mask_lse", "{tag}");
                } else {
                    assert!(
                        nm.starts_with("flash_attn_fwd_scalar_mask")
                            || nm.starts_with("flash_attn_fwd_gen_mask"),
                        "{tag}: {nm}"
                    );
                }
            }
            let (ft, bt_tol) = if dt == DType::F16 { (1e-2, 2e-2) } else { (2e-4, 5e-4) };
            close(&og, &oref, ft, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
            if is_tc {
                assert_eq!(
                    bops[0].name,
                    if bnhd && h > 1 { "flash_attn_bwd_d_ld_copy" } else { "flash_attn_bwd_d_ld" }
                );
                assert_bwd_coop_ops(&bops, &tag);
            }
            check_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], bt_tol, &tag);
        }
    }

    for &(bi, gh, gw, ws, nreg, h, hd) in &[
        (2usize, 38usize, 38usize, 10usize, 0usize, 6usize, 64usize),
        (2, 38, 38, 10, 4, 6, 64),
        (2, 38, 38, 10, 4, 4, 128),
    ] {
        let (nw, seq, mv) = vit_window_mask(gh, gw, ws, nreg);
        let (bt, sc) = (bi * nw, (hd as f32).powf(-0.5));
        let (qc, kc, vc, oref, goc, gr) =
            mk_qkv((bt, h, seq, seq, hd), &mv, nw, (sc, false, 0, true), (0.7, 0.5), &mut rng);
        for (mn, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            let ctx = if mn == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
            let tag = format!("vit {mn} reg={nreg} hd={hd}");
            let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kc, &vc, &goc], &mv, [nw, seq], dev, dt);
            let og = fa_mask(&qg, &kg, &vg, &mg, (sc, false, 0, true));
            close(&og, &oref, tol, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
            if is_tc {
                assert_bwd_coop_ops(&bops, &tag);
            }
            check_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], tol, &tag);
            if is_tc && nreg == 4 && hd == 64 {
                let (qd, kd, vd) = (qc.detach(), kc.detach(), vc.detach());
                for m in 0..3u8 {
                    let q0 = maybe_leaf(&qd, dev, DType::F16, m == 0);
                    let k0 = maybe_leaf(&kd, dev, DType::F16, m == 1);
                    let v0 = maybe_leaf(&vd, dev, DType::F16, m == 2);
                    let (g0, pops) = trace_ops(ctx, || {
                        fa_mask(&q0, &k0, &v0, &mg, (sc, false, 0, true)).backward_with(&gog).unwrap()
                    });
                    assert_eq!(
                        (
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop"),
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop")
                        ),
                        (m == 0, m != 0)
                    );
                    let (x, r) = [(&q0, &qc), (&k0, &kc), (&v0, &vc)][m as usize];
                    check_grad(&g0, &gr, x, r, 2e-2, 2e-2, &format!("{tag} m={m}"));
                }
            }
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn flash_attn_key_mask_zero_leakage_empty_rows_and_dead_tiles() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4202);

    // 1. Zero-leakage: masked K/V filled with Inf/-Inf/NaN + all-masked window + valid NaN trips unscale_check_.
    for &(nq, nkv, hd) in &[(104usize, 104usize, 64usize), (20, 20, 32), (10, 12, 10)] {
        let (bt, nw, h, sc) = (8usize, 4usize, 2usize, (hd as f32).powf(-0.5));
        let (mut mv, mut ok) = (vec![0.0f32; nw * nkv], vec![true; nw * nkv]);
        mv[nkv + nkv * 3 / 4..2 * nkv].fill(-1e9);
        ok[nkv + nkv * 3 / 4..2 * nkv].fill(false);
        for k in (1..nkv).step_by(2) {
            mv[2 * nkv + k] = if k % 4 == 1 { f32::NEG_INFINITY } else { f32::NAN };
            ok[2 * nkv + k] = false;
        }
        mv[3 * nkv..4 * nkv].fill(-1e9);
        ok[3 * nkv..4 * nkv].fill(false);
        let (qc, kc, vc, oref, goc, gr) =
            mk_qkv((bt, h, nq, nkv, hd), &mv, nw, (sc, false, 0, false), (0.7, 0.5), &mut rng);
        let (mut kd, mut vd) = (f32s(&kc), f32s(&vc));
        for (row, (kr, vr)) in kd.chunks_exact_mut(hd).zip(vd.chunks_exact_mut(hd)).enumerate() {
            let (bh, ki) = (row / nkv, row % nkv);
            if !ok[(bh / h % nw) * nkv + ki] {
                let bad = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN][(bh / h + bh % h + ki) % 3];
                kr.fill(bad);
                vr.fill(bad);
            }
        }
        let (kb, vb) = (
            Tensor::from_vec(kd, [bt, h, nkv, hd]).unwrap(),
            Tensor::from_vec(vd, [bt, h, nkv, hd]).unwrap(),
        );
        for (mn, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            if is_tc && !hd.is_multiple_of(16) {
                continue;
            }
            let tag = format!("poison({mn} hd={hd})");
            let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kb, &vb, &goc], &mv, [nw, nkv], dev, dt);
            let og = fa_mask(&qg, &kg, &vg, &mg, (sc, false, 0, false));
            close(&og, &oref, tol, &format!("{tag} O"));
            let gg = og.backward_with(&gog).unwrap();
            check_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], tol, &tag);
            let (ov, dqv, dkv, dvv) = (
                f32s(&og),
                f32s(gg.get(&qg).unwrap()),
                f32s(gg.get(&kg).unwrap()),
                f32s(gg.get(&vg).unwrap()),
            );
            for b in 0..bt {
                for hi in 0..h {
                    if b % nw == 3 {
                        let base = (b * h + hi) * nq * hd;
                        assert!(
                            ov[base..base + nq * hd].iter().all(|&x| x == 0.0)
                                && dqv[base..base + nq * hd].iter().all(|&x| x == 0.0)
                        );
                    }
                    for ki in 0..nkv {
                        if !ok[(b % nw) * nkv + ki] {
                            let base = ((b * h + hi) * nkv + ki) * hd;
                            assert!(
                                dkv[base..base + hd].iter().all(|&x| x == 0.0)
                                    && dvv[base..base + hd].iter().all(|&x| x == 0.0)
                            );
                        }
                    }
                }
            }
        }
    }

    let mut mv = vec![0.0f32; 40];
    mv[35..40].fill(-1e9);
    let [qc, vc] = [(); 2].map(|_| Tensor::randn([2, 2, 20, 32], 0.0, 0.7, &mut rng));
    let mut kv = f32s(&Tensor::randn([2, 2, 20, 32], 0.0, 0.7, &mut rng));
    kv[0] = f32::NAN;
    let (kc, goc) =
        (Tensor::from_vec(kv, [2, 2, 20, 32]).unwrap(), Tensor::randn([2, 2, 20, 32], 0.0, 0.5, &mut rng));
    for (mn, dev, dt, _, _) in tc.parity_targets(1e-4, 2e-2) {
        let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kc, &vc, &goc], &mv, [2, 20], dev, dt);
        let og = fa_mask(&qg, &kg, &vg, &mg, (32.0f32.powf(-0.5), false, 0, false));
        let ov = f32s(&og);
        assert!(ov[..640].iter().all(|x| x.is_nan()) && ov[640..].iter().all(|x| x.is_finite()), "{mn}");
        let gg = og.backward_with(&gog).unwrap();
        let flag = zeros_on([1], DType::U32, dev);
        assert!(
            gg.get(&qg).unwrap().detach().to_dtype(DType::F32).unwrap().unscale_check_(1.0, &flag).unwrap()
        );
        assert_ne!(flag.to_vec::<u32>().unwrap()[0], 0);
    }

    // 2. Causal empty query rows isolate non-finite values in Q/K/V/dO.
    let poison_rows = |t: &Tensor, (bh, n, hd): (usize, usize, usize), rows: std::ops::Range<usize>| {
        let mut v = f32s(t);
        for hi in 0..bh {
            v[(hi * n + rows.start) * hd..(hi * n + rows.end) * hd]
                .fill([f32::INFINITY, f32::NEG_INFINITY, f32::NAN][hi % 3]);
        }
        Tensor::from_vec(v, t.dims()).unwrap()
    };
    for &(b, n, emp, hd) in
        &[(1usize, 2usize, 1usize, 16usize), (16, 40, 10, 64), (64, 40, 21, 32), (1, 40, 10, 128)]
    {
        let sc = (hd as f32).powf(-0.5);
        let mut mv = vec![0.0f32; n];
        mv[..emp].fill(-1e9);
        let (qc, kc, vc, oref, goc, gr) =
            mk_qkv((b, 2, n, n, hd), &mv, 1, (sc, true, 0, false), (0.5, 0.5), &mut rng);
        for kind in 0..4u8 {
            let bad = |t: &Tensor, on: u8, rows| {
                if kind == on { poison_rows(t, (b * 2, n, hd), rows) } else { t.detach() }
            };
            let (qp, kp, vp, gop) = (
                bad(&qc, 2, 0..emp),
                bad(&kc, 0, emp..emp + 1),
                bad(&vc, 1, emp..emp + 1),
                bad(&goc, 3, 0..emp),
            );
            for (mn, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
                let ctx = if mn == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
                let tag = format!("emp k={kind} {mn} hd={hd}");
                let [qg, kg, vg, gog, mg] = up_qkv([&qp, &kp, &vp, &gop], &mv, [1, n], dev, dt);
                let og = fa_mask(&qg, &kg, &vg, &mg, (sc, true, 0, false));
                let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
                if is_tc {
                    assert_bwd_coop_ops(&bops, &tag);
                }
                let (ov, dqv) = (f32s(&og), f32s(gg.get(&qg).unwrap()));
                for hi in 0..b * 2 {
                    let r = hi * n * hd..(hi * n + emp) * hd;
                    assert!(
                        ov[r.clone()].iter().all(|&x| x == 0.0) && dqv[r].iter().all(|&x| x == 0.0),
                        "{tag}"
                    );
                }
                if kind >= 2 {
                    close(&og, &oref, tol, &format!("{tag} O"));
                    check_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], tol, &tag);
                }
            }
        }
    }

    // 3. Dead tiles longer than a tile skip NaN/Inf cleanly.
    for &(bi, h, n, hd, causal, bnhd) in &[
        (1usize, 1usize, 170usize, 64usize, false, true),
        (2, 6, 170, 64, true, true),
        (2, 8, 200, 32, false, false),
        (1, 8, 139, 48, false, true),
        (1, 4, 139, 128, true, false),
    ] {
        let runs = [0..n / 2 + 3, n / 4..n - 5, n / 3..n, 0..n, 0..0];
        let nw = runs.len();
        let mut mv = vec![0.0f32; nw * n];
        for (w, run) in runs.iter().enumerate() {
            mv[w * n + run.start..w * n + run.end].fill(if w % 2 == 0 { -1e9 } else { f32::NEG_INFINITY });
        }
        let sc = (hd as f32).powf(-0.5);
        let (qc, kc, vc, oref, goc, gr) =
            mk_qkv((bi * nw, h, n, n, hd), &mv, nw, (sc, causal, 0, bnhd), (0.7, 0.5), &mut rng);
        let poison = |t: &Tensor| {
            let mut x = f32s(t);
            for (row, vals) in x.chunks_exact_mut(hd).enumerate() {
                let (bh, k) = (row / n, row % n);
                if mv[(bh / h) % nw * n + k] < 0.0 {
                    vals.fill([f32::NAN, f32::INFINITY, f32::NEG_INFINITY][k % 3]);
                }
            }
            Tensor::from_vec(x, t.dims()).unwrap()
        };
        let (kp, vp) = (poison(&kc), poison(&vc));
        for (mn, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            let ctx = if mn == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
            let tag = format!("dead {mn} n={n} hd={hd}");
            let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kp, &vp, &goc], &mv, [nw, n], dev, dt);
            let og = fa_mask(&qg, &kg, &vg, &mg, (sc, causal, 0, bnhd));
            let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
            if is_tc {
                assert_bwd_coop_ops(&bops, &tag);
            }
            close(&og, &oref, tol, &format!("{tag} O"));
            check_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], tol, &tag);
            for t in [&kg, &vg] {
                for (row, vals) in f32s(gg.get(t).unwrap()).chunks_exact(hd).enumerate() {
                    let m = mv[(row / n / h) % nw * n + row % n] < 0.0;
                    assert!(!m || vals.iter().all(|&x| x == 0.0), "{tag} row {row}");
                }
            }
        }
    }
    assert_registered(&tc.ctx_tc, "key_mask TC");
    assert_registered(&tc.ctx_notc, "key_mask non-TC");
}

#[test]
fn flash_attn_key_mask_grad_scaler_fd_plans_vit_qkv_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let mut rng = Rng::seed(4303);

    // 1. GradScaler(65536.0) AMP overflow safety.
    let (nw, seq, mv) = vit_window_mask(18, 18, 10, 4);
    if tc.has_f16() {
        let (qc, kc, vc, _, goc, gr) =
            mk_qkv((2 * nw, 4, seq, seq, 64), &mv, nw, (0.125, false, 0, true), (0.8, 0.05), &mut rng);
        for (lbl, dev, ctx, _, is_tc) in tc.all_runs(None, true).into_iter().filter(|r| r.3 == DType::F16) {
            let [q16, k16, v16] = [&qc, &kc, &vc].map(|t| leaf(t, dev, DType::F16));
            let mg = gpu_vec(mv.clone(), [nw, seq], dev, DType::F32);
            let o16 = fa_mask(&q16, &k16, &v16, &mg, (0.125, false, 0, true));
            let g65 = to_dev(&goc.mul_scalar(65536.0).unwrap(), dev, DType::F16);
            let (gs, bops) = trace_ops(ctx, || o16.backward_with(&g65).unwrap());
            if is_tc {
                assert_bwd_coop_ops(&bops, "GradScaler masked");
            }
            check_unscaled_grads(
                &gs,
                &gr,
                65536.0,
                &[("dq", &q16, &qc), ("dk", &k16, &kc), ("dv", &v16, &vc)],
                3e-2,
                lbl,
            );
        }
    }

    // 2. GPU FD (non-causal & causal+past) + ForwardPlans + ModifiedInPlace + Determinism + VRAM + Validation.
    for &(bi, nw_f, h, nq, nkv, hd, causal, past, bnhd) in &[
        (2usize, 3usize, 2usize, 7usize, 7usize, 16usize, false, 0usize, true),
        (1, 2, 2, 6, 8, 64, true, 2, false),
    ] {
        let (bt, sc) = (bi * nw_f, (hd as f32).powf(-0.5));
        let m = gpu_vec(rand_mask(nw_f, nkv, causal, &mut rng), [nw_f, nkv], tc.dev_tc, DType::F32);
        let q = dev_randn([bt, h, nq, hd], 0.5, tc.dev_tc, DType::F32, &mut rng);
        let [k, v] = [(); 2].map(|_| dev_randn([bt, h, nkv, hd], 0.5, tc.dev_tc, DType::F32, &mut rng));
        let w = dev_randn(
            if bnhd { [bt, nq, h, hd] } else { [bt, h, nq, hd] },
            0.5,
            tc.dev_tc,
            DType::F32,
            &mut rng,
        );
        gpu_finite_diff_sampled(
            &[q, k, v],
            |x| fa_mask(&x[0], &x[1], &x[2], &m, (sc, causal, past, bnhd)).mul(&w).unwrap(),
            Some(24),
            1e-2,
            "fd",
        );
    }

    for (i, &dt) in float_dtypes(tc.has_f16()).iter().enumerate() {
        let [ke, ve] = [(); 2].map(|_| dev_randn([nw, 4, seq, 64], 0.6, tc.dev_tc, dt, &mut rng));
        let me = gpu_vec(mv.clone(), [nw, seq], tc.dev_tc, DType::F32);
        assert_plan_replays(
            0xFA_1001 + i as u64,
            &[ke.clone(), ve.clone(), me.clone()],
            || dev_randn([nw, 4, seq, 64], 0.6, tc.dev_tc, dt, &mut rng),
            |q| Ok(try_flash_attn_key_mask(q, &ke, &ve, &me, 0.125, false, 0, true)?.unwrap()),
            "plans mask",
        );
    }

    for target in 0..5 {
        let [q, k, v] =
            [(); 3].map(|_| dev_randn([4, 2, 16, 32], 0.5, tc.dev_tc, DType::F32, &mut rng).requires_grad_());
        let m = gpu_vec(rand_mask(2, 16, false, &mut rng), [2, 16], tc.dev_tc, DType::F32);
        let o = fa_mask(&q, &k, &v, &m, (0.25, false, 0, false));
        assert_modified_in_place([&q, &k, &v, &m, &o][target], &o.sum_all().unwrap());
    }

    let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
    let [q0, k0, v0] = [(); 3].map(|_| dev_randn([8, 4, 52, 64], 0.7, tc.dev_tc, dt, &mut rng));
    let m0 = gpu_vec(rand_mask(4, 52, false, &mut rng), [4, 52], tc.dev_tc, DType::F32);
    let go0 = dev_randn([8, 52, 4, 64], 0.5, tc.dev_tc, dt, &mut rng);
    assert_deterministic(4, "masked FA", || {
        let [q, k, v] = [&q0, &k0, &v0].map(|t| t.detach().requires_grad_());
        let o = fa_mask(&q, &k, &v, &m0, (0.125, false, 0, true));
        let g = o.backward_with(&go0).unwrap();
        (f32_bits(&o), [&q, &k, &v].map(|t| f32_bits(g.get(t).unwrap())))
    });

    if tc.has_f16() {
        let (nw46, sq46, mv46) = vit_window_mask(46, 46, 10, 4);
        let bt = 24 * nw46;
        let [q, k, v] = [(); 3].map(|_| zeros_on([bt, 6, sq46, 64], DType::F16, tc.dev_tc).requires_grad_());
        let m = gpu_vec(mv46, [nw46, sq46], tc.dev_tc, DType::F32);
        let delta = measure_vram_delta(&tc.ctx_tc, || fa_mask(&q, &k, &v, &m, (0.125, false, 0, true)));
        assert!(delta < (bt * 6 * sq46 * sq46 * 4) as u64 / 2, "delta={delta}");
    }

    let (qc, mc) = (Tensor::zeros([4, 2, 8, 16]), Tensor::zeros([2, 8]));
    let call = |q: &Tensor, m: &Tensor, sc: f32| try_flash_attn_key_mask(q, q, q, m, sc, false, 0, false);
    let (qg, mreq) = (leaf(&qc, tc.dev_tc, DType::F32), leaf(&mc, tc.dev_tc, DType::F32));
    assert!(call(&qc, &mc, 0.25).unwrap().is_none() && call(&qg, &mreq, 0.25).unwrap().is_none());
    assert!(matches!(
        call(&qg, &zeros_on([3, 8], DType::F32, tc.dev_tc), 0.25),
        Err(CoreError::InvalidShape { .. })
    ));
    assert!(matches!(
        call(&qg, &zeros_on([2, 9], DType::F32, tc.dev_tc), 0.25),
        Err(CoreError::ShapeMismatch { .. })
    ));
    assert!(call(&qg, &zeros_on([2, 8], DType::F32, tc.dev_tc), f32::NAN).is_err());

    // 3. Packed ViT QKV masked attention parity + dispatch + plans + inplace + zero-dim + mixed F32 grad + boundary mask.
    let (bt, h, hd, c, sc) = (2 * nw, 6usize, 64usize, 384usize, 0.125f32);
    let qkv_c = Tensor::randn([bt, seq, 3 * c], 0.0, 0.5, &mut rng).requires_grad_();
    let vw =
        |off| qkv_c.narrow(2, off, c).unwrap().reshape([bt, seq, h, hd]).unwrap().transpose(1, 2).unwrap();
    let o_ref =
        masked_ref(&vw(0), &vw(c), &vw(2 * c), &mv, nw, (sc, false, 0, true)).reshape([bt, seq, c]).unwrap();
    let go_c = Tensor::randn([bt, seq, c], 0.0, 0.4, &mut rng);
    let gr = o_ref.backward_with(&go_c).unwrap();
    for (lbl, dev, ctx, dt, is_tc) in tc.all_runs(Some((dev_nof16, &*ctx_nof16)), true) {
        let (qg, mg, gog) =
            (leaf(&qkv_c, dev, dt), gpu_vec(mv.clone(), [nw, seq], dev, DType::F32), to_dev(&go_c, dev, dt));
        let (og, fops) =
            trace_ops(ctx, || try_vit_qkv_flash_attn_key_mask(&qg, h, &mg, sc).unwrap().unwrap());
        let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
        let tol = if dt == DType::F16 { 2e-2 } else { 5e-4 };
        close(&og, &o_ref, tol, lbl);
        check_grad(&gg, &gr, &qg, &qkv_c, tol, tol, lbl);
        if ctx.caps().shader_f16 || dt == DType::F32 {
            assert_eq!(
                (fops.len(), bops.len(), fops[0].name, bops[3].name),
                (2, 4, "vit_qkv_split", "vit_qkv_pack_bwd")
            );
            assert_eq!(bops[0].name, if is_tc { "flash_attn_bwd_d_ld_copy" } else { "flash_attn_bwd_d_ld" });
            if is_tc {
                assert_eq!(fops[1].name, "flash_attn_fwd_coop_mask_lse");
                assert_bwd_coop_ops(&bops, lbl);
            }
        }
    }
    let m_ext = gpu_vec(mv, [nw, seq], tc.dev_tc, DType::F32);
    assert_plan_replays(
        0xFA_2001,
        std::slice::from_ref(&m_ext),
        || dev_randn([bt, seq, 3 * c], 0.5, tc.dev_tc, dt, &mut rng),
        |qkv| Ok(try_vit_qkv_flash_attn_key_mask(qkv, h, &m_ext, sc)?.unwrap()),
        "vit_qkv plans",
    );
    for mut_m in [true, false] {
        let qkv = dev_randn([4, 16, 192], 0.5, tc.dev_tc, DType::F32, &mut rng).requires_grad_();
        let m = gpu_vec(rand_mask(2, 16, false, &mut rng), [2, 16], tc.dev_tc, DType::F32);
        let o = try_vit_qkv_flash_attn_key_mask(&qkv, 4, &m, 0.25).unwrap().unwrap();
        assert_modified_in_place(if mut_m { &m } else { &o }, &o.sum_all().unwrap());
    }
    let qkv0 = zeros_on([0, 16, 192], dt, tc.dev_tc).requires_grad_();
    let o0 = try_vit_qkv_flash_attn_key_mask(&qkv0, 4, &zeros_on([0, 16], DType::F32, tc.dev_tc), 0.25)
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            o0.numel(),
            o0.backward_with(&zeros_on([0, 16, 64], dt, tc.dev_tc)).unwrap().get(&qkv0).unwrap().numel()
        ),
        (0, 0)
    );

    if tc.has_f16() {
        for (lbl, dev, _, _, _) in tc.all_runs(None, true).into_iter().filter(|r| r.3 == DType::F16) {
            let q = zeros_on([1, 1, 1, 16], DType::F16, dev).requires_grad_();
            let [k, v] = [(); 2].map(|_| zeros_on([1, 1, 2, 16], DType::F16, dev).requires_grad_());
            let m = gpu_vec(vec![0.0, 0.0], [1, 2], dev, DType::F32);
            let gr = fa_mask(&q, &k, &v, &m, (0.25, false, 0, false))
                .backward_with(&gpu_vec(vec![65536.0; 16], [1, 1, 1, 16], dev, DType::F32))
                .unwrap();
            assert_eq!(gr.get(&v).unwrap().dtype(), DType::F16);
            assert!(f32s(gr.get(&v).unwrap()).iter().all(|&x| (x - 32768.0).abs() <= 1.0), "{lbl}");
            assert_all_zero(gr.get(&q).unwrap(), "mixed dQ");
            assert_all_zero(gr.get(&k).unwrap(), "mixed dK");

            let qkv = zeros_on([1, 4, 48], DType::F16, dev).requires_grad_();
            let m4 = gpu_vec(vec![0.0, 0.0, -1e9, -1e9], [1, 4], dev, DType::F32);
            let mut g4 = vec![0.0f32; 64];
            g4[..16].fill(65536.0);
            let grp = try_vit_qkv_flash_attn_key_mask(&qkv, 1, &m4, 0.25)
                .unwrap()
                .unwrap()
                .backward_with(&gpu_vec(g4, [1, 4, 16], dev, DType::F32))
                .unwrap();
            assert_eq!(grp.get(&qkv).unwrap().dtype(), DType::F16);
            for (t, row) in f32s(grp.get(&qkv).unwrap()).chunks_exact(48).enumerate() {
                let dv = if t < 2 { 32768.0 } else { 0.0 };
                assert!(
                    row[..32].iter().all(|&x| x == 0.0) && row[32..].iter().all(|&x| (x - dv).abs() <= 1.0)
                );
            }
            let u32_err = fa_mask(
                &zeros_on([1, 1, 1, 16], DType::F16, dev).requires_grad_(),
                &k,
                &v,
                &m,
                (0.25, false, 0, false),
            )
            .backward_with(&zeros_on([1, 1, 1, 16], DType::U32, dev));
            assert!(matches!(u32_err, Err(CoreError::UnsupportedDType { .. })));
        }
    }

    // Non-contiguous/offset boundary key_mask (`-1e-6`, `-MIN_POSITIVE`, `-0.0`, `+0.0`).
    let mv_b = vec![
        -1e-6,
        -f32::MIN_POSITIVE,
        -0.0,
        0.0,
        1e-6,
        42.0,
        -1e9,
        0.25,
        0.0,
        -1e-6,
        0.5,
        -f32::MIN_POSITIVE,
        -0.0,
        1.0,
        -1e-3,
        0.0,
    ];
    let mut big = vec![-999.0f32; 50];
    for (w, k) in (0..2).flat_map(|w| (0..8).map(move |k| (w, k))) {
        big[(k + 1) * 5 + (w + 2)] = mv_b[w * 8 + k];
    }
    let m_nc = gpu_vec(big, [10, 5], tc.dev_tc, DType::F32)
        .narrow(0, 1, 8)
        .unwrap()
        .narrow(1, 2, 2)
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let m_c = gpu_vec(mv_b.clone(), [2, 8], tc.dev_tc, DType::F32);
    let sc32 = 32.0f32.powf(-0.5);
    let (qc, kc, vc, oref, goc, gr) =
        mk_qkv((4, 2, 8, 8, 32), &mv_b, 2, (sc32, false, 0, true), (0.6, 0.5), &mut rng);
    let [qg, kg, vg] = [&qc, &kc, &vc].map(|t| leaf(t, tc.dev_tc, DType::F32));
    let o_nc = fa_mask(&qg, &kg, &vg, &m_nc, (sc32, false, 0, true));
    assert_eq!(f32_bits(&o_nc), f32_bits(&fa_mask(&qg, &kg, &vg, &m_c, (sc32, false, 0, true))));
    close(&o_nc, &oref, 5e-4, "boundary fwd");
    check_grads(
        &o_nc.backward_with(&to_dev(&goc, tc.dev_tc, DType::F32)).unwrap(),
        &gr,
        &[(&qg, &qc), (&kg, &kc), (&vg, &vc)],
        5e-4,
        "boundary bwd",
    );
    let qkvg = dev_randn([4, 8, 192], 0.5, tc.dev_tc, DType::F32, &mut rng).requires_grad_();
    assert_eq!(
        f32_bits(&try_vit_qkv_flash_attn_key_mask(&qkvg, 2, &m_nc, sc32).unwrap().unwrap()),
        f32_bits(&try_vit_qkv_flash_attn_key_mask(&qkvg, 2, &m_c, sc32).unwrap().unwrap())
    );
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn flash_attn_key_mask_zero_dim_poison_and_caps() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let mut rng = Rng::seed(4404);

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let q = dev_randn([2, 2, 4, 16], 0.5, dev, dt, &mut rng).requires_grad_();
        let [k0, v0] = [(); 2].map(|_| zeros_on([2, 2, 0, 16], dt, dev).requires_grad_());
        let o = fa_mask(&q, &k0, &v0, &zeros_on([2, 0], DType::F32, dev), (0.25, false, 0, false));
        assert_all_zero(&o, "z-kv O");
        let g = o.backward_with(&to_dev(&Tensor::ones([2, 2, 4, 16]), dev, dt)).unwrap();
        assert_all_zero(g.get(&q).unwrap(), "z-kv dQ");
        assert_eq!((g.get(&k0).unwrap().numel(), g.get(&v0).unwrap().numel()), (0, 0));

        let q0 = zeros_on([2, 2, 0, 16], dt, dev).requires_grad_();
        let [k4, v4] = [(); 2].map(|_| dev_randn([2, 2, 4, 16], 0.5, dev, dt, &mut rng).requires_grad_());
        let o0 = fa_mask(&q0, &k4, &v4, &zeros_on([2, 4], DType::F32, dev), (0.25, false, 0, true));
        assert_eq!(o0.dims(), &[2, 0, 2, 16]);
        let g0 = o0.backward_with(&zeros_on([2, 0, 2, 16], dt, dev)).unwrap();
        assert_eq!(g0.get(&q0).unwrap().numel(), 0);
        assert_all_zero(g0.get(&k4).unwrap(), "z-q dK");
        assert_all_zero(g0.get(&v4).unwrap(), "z-q dV");

        let [qb, kb, vb] = [(); 3].map(|_| zeros_on([0, 2, 4, 16], dt, dev).requires_grad_());
        let ob = fa_mask(&qb, &kb, &vb, &zeros_on([0, 4], DType::F32, dev), (0.25, false, 0, false));
        assert_eq!(
            (
                ob.numel(),
                ob.backward_with(&zeros_on([0, 2, 4, 16], dt, dev)).unwrap().get(&qb).unwrap().numel()
            ),
            (0, 0)
        );

        let (nw, seq, mv) = vit_window_mask(13, 13, 10, 4);
        let (qc, kc, vc, oref, goc, gr) =
            mk_qkv((nw, 2, seq, seq, 64), &mv, nw, (0.125, false, 0, true), (0.6, 0.5), &mut rng);
        let [qg, kg, vg, gog, mg] = up_qkv([&qc, &kc, &vc, &goc], &mv, [nw, seq], dev, dt);
        let og = fa_mask(&qg, &kg, &vg, &mg, (0.125, false, 0, true));
        let tol = if dt == DType::F16 { 2e-2 } else { 5e-4 };
        close(&og, &oref, tol, "poison fwd");
        check_grads(
            &og.backward_with(&gog).unwrap(),
            &gr,
            &[(&qg, &qc), (&kg, &kc), (&vg, &vc)],
            tol,
            "poison",
        );
    }

    let cdt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let [q, k, v] = [(); 3].map(|_| dev_randn([4, 2, 32, 64], 0.6, dev, cdt, &mut rng).requires_grad_());
    let qkv = dev_randn([4, 32, 384], 0.5, dev, cdt, &mut rng).requires_grad_();
    let m = gpu_vec(rand_mask(2, 32, false, &mut rng), [2, 32], dev, DType::F32);
    {
        let _c8 = SlotsCapGuard::set(Some(8));
        let o = try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, true).unwrap().unwrap();
        let g = o.backward_with(&dev_randn(o.dims(), 0.5, dev, cdt, &mut rng)).unwrap();
        assert!(g.get(&q).is_some() && g.get(&k).is_some() && g.get(&v).is_some());
        let op = try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().unwrap();
        assert!(
            op.backward_with(&dev_randn([4, 32, 128], 0.5, dev, cdt, &mut rng)).unwrap().get(&qkv).is_some()
        );
    }
    {
        let _c7 = SlotsCapGuard::set(Some(7));
        assert!(try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, false).unwrap().is_none());
        assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_none());
        assert!(
            try_flash_attn_key_mask(&q, &k.detach(), &v.detach(), &m, 0.125, false, 0, false)
                .unwrap()
                .is_some()
        );
        with_no_grad(|| assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_some()));
    }
    {
        let _c4 = SlotsCapGuard::set(Some(4));
        with_no_grad(|| {
            assert!(try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, false).unwrap().is_none());
            assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_none());
        });
    }
    if cdt == DType::F16 {
        let bytes = (4 * 2 * 32 * 64 * 2) as u64;
        let run = || try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, false).unwrap();
        {
            let _cap = PreflightCapGuard::set(bytes);
            assert!(run().is_none() && with_no_grad(run).is_some());
        }
        let _cap = PreflightCapGuard::set(2 * bytes);
        let g =
            run().unwrap().backward_with(&dev_randn([4, 2, 32, 64], 0.5, dev, DType::F32, &mut rng)).unwrap();
        assert!([&q, &k, &v].iter().all(|t| g.get(t).unwrap().dtype() == DType::F16));
    }
}
