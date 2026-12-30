//! GPU integration tests for key-padding masked FlashAttention-2 (`folo_gpu::try_flash_attn_key_mask`):
//! forward & backward parity (F32, F16 non-TC, F16 TC, `!shader_f16`), non-divisible multi-scale ViT
//! window masks (`38×38` / `46×46`, `num_reg = 0 & 4`), zero-leakage from `Inf`/`NaN` padded keys,
//! all-masked windows, `GradScaler(65536)` safety, finite-difference grad checks, `ForwardPlans` replay,
//! `ModifiedInPlace`, zero-dim `PoisonGuard`, 8-storage-slot cap, bitwise determinism, and VRAM audit.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{set_storage_slots_cap, try_flash_attn_key_mask, try_vit_qkv_flash_attn_key_mask};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero, assert_bwd_coop_ops, assert_modified_in_place,
    assert_plan_replays, assert_registered, check_grad, check_grads, check_unscaled_grads, close, f32_bits,
    f32s, gpu_finite_diff_sampled, gpu_vec, leaf, measure_vram_delta, op_names, private_dev,
    private_no_f16_dev, to_dev, trace_ops, zeros_on,
};

struct StorageCapGuard(Option<u32>);
impl Drop for StorageCapGuard {
    fn drop(&mut self) {
        set_storage_slots_cap(self.0);
    }
}

/// Build an additive `F32` `[nw_h * nw_w, num_reg + wh * ww]` ViTDet window key-padding mask
/// (`0.0` valid, `-1e9` padded spatial key).
fn vit_window_mask(gh: usize, gw: usize, ws: usize, num_reg: usize) -> (usize, usize, Vec<f32>) {
    let (wh, ww) = (ws.min(gh), ws.min(gw));
    let (nw_h, nw_w) = (gh.div_ceil(wh), gw.div_ceil(ww));
    let (num_win, seq) = (nw_h * nw_w, num_reg + wh * ww);
    let mut m = vec![0.0f32; num_win * seq];
    for wy in 0..nw_h {
        for wx in 0..nw_w {
            let base = (wy * nw_w + wx) * seq;
            for ry in 0..wh {
                for rx in 0..ww {
                    if wy * wh + ry >= gh || wx * ww + rx >= gw {
                        m[base + num_reg + ry * ww + rx] = -1e9;
                    }
                }
            }
        }
    }
    (num_win, seq, m)
}

/// Build a deterministic per-window mask `[num_win, nkv]` ensuring every window has >= 1 valid key
/// (and when `causal`, key 0 is valid whenever `past == 0`).
fn random_window_mask(num_win: usize, nkv: usize, causal: bool, rng: &mut Rng) -> Vec<f32> {
    let mut m = vec![0.0f32; num_win * nkv];
    for w in 0..num_win {
        let mut any = false;
        for k in 0..nkv {
            let masked = w > 0 && !(causal && k == 0) && rng.next_f32() < 0.35;
            if masked {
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

/// Exact CPU reference: `Q @ K^T * scale + key_mask (+ causal mask) -> softmax -> P @ V`
/// (handles all-masked rows by zeroing weights instead of producing NaN).
fn unfused_masked_attn_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    key_mask: &[f32],
    num_win: usize,
    (scale, causal, past, bnhd): (f32, bool, usize, bool),
) -> Tensor {
    let ((b_tot, h, nq, _), (_, _, nkv, _)) = (q.dims4().unwrap(), k.dims4().unwrap());
    let b_img = b_tot / num_win;
    let mut scores = q.mul_scalar(scale).unwrap().matmul(&k.transpose(-2, -1).unwrap()).unwrap();
    let mut add_m = vec![0.0f32; b_tot * h * nq * nkv];
    let mut all_masked = vec![false; b_tot * h * nq];
    for bi in 0..b_img {
        for w in 0..num_win {
            let bt = bi * num_win + w;
            for hi in 0..h {
                for qi in 0..nq {
                    let row = (bt * h + hi) * nq + qi;
                    let mut valid = 0usize;
                    for ki in 0..nkv {
                        let c_mask = causal && ki > past + qi;
                        let km = key_mask[w * nkv + ki];
                        let k_ok = !km.is_nan() && km >= 0.0;
                        if c_mask || !k_ok {
                            add_m[row * nkv + ki] = f32::NEG_INFINITY;
                        } else {
                            valid += 1;
                        }
                    }
                    if valid == 0 {
                        all_masked[row] = true;
                        for ki in 0..nkv {
                            add_m[row * nkv + ki] = 0.0;
                        }
                    }
                }
            }
        }
    }
    scores = scores.add(&Tensor::from_vec(add_m, [b_tot, h, nq, nkv]).unwrap()).unwrap();
    let mut probs = scores.softmax(-1).unwrap();
    if all_masked.iter().any(|&x| x) {
        let keep: Vec<f32> = all_masked.into_iter().map(|am| if am { 0.0 } else { 1.0 }).collect();
        probs = probs.mul(&Tensor::from_vec(keep, [b_tot, h, nq, 1]).unwrap()).unwrap();
    }
    let out = probs.matmul(v).unwrap();
    if bnhd { out.transpose(1, 2).unwrap().contiguous().unwrap() } else { out }
}

fn bwd_weighted(o: &Tensor, go: &Tensor) -> folo_core::Grads {
    o.backward_with(go).unwrap()
}

#[test]
fn flash_attn_key_mask_parity_f32_f16_tc_nontc_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let mut rng = Rng::seed(4101);

    // 1. General shapes (diverse hd, causal + past_len, nq != nkv, multi-batch broadcast, bnhd).
    let general_cases = [
        (1usize, 1usize, 2usize, 1usize, 1usize, 16usize, false, 0usize, false),
        (2, 3, 2, 13, 13, 32, false, 0, true),
        (2, 4, 4, 36, 36, 48, false, 0, true),
        (1, 3, 4, 49, 49, 64, true, 0, false),
        (2, 2, 2, 16, 24, 64, true, 8, true),
        (1, 2, 2, 1, 40, 32, false, 0, true),
        (1, 2, 2, 40, 1, 32, false, 0, true),
        (1, 2, 2, 36, 36, 96, false, 0, true),
        (1, 2, 2, 36, 36, 128, false, 0, false),
        (1, 2, 2, 13, 13, 12, false, 0, false),
        (1, 2, 2, 13, 13, 10, true, 0, true),
        (1, 2, 2, 9, 9, 160, false, 0, false),
    ];

    for &(b_img, num_win, h, nq, nkv, hd, causal, past, bnhd) in &general_cases {
        let b_tot = b_img * num_win;
        let scale = (hd as f32).powf(-0.5);
        let mask_v = random_window_mask(num_win, nkv, causal, &mut rng);
        let q_c = Tensor::randn([b_tot, h, nq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let k_c = Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let v_c = Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (scale, causal, past, bnhd));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);

        let mut runs: Vec<(&str, _, _, DType, bool)> =
            vec![("F32", tc.dev_tc, &*tc.ctx_tc, DType::F32, false)];
        if tc.has_f16() {
            runs.push(("F16 non-TC", tc.dev_notc, &*tc.ctx_notc, DType::F16, false));
        }
        if tc.has_tc() && hd <= 128 && hd.is_multiple_of(16) {
            runs.push(("F16 TC", tc.dev_tc, &*tc.ctx_tc, DType::F16, true));
        }
        if hd == 32 || hd == 64 {
            runs.push(("!f16 F32", dev_nof16, &*ctx_nof16, DType::F32, false));
            runs.push(("!f16 F16", dev_nof16, &*ctx_nof16, DType::F16, false));
        }

        for (mname, dev, ctx, dt, is_tc) in runs {
            let tag = format!(
                "mask {mname} b={b_img}*{num_win} h={h} {nq}x{nkv} hd={hd} c={causal} p={past} bnhd={bnhd}"
            );
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let mg = gpu_vec(mask_v.clone(), [num_win, nkv], dev, DType::F32);
            let (og, fops) = trace_ops(ctx, || {
                try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, causal, past, bnhd).unwrap().unwrap()
            });
            assert_eq!(og.dtype(), dt, "{tag}: output dtype");
            if ctx.caps().shader_f16 || dt == DType::F32 {
                assert_eq!(fops.len(), 1, "{tag}: expected 1 fwd dispatch, got {:?}", op_names(&fops));
                if is_tc {
                    assert_eq!(fops[0].name, "flash_attn_fwd_coop_mask_lse", "{tag}");
                } else {
                    assert!(
                        fops[0].name.starts_with("flash_attn_fwd_scalar_mask")
                            || fops[0].name.starts_with("flash_attn_fwd_gen_mask"),
                        "{tag}: unexpected fwd op {}",
                        fops[0].name
                    );
                }
            }
            let (ft, bt) = if dt == DType::F16 { (1e-2, 2e-2) } else { (2e-4, 5e-4) };
            close(&og, &o_ref, ft, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
            if is_tc {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_d_ld"),
                    "{tag}: missing flash_attn_bwd_d_ld in {:?}",
                    op_names(&bops)
                );
                assert_bwd_coop_ops(&bops, &tag);
            }
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], bt, &tag);
        }
    }

    // 2. Real multi-scale non-divisible ViT grids (`38×38` & `46×46`, ws=10, num_reg=0 & 4, hd=64)
    //    + high-occupancy `bwd_dq_coop` (`DOUBLE_BUF=true`, `OUTER=64`) & partial gradients.
    let vit_cases = [
        (2usize, 38usize, 38usize, 10usize, 0usize, 6usize, 64usize),
        (2, 38, 38, 10, 4, 6, 64),
        (1, 46, 46, 10, 4, 6, 64),
        (2, 38, 38, 10, 4, 4, 128),
    ];
    for &(b_img, gh, gw, ws, num_reg, h, hd) in &vit_cases {
        let (num_win, seq, mask_v) = vit_window_mask(gh, gw, ws, num_reg);
        let b_tot = b_img * num_win;
        let scale = (hd as f32).powf(-0.5);
        let q_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let k_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let v_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (scale, false, 0, true));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);

        for (mname, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            let ctx = if mname == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
            let tag = format!("vit {mname} {gh}x{gw} reg={num_reg} b={b_img}*{num_win} hd={hd}");
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let mg = gpu_vec(mask_v.clone(), [num_win, seq], dev, DType::F32);
            let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, false, 0, true).unwrap().unwrap();
            close(&og, &o_ref, tol, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
            if is_tc {
                assert_bwd_coop_ops(&bops, &tag);
            }
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], tol, &tag);

            // Partial-grad dispatch audit (`dQ` only, `dK` only, `dV` only) on `38×38 reg=4 hd=64`.
            if is_tc && gh == 38 && num_reg == 4 && hd == 64 {
                let (qd, kd, vd) = (q_c.detach(), k_c.detach(), v_c.detach());
                for mode in 0..3u8 {
                    let mk = |t: &Tensor, on: bool| {
                        if on { leaf(t, dev, DType::F16) } else { to_dev(t, dev, DType::F16) }
                    };
                    let (q0, k0, v0) = (mk(&qd, mode == 0), mk(&kd, mode == 1), mk(&vd, mode == 2));
                    let o0 =
                        try_flash_attn_key_mask(&q0, &k0, &v0, &mg, scale, false, 0, true).unwrap().unwrap();
                    let (g0, pops) = trace_ops(ctx, || bwd_weighted(&o0, &gog));
                    assert_eq!(
                        (
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop"),
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
                        ),
                        (mode == 0, mode != 0),
                        "{tag} mode={mode}: {:?}",
                        op_names(&pops)
                    );
                    let (x, r) = [(&q0, &q_c), (&k0, &k_c), (&v0, &v_c)][mode as usize];
                    check_grad(&g0, &gr, x, r, 2e-2, 2e-2, &format!("{tag} mode={mode}"));
                }
            }
        }
    }

    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn flash_attn_key_mask_zero_leakage_nonfinite_all_masked_and_valid_nan() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4202);

    // 1. Padded keys containing `Inf`, `-Inf`, and `NaN` in BOTH `K` and `V`, plus `-1e9`/`-inf`/`NaN`
    //    mask entries: zero leakage into `O`, `dQ`, valid `dK`/`dV`, and exact bit-zero on masked `dK`/`dV`.
    for &(nq, nkv, hd) in &[(104usize, 104usize, 64usize), (20, 20, 32), (10, 12, 10)] {
        let (b_img, num_win, h) = (2usize, 4usize, 2usize);
        let b_tot = b_img * num_win;
        let scale = (hd as f32).powf(-0.5);
        // Window 0: all valid. Window 1: last 25% masked (`-1e9`). Window 2: odd keys masked (`-inf`/`NaN`).
        // Window 3: ALL keys masked!
        let mut mask_v = vec![0.0f32; num_win * nkv];
        let mut valid_k = vec![true; num_win * nkv];
        for k in (nkv * 3 / 4)..nkv {
            mask_v[nkv + k] = -1e9;
            valid_k[nkv + k] = false;
        }
        for k in (1..nkv).step_by(2) {
            mask_v[2 * nkv + k] = if k % 4 == 1 { f32::NEG_INFINITY } else { f32::NAN };
            valid_k[2 * nkv + k] = false;
        }
        for k in 0..nkv {
            mask_v[3 * nkv + k] = -1e9;
            valid_k[3 * nkv + k] = false;
        }

        let q_c = Tensor::randn([b_tot, h, nq, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let k_clean = Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let v_clean = Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_();
        let o_ref =
            unfused_masked_attn_ref(&q_c, &k_clean, &v_clean, &mask_v, num_win, (scale, false, 0, false));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);

        // Poison every masked key row in K and V with Inf / -Inf / NaN.
        let mut k_dirty = f32s(&k_clean);
        let mut v_dirty = f32s(&v_clean);
        for bt in 0..b_tot {
            let w = bt % num_win;
            for hi in 0..h {
                for ki in 0..nkv {
                    if !valid_k[w * nkv + ki] {
                        let base = ((bt * h + hi) * nkv + ki) * hd;
                        let bad = match (bt + hi + ki) % 3 {
                            0 => f32::INFINITY,
                            1 => f32::NEG_INFINITY,
                            _ => f32::NAN,
                        };
                        k_dirty[base..base + hd].fill(bad);
                        v_dirty[base..base + hd].fill(bad);
                    }
                }
            }
        }
        let k_bad = Tensor::from_vec(k_dirty, [b_tot, h, nkv, hd]).unwrap();
        let v_bad = Tensor::from_vec(v_dirty, [b_tot, h, nkv, hd]).unwrap();

        for (mname, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            if is_tc && !hd.is_multiple_of(16) {
                continue;
            }
            let tag = format!("poison_masked({mname} {nq}x{nkv} hd={hd})");
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_bad, dev, dt), leaf(&v_bad, dev, dt), to_dev(&go_c, dev, dt));
            let mg = gpu_vec(mask_v.clone(), [num_win, nkv], dev, DType::F32);
            let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, false, 0, false).unwrap().unwrap();
            close(&og, &o_ref, tol, &format!("{tag} O"));
            let gg = bwd_weighted(&og, &gog);
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_clean), (&vg, &v_clean)], tol, &tag);

            // Assert exact bit-zero on every masked key column in dK and dV, and exact zero on all-masked window O & dQ.
            let (o_v, dq_v, dk_v, dv_v) = (
                f32s(&og),
                f32s(gg.get(&qg).unwrap()),
                f32s(gg.get(&kg).unwrap()),
                f32s(gg.get(&vg).unwrap()),
            );
            for bt in 0..b_tot {
                let w = bt % num_win;
                for hi in 0..h {
                    if w == 3 {
                        for qi in 0..nq {
                            let base = ((bt * h + hi) * nq + qi) * hd;
                            assert!(
                                o_v[base..base + hd].iter().all(|&x| x == 0.0),
                                "{tag} all-masked O non-zero"
                            );
                            assert!(
                                dq_v[base..base + hd].iter().all(|&x| x == 0.0),
                                "{tag} all-masked dQ non-zero"
                            );
                        }
                    }
                    for ki in 0..nkv {
                        if !valid_k[w * nkv + ki] {
                            let base = ((bt * h + hi) * nkv + ki) * hd;
                            assert!(
                                dk_v[base..base + hd].iter().all(|&x| x == 0.0),
                                "{tag} masked dK[bt={bt},h={hi},k={ki}] non-zero: {:?}",
                                &dk_v[base..base + hd.min(4)]
                            );
                            assert!(
                                dv_v[base..base + hd].iter().all(|&x| x == 0.0),
                                "{tag} masked dV[bt={bt},h={hi},k={ki}] non-zero: {:?}",
                                &dv_v[base..base + hd.min(4)]
                            );
                        }
                    }
                }
            }
        }
    }

    // 2. Valid key `NaN` still propagates NaN to that window's queries and triggers `unscale_check_`.
    let (b_tot, num_win, h, n, hd) = (2usize, 2usize, 2usize, 20usize, 32usize);
    let scale = (hd as f32).powf(-0.5);
    let mut mask_v = vec![0.0f32; num_win * n];
    mask_v[n + 15..2 * n].fill(-1e9);
    let q_c = Tensor::randn([b_tot, h, n, hd], 0.0, 0.7, &mut rng);
    let mut k_v = Tensor::randn([b_tot, h, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
    k_v[0] = f32::NAN; // valid key 0 in window 0, head 0
    let k_c = Tensor::from_vec(k_v, [b_tot, h, n, hd]).unwrap();
    let v_c = Tensor::randn([b_tot, h, n, hd], 0.0, 0.7, &mut rng);
    let go_c = Tensor::randn([b_tot, h, n, hd], 0.0, 0.5, &mut rng);
    for (mname, dev, dt, _, _) in tc.parity_targets(1e-4, 2e-2) {
        let (qg, kg, vg, gog) =
            (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
        let mg = gpu_vec(mask_v.clone(), [num_win, n], dev, DType::F32);
        let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, false, 0, false).unwrap().unwrap();
        let o_v = f32s(&og);
        assert!(o_v[..n * hd].iter().all(|x| x.is_nan()), "{mname}: window 0 head 0 must be NaN");
        assert!(o_v[n * hd..].iter().all(|x| x.is_finite()), "{mname}: other heads/windows must stay finite");
        let gg = bwd_weighted(&og, &gog);
        let flag = zeros_on([1], DType::U32, dev);
        assert!(
            gg.get(&qg).unwrap().detach().to_dtype(DType::F32).unwrap().unscale_check_(1.0, &flag).unwrap()
        );
        assert_ne!(flag.to_vec::<u32>().unwrap()[0], 0, "{mname}: unscale_check_ must flag NaN");
    }
}

#[test]
fn flash_attn_key_mask_grad_scaler_fd_plans_inplace_cap_determinism_and_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4303);

    // 1. GradScaler(65536.0) AMP overflow safety on F16 non-TC & TC padded ViT windows.
    if tc.has_f16() {
        let (num_win, seq, mask_v) = vit_window_mask(18, 18, 10, 4); // 2x2=4 windows, seq=104
        let (b_tot, h, hd) = (2 * num_win, 4usize, 64usize);
        let scale = (hd as f32).powf(-0.5);
        let q_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let k_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let v_c = Tensor::randn([b_tot, h, seq, hd], 0.0, 0.8, &mut rng).requires_grad_();
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (scale, false, 0, true));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.05, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);

        let mut scaler_runs = vec![("non-TC", tc.dev_notc, &*tc.ctx_notc, false)];
        if tc.has_tc() {
            scaler_runs.push(("TC", tc.dev_tc, &*tc.ctx_tc, true));
        }
        for (lbl, dev, ctx, is_tc) in scaler_runs {
            let [q16, k16, v16] = [&q_c, &k_c, &v_c].map(|t| leaf(t, dev, DType::F16));
            let mg = gpu_vec(mask_v.clone(), [num_win, seq], dev, DType::F32);
            let o16 = try_flash_attn_key_mask(&q16, &k16, &v16, &mg, scale, false, 0, true).unwrap().unwrap();
            let (gs, bops) = trace_ops(ctx, || {
                o16.backward_with(&to_dev(&go_c.mul_scalar(65536.0).unwrap(), dev, DType::F16)).unwrap()
            });
            if is_tc {
                assert_bwd_coop_ops(&bops, "GradScaler masked");
            }
            check_unscaled_grads(
                &gs,
                &gr,
                65536.0,
                &[("dq", &q16, &q_c), ("dk", &k16, &k_c), ("dv", &v16, &v_c)],
                3e-2,
                &format!("GradScaler masked {lbl}"),
            );
        }
    }

    // 2. GPU finite-difference gradient check (both non-causal ViT window & causal+past).
    for &(b_img, num_win, h, nq, nkv, hd, causal, past, bnhd) in &[
        (2usize, 3usize, 2usize, 7usize, 7usize, 16usize, false, 0usize, true),
        (1, 2, 2, 6, 8, 64, true, 2, false),
    ] {
        let (b_tot, scale) = (b_img * num_win, (hd as f32).powf(-0.5));
        let mask_v = random_window_mask(num_win, nkv, causal, &mut rng);
        let q = gpu_vec(
            Tensor::randn([b_tot, h, nq, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap(),
            [b_tot, h, nq, hd],
            tc.dev_tc,
            DType::F32,
        );
        let k = gpu_vec(
            Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap(),
            [b_tot, h, nkv, hd],
            tc.dev_tc,
            DType::F32,
        );
        let v = gpu_vec(
            Tensor::randn([b_tot, h, nkv, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap(),
            [b_tot, h, nkv, hd],
            tc.dev_tc,
            DType::F32,
        );
        let m = gpu_vec(mask_v, [num_win, nkv], tc.dev_tc, DType::F32);
        let o_shape = if bnhd { [b_tot, nq, h, hd] } else { [b_tot, h, nq, hd] };
        let w = gpu_vec(
            Tensor::randn(o_shape, 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap(),
            o_shape,
            tc.dev_tc,
            DType::F32,
        );
        gpu_finite_diff_sampled(
            &[q, k, v],
            |xs| {
                try_flash_attn_key_mask(&xs[0], &xs[1], &xs[2], &m, scale, causal, past, bnhd)
                    .unwrap()
                    .unwrap()
                    .mul(&w)
                    .unwrap()
            },
            Some(24),
            1e-2,
            &format!("fd masked hd={hd} c={causal} bnhd={bnhd}"),
        );
    }

    // 3. `ForwardPlans` bit-exact replay (F32 & F16 TC), with `key_mask` registered in `ext`.
    let (num_win, seq, mask_v) = vit_window_mask(18, 18, 10, 4);
    let (b_tot, h, hd) = (num_win, 4usize, 64usize);
    let scale = (hd as f32).powf(-0.5);
    for (dt, key) in
        [(DType::F32, 0xFA_1001u64), (if tc.has_f16() { DType::F16 } else { DType::F32 }, 0xFA_1002u64)]
    {
        let k_ext = to_dev(&Tensor::randn([b_tot, h, seq, hd], 0.0, 0.6, &mut rng), tc.dev_tc, dt);
        let v_ext = to_dev(&Tensor::randn([b_tot, h, seq, hd], 0.0, 0.6, &mut rng), tc.dev_tc, dt);
        let m_ext = gpu_vec(mask_v.clone(), [num_win, seq], tc.dev_tc, DType::F32);
        assert_plan_replays(
            key,
            &[k_ext.clone(), v_ext.clone(), m_ext.clone()],
            || to_dev(&Tensor::randn([b_tot, h, seq, hd], 0.0, 0.6, &mut rng), tc.dev_tc, dt),
            |q| Ok(try_flash_attn_key_mask(q, &k_ext, &v_ext, &m_ext, scale, false, 0, true)?.unwrap()),
            &format!("ForwardPlans masked {dt}"),
        );
    }

    // 4. `ModifiedInPlace` checks on `q`, `k`, `v`, `key_mask`, and `out`.
    for target in 0..5u8 {
        let q = leaf(&Tensor::randn([4, 2, 16, 32], 0.0, 0.5, &mut rng), tc.dev_tc, DType::F32);
        let k = leaf(&Tensor::randn([4, 2, 16, 32], 0.0, 0.5, &mut rng), tc.dev_tc, DType::F32);
        let v = leaf(&Tensor::randn([4, 2, 16, 32], 0.0, 0.5, &mut rng), tc.dev_tc, DType::F32);
        let m = gpu_vec(random_window_mask(2, 16, false, &mut rng), [2, 16], tc.dev_tc, DType::F32);
        let o = try_flash_attn_key_mask(&q, &k, &v, &m, 0.25, false, 0, false).unwrap().unwrap();
        let loss = o.sum_all().unwrap();
        let mutated = match target {
            0 => &q,
            1 => &k,
            2 => &v,
            3 => &m,
            _ => &o,
        };
        assert_modified_in_place(mutated, &loss);
    }

    // 5. 16-replay bitwise determinism across forward & backward (`O`, `dQ`, `dK`, `dV`).
    {
        let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
        let q0 = to_dev(&Tensor::randn([8, 4, 52, 64], 0.0, 0.7, &mut rng), tc.dev_tc, dt);
        let k0 = to_dev(&Tensor::randn([8, 4, 52, 64], 0.0, 0.7, &mut rng), tc.dev_tc, dt);
        let v0 = to_dev(&Tensor::randn([8, 4, 52, 64], 0.0, 0.7, &mut rng), tc.dev_tc, dt);
        let m0 = gpu_vec(random_window_mask(4, 52, false, &mut rng), [4, 52], tc.dev_tc, DType::F32);
        let go0 = to_dev(&Tensor::randn([8, 52, 4, 64], 0.0, 0.5, &mut rng), tc.dev_tc, dt);
        let run_once = || {
            let (q, k, v) =
                (q0.detach().requires_grad_(), k0.detach().requires_grad_(), v0.detach().requires_grad_());
            let o = try_flash_attn_key_mask(&q, &k, &v, &m0, 0.125, false, 0, true).unwrap().unwrap();
            let g = bwd_weighted(&o, &go0);
            (
                f32_bits(&o),
                f32_bits(g.get(&q).unwrap()),
                f32_bits(g.get(&k).unwrap()),
                f32_bits(g.get(&v).unwrap()),
            )
        };
        let first = run_once();
        for rep in 1..16 {
            assert_eq!(run_once(), first, "masked FlashAttention non-deterministic on replay {rep}");
        }
    }

    // 7. VRAM non-materialization audit: `736×736` (`B=24, num_win=25, H=6, seq=104, hd=64`, F16):
    //    Unfused `[600, 6, 104, 104]` F32 scores alone would be 155.75 MB (plus 155.75 MB probs).
    //    Fused masked FlashAttention allocates only O (~48 MB) + LSE (~1.5 MB) << 120 MB!
    if tc.has_f16() {
        let (num_win, seq, mask_v) = vit_window_mask(46, 46, 10, 4); // 25 windows, seq=104
        let (b_tot, h, hd) = (24 * num_win, 6usize, 64usize);
        let q = leaf(&Tensor::zeros([b_tot, h, seq, hd]), tc.dev_tc, DType::F16);
        let k = leaf(&Tensor::zeros([b_tot, h, seq, hd]), tc.dev_tc, DType::F16);
        let v = leaf(&Tensor::zeros([b_tot, h, seq, hd]), tc.dev_tc, DType::F16);
        let m = gpu_vec(mask_v, [num_win, seq], tc.dev_tc, DType::F32);
        let delta = measure_vram_delta(&tc.ctx_tc, || {
            try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, true).unwrap().unwrap()
        });
        let scores_bytes = (b_tot * h * seq * seq * 4) as u64; // ~155.75 MB
        assert!(
            delta < scores_bytes / 2,
            "masked FlashAttention materialized score matrix? delta={delta} vs scores_bytes={scores_bytes}"
        );
    }

    // 8. Validation & fallback checks (CPU -> None, differentiable mask -> None, bad shapes/scale -> Err).
    let q_cpu = Tensor::zeros([4, 2, 8, 16]);
    let m_cpu = Tensor::zeros([2, 8]);
    assert!(
        try_flash_attn_key_mask(&q_cpu, &q_cpu, &q_cpu, &m_cpu, 0.25, false, 0, false).unwrap().is_none()
    );
    let q_g = leaf(&q_cpu, tc.dev_tc, DType::F32);
    let m_req = leaf(&m_cpu, tc.dev_tc, DType::F32);
    assert!(try_flash_attn_key_mask(&q_g, &q_g, &q_g, &m_req, 0.25, false, 0, false).unwrap().is_none());
    let m_bad_win = zeros_on([3, 8], DType::F32, tc.dev_tc);
    assert!(matches!(
        try_flash_attn_key_mask(&q_g, &q_g, &q_g, &m_bad_win, 0.25, false, 0, false),
        Err(CoreError::InvalidShape { .. })
    ));
    let m_bad_nkv = zeros_on([2, 9], DType::F32, tc.dev_tc);
    assert!(matches!(
        try_flash_attn_key_mask(&q_g, &q_g, &q_g, &m_bad_nkv, 0.25, false, 0, false),
        Err(CoreError::ShapeMismatch { .. })
    ));
    let m_ok = zeros_on([2, 8], DType::F32, tc.dev_tc);
    assert!(try_flash_attn_key_mask(&q_g, &q_g, &q_g, &m_ok, f32::NAN, false, 0, false).is_err());

    assert_registered(&tc.ctx_tc, "key_mask TC");
    assert_registered(&tc.ctx_notc, "key_mask non-TC");
}

#[test]
fn flash_attn_key_mask_zero_dim_and_poison_guard() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let mut rng = Rng::seed(4404);
    let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        // 1. n_kv == 0, n_q > 0 -> O all zeros, dQ all zeros, dK/dV empty.
        let q = leaf(&Tensor::randn([2, 2, 4, 16], 0.0, 0.5, &mut rng), dev, dt);
        let k0 = zeros_on([2, 2, 0, 16], dt, dev).requires_grad_();
        let v0 = zeros_on([2, 2, 0, 16], dt, dev).requires_grad_();
        let m0 = zeros_on([2, 0], DType::F32, dev);
        let o = try_flash_attn_key_mask(&q, &k0, &v0, &m0, 0.25, false, 0, false).unwrap().unwrap();
        assert_all_zero(&o, "zero-kv masked O");
        let g = bwd_weighted(&o, &to_dev(&Tensor::ones([2, 2, 4, 16]), dev, dt));
        assert_all_zero(g.get(&q).unwrap(), "zero-kv masked dQ");
        assert_eq!((g.get(&k0).unwrap().numel(), g.get(&v0).unwrap().numel()), (0, 0));

        // 2. n_q == 0, n_kv > 0 -> O empty, dK and dV all zeros.
        let q0 = zeros_on([2, 2, 0, 16], dt, dev).requires_grad_();
        let k4 = leaf(&Tensor::randn([2, 2, 4, 16], 0.0, 0.5, &mut rng), dev, dt);
        let v4 = leaf(&Tensor::randn([2, 2, 4, 16], 0.0, 0.5, &mut rng), dev, dt);
        let m4 = zeros_on([2, 4], DType::F32, dev);
        let o0 = try_flash_attn_key_mask(&q0, &k4, &v4, &m4, 0.25, false, 0, true).unwrap().unwrap();
        assert_eq!(o0.dims(), &[2, 0, 2, 16]);
        let g0 = o0.backward_with(&zeros_on([2, 0, 2, 16], dt, dev)).unwrap();
        assert_eq!(g0.get(&q0).unwrap().numel(), 0);
        assert_all_zero(g0.get(&k4).unwrap(), "zero-q masked dK");
        assert_all_zero(g0.get(&v4).unwrap(), "zero-q masked dV");

        // 3. b == 0, num_win == 0 -> empty outputs & grads cleanly under PoisonGuard.
        let qb0 = zeros_on([0, 2, 4, 16], dt, dev).requires_grad_();
        let kb0 = zeros_on([0, 2, 4, 16], dt, dev).requires_grad_();
        let vb0 = zeros_on([0, 2, 4, 16], dt, dev).requires_grad_();
        let mb0 = zeros_on([0, 4], DType::F32, dev);
        let ob0 = try_flash_attn_key_mask(&qb0, &kb0, &vb0, &mb0, 0.25, false, 0, false).unwrap().unwrap();
        assert_eq!(ob0.numel(), 0);
        let gb0 = ob0.backward_with(&zeros_on([0, 2, 4, 16], dt, dev)).unwrap();
        assert_eq!(gb0.get(&qb0).unwrap().numel(), 0);

        // 4. Non-empty ragged padded shape under PoisonGuard (verifies zero uninit reads in tail/masked lanes).
        let (num_win, seq, mask_v) = vit_window_mask(13, 13, 10, 4); // 2x2=4 windows, seq=104
        let q_c = Tensor::randn([num_win, 2, seq, 64], 0.0, 0.6, &mut rng).requires_grad_();
        let k_c = Tensor::randn([num_win, 2, seq, 64], 0.0, 0.6, &mut rng).requires_grad_();
        let v_c = Tensor::randn([num_win, 2, seq, 64], 0.0, 0.6, &mut rng).requires_grad_();
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (0.125, false, 0, true));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);
        let (qg, kg, vg, gog) =
            (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
        let mg = gpu_vec(mask_v, [num_win, seq], dev, DType::F32);
        let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, 0.125, false, 0, true).unwrap().unwrap();
        let tol = if dt == DType::F16 { 2e-2 } else { 5e-4 };
        close(&og, &o_ref, tol, &format!("poison non-empty {dt} fwd"));
        let gg = bwd_weighted(&og, &gog);
        check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], tol, &format!("poison {dt}"));
    }

    with_no_grad(|| {
        let q = zeros_on([2, 2, 16, 32], DType::F32, dev);
        let m = zeros_on([2, 16], DType::F32, dev);
        assert!(try_flash_attn_key_mask(&q, &q, &q, &m, 0.25, false, 0, false).unwrap().is_some());
    });

    // 5. Storage-slot cap & decline (serialized under PoisonGuard's exclusive `TEST_LOCK.write()`):
    //    8 slots runs full fwd+bwd for both wrappers; 7 slots declines dK/dV & packed train while
    //    allowing dQ-only & no_grad; 4 slots declines even no_grad.
    let cap_dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let q = leaf(&Tensor::randn([4, 2, 32, 64], 0.0, 0.6, &mut rng), dev, cap_dt);
    let k = leaf(&Tensor::randn([4, 2, 32, 64], 0.0, 0.6, &mut rng), dev, cap_dt);
    let v = leaf(&Tensor::randn([4, 2, 32, 64], 0.0, 0.6, &mut rng), dev, cap_dt);
    let qkv = leaf(&Tensor::randn([4, 32, 3 * 128], 0.0, 0.5, &mut rng), dev, cap_dt);
    let m = gpu_vec(random_window_mask(2, 32, false, &mut rng), [2, 32], dev, DType::F32);
    {
        let _cap8 = StorageCapGuard(set_storage_slots_cap(Some(8)));
        let o = try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, true).unwrap().unwrap();
        let g = bwd_weighted(&o, &to_dev(&Tensor::randn(o.dims(), 0.0, 0.5, &mut rng), dev, cap_dt));
        assert!(g.get(&q).is_some() && g.get(&k).is_some() && g.get(&v).is_some());
        let op = try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().unwrap();
        let gp = bwd_weighted(&op, &to_dev(&Tensor::randn([4, 32, 128], 0.0, 0.5, &mut rng), dev, cap_dt));
        assert!(gp.get(&qkv).is_some());
    }
    {
        let _cap7 = StorageCapGuard(set_storage_slots_cap(Some(7)));
        assert!(try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, false).unwrap().is_none());
        assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_none());
        assert!(
            try_flash_attn_key_mask(&q, &k.detach(), &v.detach(), &m, 0.125, false, 0, false)
                .unwrap()
                .is_some()
        );
        with_no_grad(|| {
            assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_some());
        });
    }
    {
        let _cap4 = StorageCapGuard(set_storage_slots_cap(Some(4)));
        with_no_grad(|| {
            assert!(try_flash_attn_key_mask(&q, &k, &v, &m, 0.125, false, 0, false).unwrap().is_none());
            assert!(try_vit_qkv_flash_attn_key_mask(&qkv, 2, &m, 0.125).unwrap().is_none());
        });
    }
}

#[test]
fn vit_qkv_flash_attn_key_mask_parity_dispatches_plans_inplace_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let mut rng = Rng::seed(4505);

    // 1. Parity vs unfused + exact 2-fwd / 4-bwd dispatch collapse (`38×38 reg=4 hd=64`, F32, F16 non-TC,
    //    F16 TC, `!shader_f16` F32 & F16).
    let (num_win, seq, mask_v) = vit_window_mask(18, 18, 10, 4); // 4 windows, seq=104
    let (b_img, h, hd) = (2usize, 6usize, 64usize);
    let (b_tot, c) = (b_img * num_win, h * hd);
    let scale = (hd as f32).powf(-0.5);
    let qkv_c = Tensor::randn([b_tot, seq, 3 * c], 0.0, 0.5, &mut rng).requires_grad_();
    let view =
        |off| qkv_c.narrow(2, off, c).unwrap().reshape([b_tot, seq, h, hd]).unwrap().transpose(1, 2).unwrap();
    let o_ref =
        unfused_masked_attn_ref(&view(0), &view(c), &view(2 * c), &mask_v, num_win, (scale, false, 0, true))
            .reshape([b_tot, seq, c])
            .unwrap();
    let go_c = Tensor::randn([b_tot, seq, c], 0.0, 0.4, &mut rng);
    let gr = bwd_weighted(&o_ref, &go_c);

    let mut runs: Vec<(&str, _, _, DType, bool)> = vec![
        ("F32", tc.dev_tc, &*tc.ctx_tc, DType::F32, false),
        ("!f16 F32", dev_nof16, &*ctx_nof16, DType::F32, false),
        ("!f16 F16", dev_nof16, &*ctx_nof16, DType::F16, false),
    ];
    if tc.has_f16() {
        runs.push(("F16 non-TC", tc.dev_notc, &*tc.ctx_notc, DType::F16, false));
    }
    if tc.has_tc() {
        runs.push(("F16 TC", tc.dev_tc, &*tc.ctx_tc, DType::F16, true));
    }
    for (lbl, dev, ctx, dt, is_tc) in runs {
        let qkv_g = leaf(&qkv_c, dev, dt);
        let mg = gpu_vec(mask_v.clone(), [num_win, seq], dev, DType::F32);
        let gog = to_dev(&go_c, dev, dt);
        let (og, fops) =
            trace_ops(ctx, || try_vit_qkv_flash_attn_key_mask(&qkv_g, h, &mg, scale).unwrap().unwrap());
        let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
        let tol = if dt == DType::F16 { 2e-2 } else { 5e-4 };
        close(&og, &o_ref, tol, &format!("vit_qkv_mask {lbl} fwd"));
        check_grad(&gg, &gr, &qkv_g, &qkv_c, tol, tol, &format!("vit_qkv_mask {lbl} dqkv"));
        if ctx.caps().shader_f16 || dt == DType::F32 {
            assert_eq!(fops.len(), 2, "{lbl}: expected 2 fwd dispatches, got {:?}", op_names(&fops));
            assert_eq!(bops.len(), 4, "{lbl}: expected 4 bwd dispatches, got {:?}", op_names(&bops));
            assert_eq!(fops[0].name, "vit_qkv_split");
            assert_eq!(bops[0].name, "flash_attn_bwd_d_ld");
            assert_eq!(bops[3].name, "vit_qkv_pack_bwd");
            if is_tc {
                assert_eq!(fops[1].name, "flash_attn_fwd_coop_mask_lse");
                assert_bwd_coop_ops(&bops, lbl);
            }
        }
    }

    // 2. ForwardPlans bit-exact replay + ModifiedInPlace on key_mask & out + zero-dim.
    let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
    let m_ext = gpu_vec(mask_v.clone(), [num_win, seq], tc.dev_tc, DType::F32);
    assert_plan_replays(
        0xFA_2001u64,
        std::slice::from_ref(&m_ext),
        || to_dev(&Tensor::randn([b_tot, seq, 3 * c], 0.0, 0.5, &mut rng), tc.dev_tc, dt),
        |qkv| Ok(try_vit_qkv_flash_attn_key_mask(qkv, h, &m_ext, scale)?.unwrap()),
        "ForwardPlans vit_qkv_mask",
    );
    for mutate_mask in [true, false] {
        let qkv = leaf(&Tensor::randn([4, 16, 3 * 64], 0.0, 0.5, &mut rng), tc.dev_tc, DType::F32);
        let m = gpu_vec(random_window_mask(2, 16, false, &mut rng), [2, 16], tc.dev_tc, DType::F32);
        let o = try_vit_qkv_flash_attn_key_mask(&qkv, 4, &m, 0.25).unwrap().unwrap();
        let loss = o.sum_all().unwrap();
        assert_modified_in_place(if mutate_mask { &m } else { &o }, &loss);
    }
    let qkv0 = zeros_on([0, 16, 3 * 64], dt, tc.dev_tc).requires_grad_();
    let m0 = zeros_on([0, 16], DType::F32, tc.dev_tc);
    let o0 = try_vit_qkv_flash_attn_key_mask(&qkv0, 4, &m0, 0.25).unwrap().unwrap();
    assert_eq!(o0.numel(), 0);
    assert_eq!(
        o0.backward_with(&zeros_on([0, 16, 64], dt, tc.dev_tc)).unwrap().get(&qkv0).unwrap().numel(),
        0
    );

    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn flash_attn_key_mask_review_regressions_mixed_f32_grad_causal_empty_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4606);

    // 1. Mixed-dtype F32 upstream gradient overflow safety on F16 forward:
    //    `Q = K = V = 0`, 2 valid keys (+ 2 masked keys), F32 upstream seed `65536.0` on query 0
    //    exceeds F16::MAX (65504) while `dV = 0.5 * 65536.0 = 32768.0` fits cleanly in F16.
    if tc.has_f16() {
        let mut f16_devs = vec![("F16 non-TC", tc.dev_notc)];
        if tc.has_tc() {
            f16_devs.push(("F16 TC", tc.dev_tc));
        }
        for (lbl, dev) in f16_devs {
            // Standalone `try_flash_attn_key_mask`: n_q=1, n_kv=2, 2 valid keys -> dV = 32768.0.
            let q = zeros_on([1, 1, 1, 16], DType::F16, dev).requires_grad_();
            let k = zeros_on([1, 1, 2, 16], DType::F16, dev).requires_grad_();
            let v = zeros_on([1, 1, 2, 16], DType::F16, dev).requires_grad_();
            let m = gpu_vec(vec![0.0, 0.0], [1, 2], dev, DType::F32);
            let o = try_flash_attn_key_mask(&q, &k, &v, &m, 0.25, false, 0, false).unwrap().unwrap();
            let g32 = gpu_vec(vec![65536.0; 16], [1, 1, 1, 16], dev, DType::F32);
            let gr = o.backward_with(&g32).unwrap();
            let dv = f32s(gr.get(&v).unwrap());
            assert_eq!(gr.get(&v).unwrap().dtype(), DType::F16);
            assert!(
                dv.iter().all(|&x| (x - 32768.0).abs() <= 1.0),
                "{lbl} standalone mixed F32 grad dV: {dv:?}"
            );
            assert_all_zero(gr.get(&q).unwrap(), &format!("{lbl} standalone mixed dQ"));
            assert_all_zero(gr.get(&k).unwrap(), &format!("{lbl} standalone mixed dK"));

            // Packed `try_vit_qkv_flash_attn_key_mask`: seq=4 (2 valid + 2 masked), g[q=0] = 65536.0.
            let qkv = zeros_on([1, 4, 3 * 16], DType::F16, dev).requires_grad_();
            let m4 = gpu_vec(vec![0.0, 0.0, -1e9, -1e9], [1, 4], dev, DType::F32);
            let o_p = try_vit_qkv_flash_attn_key_mask(&qkv, 1, &m4, 0.25).unwrap().unwrap();
            let mut g4 = vec![0.0f32; 4 * 16];
            g4[..16].fill(65536.0);
            let g4_t = gpu_vec(g4, [1, 4, 16], dev, DType::F32);
            let gr_p = o_p.backward_with(&g4_t).unwrap();
            let dqkv = f32s(gr_p.get(&qkv).unwrap());
            assert_eq!(gr_p.get(&qkv).unwrap().dtype(), DType::F16);
            for t in 0..4 {
                let row = &dqkv[t * 48..(t + 1) * 48];
                let want_dv = if t < 2 { 32768.0 } else { 0.0 };
                assert!(row[..32].iter().all(|&x| x == 0.0), "{lbl} packed mixed dQ/dK[{t}] non-zero");
                assert!(
                    row[32..].iter().all(|&x| (x - want_dv).abs() <= 1.0),
                    "{lbl} packed mixed dV[{t}] got {:?} want {want_dv}",
                    &row[32..36]
                );
            }

            // Unsupported integer upstream grad dtype returns `Err(UnsupportedDType)`.
            let q2 = zeros_on([1, 1, 1, 16], DType::F16, dev).requires_grad_();
            let o2 = try_flash_attn_key_mask(&q2, &k, &v, &m, 0.25, false, 0, false).unwrap().unwrap();
            let g_u32 = zeros_on([1, 1, 1, 16], DType::U32, dev);
            assert!(matches!(o2.backward_with(&g_u32), Err(CoreError::UnsupportedDType { .. })));
        }
    }

    // 2. Combined `causal = true` + `key_mask` empty-row NaN guard with `V[future] = Inf`:
    //    `past_len = 0`, `mask = [-1e9, 0.0, ...]`, `V[1] = Inf` -> query 0 has zero valid non-future
    //    keys (`l == 0.0`) so `O[0]` and `dQ[0]` must be exact `0.0` (never `NaN` from `0.0 * Inf`).
    for &(n, hd) in &[(2usize, 16usize), (16, 64)] {
        let scale = (hd as f32).powf(-0.5);
        let q_c = Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng);
        let k_c = Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng);
        let mut v_v = Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap();
        for hi in 0..2 {
            let base = (hi * n + 1) * hd;
            v_v[base..base + hd].fill(f32::INFINITY);
        }
        let v_c = Tensor::from_vec(v_v, [1, 2, n, hd]).unwrap();
        let mut mask_v = vec![0.0f32; n];
        mask_v[0] = -1e9;
        let go_c = Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng);

        for (mname, dev, dt, _, _) in tc.parity_targets(1e-4, 2e-2) {
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let mg = gpu_vec(mask_v.clone(), [1, n], dev, DType::F32);
            let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, true, 0, false).unwrap().unwrap();
            let o_v = f32s(&og);
            for hi in 0..2 {
                let row0 = &o_v[hi * n * hd..hi * n * hd + hd];
                assert!(
                    row0.iter().all(|&x| x == 0.0),
                    "causal+mask empty row O ({mname} n={n} hd={hd} h={hi}): {row0:?}"
                );
            }
            let gg = bwd_weighted(&og, &gog);
            let dq_v = f32s(gg.get(&qg).unwrap());
            for hi in 0..2 {
                let row0 = &dq_v[hi * n * hd..hi * n * hd + hd];
                assert!(
                    row0.iter().all(|&x| x == 0.0),
                    "causal+mask empty row dQ ({mname} n={n} hd={hd} h={hi}): {row0:?}"
                );
            }
        }
    }

    // 3. Non-contiguous/offset `key_mask` + small negative/positive/`-0.0` mask boundary values.
    {
        let (num_win, n, h, hd) = (2usize, 8usize, 2usize, 32usize);
        let scale = (hd as f32).powf(-0.5);
        // Distinct boundary mask values: -1e-6 (masked), -MIN_POSITIVE (masked), -0.0 (valid),
        // +0.0 (valid), +1e-6 (valid), +42.0 (valid), -1e9 (masked), +0.25 (valid).
        let mask_v = vec![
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
        // Embed transposed inside a larger `[n + 2, num_win + 3]` buffer so narrow + transpose is
        // both offset and non-contiguous!
        let mut big = vec![-999.0f32; (n + 2) * (num_win + 3)];
        for w in 0..num_win {
            for k in 0..n {
                big[(k + 1) * (num_win + 3) + (w + 2)] = mask_v[w * n + k];
            }
        }
        let big_g = gpu_vec(big, [n + 2, num_win + 3], tc.dev_tc, DType::F32);
        let mask_nc = big_g.narrow(0, 1, n).unwrap().narrow(1, 2, num_win).unwrap().transpose(0, 1).unwrap();
        assert!(!mask_nc.is_contiguous());
        let mask_c = gpu_vec(mask_v.clone(), [num_win, n], tc.dev_tc, DType::F32);

        let q_c = Tensor::randn([4, h, n, hd], 0.0, 0.6, &mut rng).requires_grad_();
        let k_c = Tensor::randn([4, h, n, hd], 0.0, 0.6, &mut rng).requires_grad_();
        let v_c = Tensor::randn([4, h, n, hd], 0.0, 0.6, &mut rng).requires_grad_();
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (scale, false, 0, true));
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = bwd_weighted(&o_ref, &go_c);

        let [qg, kg, vg] = [&q_c, &k_c, &v_c].map(|t| leaf(t, tc.dev_tc, DType::F32));
        let gog = to_dev(&go_c, tc.dev_tc, DType::F32);
        let o_nc = try_flash_attn_key_mask(&qg, &kg, &vg, &mask_nc, scale, false, 0, true).unwrap().unwrap();
        let o_ct = try_flash_attn_key_mask(&qg, &kg, &vg, &mask_c, scale, false, 0, true).unwrap().unwrap();
        assert_eq!(f32_bits(&o_nc), f32_bits(&o_ct), "non-contiguous key_mask must match contiguous bitwise");
        close(&o_nc, &o_ref, 5e-4, "boundary mask fwd");
        let gg = bwd_weighted(&o_nc, &gog);
        check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], 5e-4, "boundary mask bwd");

        let qkv_g = leaf(&Tensor::randn([4, n, 3 * h * hd], 0.0, 0.5, &mut rng), tc.dev_tc, DType::F32);
        let op_nc = try_vit_qkv_flash_attn_key_mask(&qkv_g, h, &mask_nc, scale).unwrap().unwrap();
        let op_ct = try_vit_qkv_flash_attn_key_mask(&qkv_g, h, &mask_c, scale).unwrap().unwrap();
        assert_eq!(f32_bits(&op_nc), f32_bits(&op_ct), "packed non-contiguous key_mask bitwise mismatch");
    }
}
