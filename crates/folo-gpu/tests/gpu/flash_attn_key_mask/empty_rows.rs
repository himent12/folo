//! Causal + key-mask empty query rows isolate non-finite values in `Q`/`K`/`V`/`dO`.

use super::*;

#[test]
fn flash_attn_key_mask_causal_empty_rows_isolate_non_finite() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4203);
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
}
