//! Key-mask runs longer than a tile skip dead key tiles and isolate masked NaN/Inf cleanly.

use super::*;

#[test]
fn flash_attn_key_mask_dead_tiles_skip_non_finite() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4204);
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
    assert_registered(&tc.ctx_tc, "dead_tiles TC");
    assert_registered(&tc.ctx_notc, "dead_tiles non-TC");
}
