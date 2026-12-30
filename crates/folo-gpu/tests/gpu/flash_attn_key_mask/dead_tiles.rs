//! Key masks with runs of masked keys longer than a kernel's tile: such tiles are skipped, so nothing of a
//! masked key may matter, not even `NaN` or `Inf`, and the tiles around them must still count.

use super::*;

/// `[num_win, n]` mask whose windows hide a leading, an interior, a trailing, every, and no run of keys.
fn runs_mask(n: usize) -> (usize, Vec<f32>) {
    let runs = [0..n / 2 + 3, n / 4..n - 5, n / 3..n, 0..n, 0..0];
    let mut m = vec![0.0f32; runs.len() * n];
    for (w, run) in runs.iter().enumerate() {
        m[w * n + run.start..w * n + run.end].fill(if w % 2 == 0 { -1e9 } else { f32::NEG_INFINITY });
    }
    (runs.len(), m)
}

#[test]
fn flash_attn_key_mask_skips_dead_tiles_exactly() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(3232);

    // 1, 2 and 4 subgroups per workgroup, `BC = 32` and `64`, even and odd fragment counts, ragged tails.
    for &(b_img, h, n, hd, causal, bnhd) in &[
        (1usize, 1usize, 170usize, 64usize, false, true),
        (1, 2, 200, 32, true, true),
        (2, 6, 170, 64, true, true),
        (2, 8, 200, 32, false, false),
        (1, 8, 139, 48, false, true),
        (1, 4, 139, 128, true, false),
    ] {
        let (num_win, mask_v) = runs_mask(n);
        let (b, scale) = (b_img * num_win, (hd as f32).powf(-0.5));
        let [q_c, k_c, v_c] =
            [(); 3].map(|_| Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).requires_grad_());
        let o_dims = if bnhd { [b, n, h, hd] } else { [b, h, n, hd] };
        let go_c = Tensor::randn(o_dims, 0.0, 0.5, &mut rng);
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, num_win, (scale, causal, 0, bnhd));
        let gr = bwd_weighted(&o_ref, &go_c);

        // Every masked key and value holds garbage.
        let poison = |t: &Tensor| {
            let mut x = f32s(t);
            for (row, vals) in x.chunks_exact_mut(hd).enumerate() {
                let (bh, k) = (row / n, row % n);
                if mask_v[(bh / h) % num_win * n + k] < 0.0 {
                    vals.fill([f32::NAN, f32::INFINITY, f32::NEG_INFINITY][k % 3]);
                }
            }
            Tensor::from_vec(x, t.dims()).unwrap()
        };
        let (k_p, v_p) = (poison(&k_c), poison(&v_c));

        for (mname, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
            let tag = format!("dead tiles ({mname} b={b} h={h} n={n} hd={hd} causal={causal} bnhd={bnhd})");
            let ctx = if mname == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
            let [qg, kg, vg] = [&q_c, &k_p, &v_p].map(|t| leaf(t, dev, dt));
            let mg = gpu_vec(mask_v.clone(), [num_win, n], dev, DType::F32);
            let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, causal, 0, bnhd).unwrap().unwrap();
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &to_dev(&go_c, dev, dt)));
            if is_tc {
                assert_bwd_coop_ops(&bops, &tag);
            }
            close(&og, &o_ref, tol, &format!("{tag} O"));
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], tol, &tag);
            for (nm, t) in [("dK", &kg), ("dV", &vg)] {
                for (row, vals) in f32s(gg.get(t).unwrap()).chunks_exact(hd).enumerate() {
                    let masked = mask_v[(row / n / h) % num_win * n + row % n] < 0.0;
                    assert!(!masked || vals.iter().all(|&x| x == 0.0), "{tag}: {nm} of masked row {row}");
                }
            }
        }
    }
    assert_registered(&tc.ctx_tc, "dead tiles TC");
    assert_registered(&tc.ctx_notc, "dead tiles non-TC");
}
