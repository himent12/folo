//! Query rows emptied by `causal + key_mask` together: non-finite rows that carry zero attention weight
//! (`K`/`V` of a future key, `Q`/`dO` of the empty query) must never reach `O`, `dQ`, `dK` or `dV`.

use super::*;

/// Which zero-weight operand holds `Inf` / `-Inf` / `NaN`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Poison {
    FutureK,
    FutureV,
    EmptyQ,
    EmptyDo,
}

/// Fill row `row(head)` of every `[n, hd]` head block with a non-finite value that varies per head.
fn poison_rows(t: &Tensor, (bh, n, hd): (usize, usize, usize), rows: std::ops::Range<usize>) -> Tensor {
    let mut v = f32s(t);
    for hi in 0..bh {
        let bad = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN][hi % 3];
        v[(hi * n + rows.start) * hd..(hi * n + rows.end) * hd].fill(bad);
    }
    Tensor::from_vec(v, t.dims()).unwrap()
}

#[test]
fn flash_attn_key_mask_causal_empty_rows_isolate_nonfinite() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4707);

    // `past_len = 0` and the first `empty` keys masked: queries `0..empty` see no key at all, and key
    // `empty` is in their future. Covers 1, 2 and 4 subgroups per workgroup (`OUTER = 16/32/64`), empty
    // rows in both epilogue halves, and the single- and double-buffered `dQ` kernels.
    for &(b, n, empty, hd) in &[
        (1usize, 2usize, 1usize, 16usize),
        (1, 16, 1, 64),
        (16, 40, 10, 64),
        (64, 40, 21, 32),
        (1, 40, 10, 128),
    ] {
        let (h, scale) = (2usize, (hd as f32).powf(-0.5));
        let dims = (b * h, n, hd);
        let mut mask_v = vec![0.0f32; n];
        mask_v[..empty].fill(-1e9);
        let [q_c, k_c, v_c] =
            [(); 3].map(|_| Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng).requires_grad_());
        let go_c = Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng);
        let o_ref = unfused_masked_attn_ref(&q_c, &k_c, &v_c, &mask_v, 1, (scale, true, 0, false));
        let gr = bwd_weighted(&o_ref, &go_c);

        for poison in [Poison::FutureK, Poison::FutureV, Poison::EmptyQ, Poison::EmptyDo] {
            let bad = |t: &Tensor, on: Poison, rows| {
                if poison == on { poison_rows(t, dims, rows) } else { t.detach() }
            };
            let q_p = bad(&q_c, Poison::EmptyQ, 0..empty);
            let k_p = bad(&k_c, Poison::FutureK, empty..empty + 1);
            let v_p = bad(&v_c, Poison::FutureV, empty..empty + 1);
            let go_p = bad(&go_c, Poison::EmptyDo, 0..empty);

            for (mname, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 2e-2) {
                let tag = format!("empty rows {poison:?} ({mname} b={b} n={n} empty={empty} hd={hd})");
                let ctx = if mname == "F16 non-TC" { &*tc.ctx_notc } else { &*tc.ctx_tc };
                let [qg, kg, vg] = [&q_p, &k_p, &v_p].map(|t| leaf(t, dev, dt));
                let mg = gpu_vec(mask_v.clone(), [1, n], dev, DType::F32);
                let og = try_flash_attn_key_mask(&qg, &kg, &vg, &mg, scale, true, 0, false).unwrap().unwrap();
                let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &to_dev(&go_p, dev, dt)));
                if is_tc {
                    assert_bwd_coop_ops(&bops, &tag);
                }

                let (o_v, dq_v) = (f32s(&og), f32s(gg.get(&qg).unwrap()));
                for hi in 0..b * h {
                    let rows = hi * n * hd..(hi * n + empty) * hd;
                    assert!(o_v[rows.clone()].iter().all(|&x| x == 0.0), "{tag}: O of an empty row, h={hi}");
                    assert!(dq_v[rows].iter().all(|&x| x == 0.0), "{tag}: dQ of an empty row, h={hi}");
                }
                // Later queries do attend to the poisoned key, so only an empty query's own `Q`/`dO` leave
                // every output and gradient equal to the clean reference.
                if matches!(poison, Poison::EmptyQ | Poison::EmptyDo) {
                    close(&og, &o_ref, tol, &format!("{tag} O"));
                    check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], tol, &tag);
                }
            }
        }
    }
    assert_registered(&tc.ctx_tc, "empty rows TC");
    assert_registered(&tc.ctx_notc, "empty rows non-TC");
}
