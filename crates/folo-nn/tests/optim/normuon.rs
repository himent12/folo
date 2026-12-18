//! NorMuon neuron-wise second-moment normalisation and Cautious MuSGD tests,
//! GPU parity checks, and convergence A/B benchmark.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor, no_grad};
use folo_nn::optim::*;
use folo_nn::*;

use crate::{
    assert_bits_eq, bits, close, f32s, grads_for, grads_map, in_threads, non_contig_pair, param, param_names,
};

fn ortho_f64(m: &[f64], rows: usize, cols: usize, ortho: MuonOrtho, geo: MuonGeoMode) -> Vec<f64> {
    let t = rows > cols;
    let (r, c) = if t { (cols, rows) } else { (rows, cols) };
    let at = |i: usize, j: usize| if t { m[j * cols + i] } else { m[i * cols + j] };
    let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-7;
    let mut x: Vec<f64> = (0..r * c).map(|k| at(k / c, k % c) / norm).collect();
    let mul = |p: &[f64], q: &[f64], n: usize, k: usize, mm: usize| {
        (0..n * mm)
            .map(|idx| (0..k).map(|l| p[(idx / mm) * k + l] * q[l * mm + idx % mm]).sum())
            .collect::<Vec<f64>>()
    };
    let lincomb = |a: &[f64], ca: f64, b: &[f64], cb: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(p, q)| ca * p + cb * q).collect()
    };
    let gram_pair = |x: &[f64]| {
        let xt: Vec<f64> = (0..c * r).map(|k| x[(k % r) * c + k / r]).collect();
        let am = mul(x, &xt, r, c, r);
        let aa = mul(&am, &am, r, r, r);
        (am, aa)
    };
    for (step, &(a, b, cc)) in ortho.schedule().iter().enumerate() {
        let (am, aa) = gram_pair(&x);
        let inv_a = if step == 0 && ortho.schatten4() {
            let al = am.iter().map(|v| v * v).sum::<f64>().sqrt().sqrt() + 1e-7 / norm;
            if al == 0.0 { 0.0 } else { 1.0 / al }
        } else {
            1.0
        };
        let (ia2, ia4) = (inv_a * inv_a, inv_a.powi(4));
        let bm = lincomb(&am, b as f64 * ia2, &aa, cc as f64 * ia4);
        x = lincomb(&x, a as f64 * inv_a, &mul(&bm, &x, r, r, c), inv_a);
    }
    let out = if t { (0..rows * cols).map(|k| x[(k % cols) * rows + k / cols]).collect() } else { x };
    let scale = if geo == MuonGeoMode::Legacy {
        muon_scale(&[rows, cols]) as f64
    } else {
        muon_scale_geo(&[rows, cols]) as f64
    };
    out.into_iter().map(|v| v * scale).collect()
}

fn normuon_f64(o: &[f64], v: &mut [f64], rows: usize, cols: usize, cfg: NorMuonConfig) -> Vec<f64> {
    let orig_norm = o.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut o_hat = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let row = &o[r * cols..(r + 1) * cols];
        let row_mean_sq = row.iter().map(|x| x * x).sum::<f64>() / (cols as f64);
        v[r] = cfg.beta2 * v[r] + (1.0 - cfg.beta2) * row_mean_sq;
        let denom = (v[r] + cfg.eps).sqrt();
        for c in 0..cols {
            o_hat[r * cols + c] = row[c] / denom;
        }
    }
    let hat_norm = o_hat.iter().map(|x| x * x).sum::<f64>().sqrt();
    let scale = orig_norm / (hat_norm + cfg.eps);
    o_hat.into_iter().map(|x| x * scale).collect()
}

fn cautious_apply_f64(p: &mut [f64], u: &[f64], ref_g: &[f64], lr: f64) {
    let n = p.len();
    let active =
        u.iter().zip(ref_g).filter(|&(&ui, &gi)| (ui > 0.0 && gi > 0.0) || (ui < 0.0 && gi < 0.0)).count();
    let step = lr * (n as f64) / (active.max(1) as f64);
    for ((pi, &ui), &gi) in p.iter_mut().zip(u).zip(ref_g) {
        if (ui > 0.0 && gi > 0.0) || (ui < 0.0 && gi < 0.0) {
            *pi -= step * ui;
        }
    }
}

fn sgd_ref_f64(p: &mut [f64], s: &mut [f64], g: &[f64], lr: f64, mu: f64, wd: f64, cautious: bool) {
    let mut d = Vec::with_capacity(p.len());
    let mut u = Vec::with_capacity(p.len());
    for ((&pi, si), &gi) in p.iter().zip(s.iter_mut()).zip(g) {
        let di = gi + wd * pi;
        *si = mu * *si + di;
        d.push(di);
        u.push(di + mu * *si);
    }
    if cautious {
        cautious_apply_f64(p, &u, &d, lr);
    } else {
        for (pi, ui) in p.iter_mut().zip(&u) {
            *pi -= lr * ui;
        }
    }
}

#[test]
fn normuon_and_cautious_musgd_match_f64_reference_and_disabled_is_bit_exact() {
    // 1. Disabled NorMuon (default) keeps contract JSON and state_tensors 100% byte-identical.
    let w_a = Tensor::from_slice(&[0.3f32, -0.2, 0.5, 0.1, 0.4, -0.6], [2, 3]).unwrap().requires_grad_();
    let w_b = Tensor::from_slice(&[0.3f32, -0.2, 0.5, 0.1, 0.4, -0.6], [2, 3]).unwrap().requires_grad_();
    let mut opt_a =
        MuSgd::new(vec![ParamGroup::new("decay", vec![("w".into(), w_a.clone())]).lr(0.05).momentum(0.9)])
            .unwrap();
    let mut opt_b =
        MuSgd::new(vec![ParamGroup::new("decay", vec![("w".into(), w_b.clone())]).lr(0.05).momentum(0.9)])
            .unwrap()
            .with_norm_mode(MuonNormMode::None)
            .unwrap();
    let contract_json = serde_json::to_string(&opt_a.contract()).unwrap();
    assert!(!contract_json.contains("muon_norm") && !contract_json.contains("cautious"));
    assert_eq!(contract_json, serde_json::to_string(&opt_b.contract()).unwrap());
    assert_eq!(param_names(&opt_a.state_tensors().unwrap()), ["w.momentum_buffer", "w.muon_buffer"]);
    let g_step = [0.2f32, -0.3, 0.1, 0.4, -0.1, 0.25];
    opt_a.step(&grads_for(&w_a, &g_step)).unwrap();
    opt_b.step(&grads_for(&w_b, &g_step)).unwrap();
    assert_bits_eq(&w_a, &w_b, "disabled normuon bit-exact");

    // 2. Reference verification across (normuon, cautious, weights, ortho).
    for (use_normuon, cautious, weights, ortho) in [
        (true, false, MuSgdWeights::default(), MuonOrtho::Polar4),
        (true, false, MuSgdWeights { muon: 1.0, sgd: 0.0 }, MuonOrtho::Ns5),
        (false, true, MuSgdWeights::default(), MuonOrtho::Polar4),
        (true, true, MuSgdWeights { muon: 0.5, sgd: 0.5 }, MuonOrtho::Polar4),
        (true, true, MuSgdWeights { muon: 1.0, sgd: 0.0 }, MuonOrtho::Polar5),
    ] {
        let w = Tensor::from_slice(&[0.3f32, -0.2, 0.5, 0.1, 0.4, -0.6], [2, 3]).unwrap().requires_grad_();
        let bn = param(&[1.0, 0.9]);
        let (lr, mu, wd) = (0.04f64, 0.9f64, 0.01f64);
        let groups = vec![
            ParamGroup::new("decay", vec![("w".into(), w.clone())])
                .lr(lr)
                .momentum(mu)
                .weight_decay(wd)
                .cautious(cautious),
            ParamGroup::new("bn", vec![("bn".into(), bn.clone())]).lr(lr).momentum(mu).cautious(cautious),
        ];
        let mut opt = MuSgd::with_ortho(groups, weights, ortho).unwrap();
        let cfg = NorMuonConfig::new(0.95);
        if use_normuon {
            opt = opt.with_normuon(0.95).unwrap();
        }
        let gw = [
            [1.2f32, -0.9, 0.8, 0.02, -0.01, 0.03],
            [-0.4, 0.5, -0.3, 0.05, 0.04, -0.02],
            [0.1, -0.2, 0.15, -0.03, 0.02, 0.01],
        ];
        let gb = [[0.5f32, -0.25], [-0.3, 0.4], [0.2, -0.1]];
        let to_f64 = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
        let (mut rw, mut rb) = (to_f64(&f32s(&w)), to_f64(&f32s(&bn)));
        let (mut mw, mut sw, mut sb, mut vw) = (vec![0.0; 6], vec![0.0; 6], vec![0.0; 2], vec![0.0; 2]);

        for k in 0..3 {
            let g_w = Tensor::from_slice(&gw[k], [2, 3]).unwrap();
            let g_b = Tensor::from_slice(&gb[k], [2]).unwrap();
            opt.step(&grads_map(&[(&w, g_w), (&bn, g_b)])).unwrap();

            let gw64 = to_f64(&gw[k]);
            for (mi, gi) in mw.iter_mut().zip(&gw64) {
                *mi = mu * *mi + (1.0 - mu) * gi;
            }
            let u: Vec<f64> = mw.iter().zip(&gw64).map(|(mi, gi)| mu * mi + (1.0 - mu) * gi).collect();
            let mut o = ortho_f64(&u, 2, 3, ortho, MuonGeoMode::Legacy);
            if use_normuon {
                o = normuon_f64(&o, &mut vw, 2, 3, cfg);
            }
            if cautious {
                cautious_apply_f64(&mut rw, &o, &gw64, weights.muon * lr);
            } else {
                for (pi, oi) in rw.iter_mut().zip(&o) {
                    *pi -= weights.muon * lr * oi;
                }
            }
            sgd_ref_f64(&mut rw, &mut sw, &gw64, weights.sgd * lr, mu, wd, cautious);
            sgd_ref_f64(&mut rb, &mut sb, &to_f64(&gb[k]), lr, mu, 0.0, cautious);

            close(&f32s(&w), &rw, 2e-4);
            close(&f32s(&bn), &rb, 1e-5);
            if use_normuon {
                close(&f32s(opt.normuon_buffer(0, 0).unwrap()), &vw, 1e-5);
            } else {
                assert!(opt.normuon_buffer(0, 0).is_none());
            }
        }
    }
}

#[test]
fn normuon_and_cautious_contract_state_resume_and_error_guards() {
    let mk_run = |norm: MuonNormMode, cautious: bool| {
        let mut rng = Rng::seed(42);
        let w = Tensor::randn([4, 3, 3, 3], 0.0, 0.2, &mut rng).requires_grad_();
        let fc = Tensor::randn([6, 4], 0.0, 0.2, &mut rng).requires_grad_();
        let b = Tensor::randn([6], 0.0, 0.1, &mut rng).requires_grad_();
        let groups = vec![
            ParamGroup::new(
                "decay",
                vec![("conv.weight".into(), w.clone()), ("fc.weight".into(), fc.clone())],
            )
            .lr(0.03)
            .momentum(0.9)
            .weight_decay(5e-4)
            .cautious(cautious),
            ParamGroup::new("bias", vec![("fc.bias".into(), b.clone())])
                .lr(0.03)
                .momentum(0.9)
                .cautious(cautious),
        ];
        let opt = MuSgd::with_weights(groups, MuSgdWeights { muon: 0.5, sgd: 0.5 })
            .unwrap()
            .with_norm_mode(norm)
            .unwrap();
        (opt, vec![w, fc, b])
    };

    for (norm, cautious) in [
        (MuonNormMode::NorMuon(NorMuonConfig::default()), false),
        (MuonNormMode::None, true),
        (MuonNormMode::NorMuon(NorMuonConfig::new(0.9).eps(1e-8)), true),
    ] {
        let (mut orig, orig_ps) = mk_run(norm, cautious);
        let mut rng = Rng::seed(101);
        for _ in 0..4 {
            let gs: Vec<(&Tensor, Tensor)> =
                orig_ps.iter().map(|p| (p, Tensor::randn(p.shape().clone(), 0.0, 0.25, &mut rng))).collect();
            orig.step(&grads_map(&gs)).unwrap();
        }

        // Snapshot contract & state tensors.
        let c = orig.contract();
        let json = serde_json::to_string(&c).unwrap();
        let parsed: OptimContract = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, c);
        if norm.is_none() {
            assert!(!json.contains("muon_norm"));
        } else {
            assert!(json.contains("\"muon_norm\"") && json.contains("\"normuon\""));
        }
        let st_vec = orig.state_tensors().unwrap();
        let has_v = st_vec.iter().any(|(n, _)| n.ends_with(".normuon_v"));
        assert_eq!(has_v, !norm.is_none());
        let st_map: HashMap<String, Tensor> = st_vec.into_iter().collect();

        // Resume into a fresh default MuSgd (starting from disabled NorMuon + non-cautious).
        let (mut resumed, res_ps) = mk_run(MuonNormMode::None, false);
        {
            let _g = no_grad();
            for (dst, src) in res_ps.iter().zip(&orig_ps) {
                dst.copy_from(&src.detach()).unwrap();
            }
        }
        resumed.apply_contract(&parsed).unwrap();
        resumed.load_state(parsed.step, &st_map).unwrap();
        assert_eq!((resumed.norm_mode(), resumed.groups()[0].cautious), (norm, cautious));

        // 4 more identical steps -> bit-exact match!
        for _ in 0..4 {
            let g_vals: Vec<Tensor> =
                orig_ps.iter().map(|p| Tensor::randn(p.shape().clone(), 0.0, 0.25, &mut rng)).collect();
            let g_orig: Vec<(&Tensor, Tensor)> = orig_ps.iter().zip(g_vals.iter().cloned()).collect();
            let g_res: Vec<(&Tensor, Tensor)> = res_ps.iter().zip(g_vals).collect();
            orig.step(&grads_map(&g_orig)).unwrap();
            resumed.step(&grads_map(&g_res)).unwrap();
        }
        for (a, b) in orig_ps.iter().zip(&res_ps) {
            assert_bits_eq(a, b, "resumed param bit-exact");
        }
        for ((na, ta), (nb, tb)) in
            orig.state_tensors().unwrap().iter().zip(resumed.state_tensors().unwrap().iter())
        {
            assert_eq!(na, nb);
            assert_bits_eq(ta, tb, na);
        }
    }

    // Error guards: invalid normuon_v shape/missing, non-MuSgd contract rejection, clearing buffers on disable.
    let (mut opt, ps) = mk_run(MuonNormMode::NorMuon(NorMuonConfig::default()), true);
    let g_step: Vec<(&Tensor, Tensor)> = ps.iter().map(|p| (p, Tensor::ones(p.shape().clone()))).collect();
    opt.step(&grads_map(&g_step)).unwrap();
    let mut bad_st: HashMap<String, Tensor> = opt.state_tensors().unwrap().into_iter().collect();
    bad_st.remove("conv.weight.normuon_v");
    assert!(opt.load_state(1, &bad_st).is_err());
    bad_st.insert("conv.weight.normuon_v".into(), Tensor::zeros([99]));
    assert!(opt.load_state(1, &bad_st).is_err());
    // Step 0 with empty map succeeds and zero-initialises.
    opt.load_state(0, &HashMap::new()).unwrap();
    assert_eq!(f32s(opt.normuon_buffer(0, 0).unwrap()), vec![0.0; 4]);

    // Disabling NorMuon clears buffers from state_tensors.
    opt.set_norm_mode(MuonNormMode::None).unwrap();
    assert!(opt.normuon_buffer(0, 0).is_none());
    assert!(!opt.state_tensors().unwrap().iter().any(|(n, _)| n.ends_with(".normuon_v")));

    // Non-MuSgd contract rejects muon_norm.
    let mut sgd = Sgd::new(vec![ParamGroup::new("decay", vec![("w".into(), param(&[1.0, 2.0]))])]).unwrap();
    let mut bad_c = sgd.contract();
    bad_c.muon_norm = Some(MuonNormMode::NorMuon(NorMuonConfig::default()));
    assert!(sgd.apply_contract(&bad_c).is_err());

    // Invalid beta2 rejected without mutating existing state.
    let prev_lr = opt.groups()[0].base_lr;
    let mut bad_m = opt.contract();
    bad_m.groups[0].lr = 0.77;
    bad_m.muon_norm = Some(MuonNormMode::NorMuon(NorMuonConfig { beta2: 1.0, eps: 1e-10 }));
    assert!(opt.apply_contract(&bad_m).is_err() && opt.groups()[0].base_lr == prev_lr);
}

#[test]
fn cautious_musgd_lyapunov_descent_non_contig_parallel_and_edge_cases() {
    // 1. Lyapunov descent: momentum opposes current gradient on most coordinates.
    let mk_pair = |cautious: bool| {
        let w = Tensor::zeros([2, 3]).requires_grad_();
        let opt = MuSgd::with_weights(
            vec![
                ParamGroup::new("decay", vec![("w".into(), w.clone())])
                    .lr(0.1)
                    .momentum(0.95)
                    .nesterov(false)
                    .cautious(cautious),
            ],
            MuSgdWeights { muon: 1.0, sgd: 0.0 },
        )
        .unwrap();
        (w, opt)
    };
    let (wc, mut oc) = mk_pair(true);
    let (ws, mut os) = mk_pair(false);
    let g1 = Tensor::from_slice(&[10.0f32, 0.0, 0.0, 0.0, 10.0, 10.0], [2, 3]).unwrap();
    let g2 = Tensor::from_slice(&[-1.0f32, 0.0, 0.0, 0.0, -1.0, 0.5], [2, 3]).unwrap();
    oc.step(&grads_map(&[(&wc, g1.clone())])).unwrap();
    os.step(&grads_map(&[(&ws, g1)])).unwrap();
    let (bc, bs) = (f32s(&wc), f32s(&ws));
    oc.step(&grads_map(&[(&wc, g2.clone())])).unwrap();
    os.step(&grads_map(&[(&ws, g2.clone())])).unwrap();
    let (ac, as_) = (f32s(&wc), f32s(&ws));
    let g2v = f32s(&g2);
    let dot = |before: &[f32], after: &[f32]| -> f64 {
        before.iter().zip(after).zip(&g2v).map(|((&b, &a), &g)| (a - b) as f64 * g as f64).sum()
    };
    // Cautious Muon guarantees <g, Δp> <= 0 (descent), whereas plain Muon can ascend!
    assert!(dot(&bc, &ac) < 0.0, "cautious muon must descend: {}", dot(&bc, &ac));
    assert!(dot(&bs, &as_) > 0.0, "plain muon overshoots: {}", dot(&bs, &as_));

    // 2. Contiguous fast path matches non-contiguous generic path bitwise for Cautious MuSGD.
    let vals: Vec<f32> = (0..6).map(|i| i as f32 * 0.3 - 0.7).collect();
    let (fast, slow) = non_contig_pair(&vals, 2, 3);
    let g_a = Tensor::from_slice(&[0.5f32, -0.4, 0.3, -0.2, 0.6, -0.1], [2, 3]).unwrap();
    let g_b = Tensor::from_slice(&[-0.1f32, 0.2, -0.05, 0.15, -0.2, 0.3], [2, 3]).unwrap();
    let mk_c = |t: &Tensor| {
        MuSgd::with_weights(
            vec![
                ParamGroup::new("decay", vec![("w".into(), t.clone())])
                    .lr(0.05)
                    .momentum(0.9)
                    .weight_decay(0.01)
                    .cautious(true),
            ],
            MuSgdWeights { muon: 0.5, sgd: 0.5 },
        )
        .unwrap()
    };
    let (mut of, mut oslow) = (mk_c(&fast), mk_c(&slow));
    for g in [&g_a, &g_b, &g_a] {
        of.step(&grads_map(&[(&fast, g.clone())])).unwrap();
        oslow.step(&grads_map(&[(&slow, g.clone())])).unwrap();
        assert_bits_eq(&fast, &slow, "cautious musgd non-contig");
    }

    // 3. Edge cases: all-zero active mask, tiny grads, empty tensor, depthwise GeoMuon + NorMuon + Cautious.
    let w_zero = Tensor::from_slice(&[1.0f32, -1.0, 0.5, -0.5], [2, 2]).unwrap().requires_grad_();
    let mut oz = MuSgd::with_weights(
        vec![
            ParamGroup::new("decay", vec![("w".into(), w_zero.clone())])
                .lr(0.1)
                .momentum(0.95)
                .nesterov(false)
                .cautious(true),
        ],
        MuSgdWeights { muon: 1.0, sgd: 0.0 },
    )
    .unwrap();
    oz.step(&grads_map(&[(&w_zero, Tensor::from_slice(&[10.0f32, 0.0, 0.0, 10.0], [2, 2]).unwrap())]))
        .unwrap();
    let mid = bits(&w_zero);
    oz.step(&grads_map(&[(&w_zero, Tensor::from_slice(&[-0.01f32, 0.0, 0.0, -0.01], [2, 2]).unwrap())]))
        .unwrap();
    assert_eq!(bits(&w_zero), mid, "active == 0 leaves weights untouched");

    let w_empty = Tensor::zeros([0, 4]).requires_grad_();
    MuSgd::new(vec![ParamGroup::new("decay", vec![("e".into(), w_empty.clone())]).cautious(true)])
        .unwrap()
        .with_normuon(0.95)
        .unwrap()
        .step(&grads_map(&[(&w_empty, Tensor::zeros([0, 4]))]))
        .unwrap();

    // Depthwise GeoMuon + NorMuon + Cautious.
    let dw = Tensor::randn([8, 1, 3, 3], 0.0, 0.2, &mut Rng::seed(7)).requires_grad_();
    let mut odw = MuSgd::with_ortho_and_geo(
        vec![
            ParamGroup::new("decay", vec![("dw".into(), dw.clone())])
                .with_depthwise(vec![true])
                .lr(0.05)
                .momentum(0.9)
                .cautious(true),
        ],
        MuSgdWeights { muon: 0.5, sgd: 0.5 },
        MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap()
    .with_normuon(0.95)
    .unwrap();
    for s in 0..3 {
        let g = Tensor::randn([8, 1, 3, 3], 0.0, 0.3, &mut Rng::seed(20 + s));
        odw.step(&grads_map(&[(&dw, g)])).unwrap();
    }
    assert!(f32s(&dw).iter().all(|v| v.is_finite()));

    // 4. Parallel CPU path (>= 65_536 elements, 4 threads vs 1 thread) is bit-exact for weights and EMAs.
    let mut rng = Rng::seed(88);
    let make_big = |r: &mut Rng| -> Vec<(String, Tensor)> {
        (0..4)
            .map(|i| (format!("w{i}"), Tensor::randn([32, 64, 3, 3], 0.0, 0.2, r).requires_grad_()))
            .collect()
    };
    let ps_par = make_big(&mut rng);
    assert!(ps_par.iter().map(|(_, t)| t.numel()).sum::<usize>() >= 65_536);
    let ps_ser: Vec<(String, Tensor)> = ps_par
        .iter()
        .map(|(n, t)| (n.clone(), Tensor::from_vec(f32s(t), t.shape().clone()).unwrap().requires_grad_()))
        .collect();
    let mk_big = |ps: Vec<(String, Tensor)>| {
        MuSgd::with_weights(
            vec![ParamGroup::new("decay", ps).lr(0.02).momentum(0.9).weight_decay(5e-4).cautious(true)],
            MuSgdWeights { muon: 0.5, sgd: 0.5 },
        )
        .unwrap()
        .with_normuon(0.95)
        .unwrap()
    };
    let (mut opar, mut oser) = (mk_big(ps_par.clone()), mk_big(ps_ser.clone()));
    for _ in 0..2 {
        let (mut gp, mut gs) = (Grads::default(), Grads::default());
        for ((_, tp), (_, ts)) in ps_par.iter().zip(&ps_ser) {
            let gv = Tensor::randn(tp.shape().clone(), 0.0, 0.1, &mut rng);
            gp.insert(tp, gv.clone());
            gs.insert(ts, gv);
        }
        in_threads(4, || opar.step(&gp).unwrap());
        in_threads(1, || oser.step(&gs).unwrap());
    }
    for (i, ((n, tp), (_, ts))) in ps_par.iter().zip(&ps_ser).enumerate() {
        assert_bits_eq(tp, ts, n);
        assert_bits_eq(
            opar.normuon_buffer(0, i).unwrap(),
            oser.normuon_buffer(0, i).unwrap(),
            &format!("{n}.normuon_v"),
        );
    }

    // 5. Cautious MuSGD when parameter b's gradient aliases parameter a (which flips sign on update)
    // matches an equivalent run with disjoint gradient tensors bit-for-bit.
    let a_vals =
        vec![0.1f32, 0.2, 0.15, 0.25, 0.05, 0.1, 0.2, 0.15, 0.12, 0.08, 0.18, 0.22, 0.09, 0.11, 0.16, 0.14];
    let b_vals = vec![-0.3f32; 16];
    let ga_vals = vec![1.0f32; 16];
    let a_alias = Tensor::from_vec(a_vals.clone(), [4, 4]).unwrap().requires_grad_();
    let b_alias = Tensor::from_vec(b_vals.clone(), [4, 4]).unwrap().requires_grad_();
    let a_disj = Tensor::from_vec(a_vals.clone(), [4, 4]).unwrap().requires_grad_();
    let b_disj = Tensor::from_vec(b_vals, [4, 4]).unwrap().requires_grad_();
    let mk_alias = |a: Tensor, b: Tensor| {
        MuSgd::with_weights(
            vec![
                ParamGroup::new("decay", vec![("a".into(), a), ("b".into(), b)])
                    .lr(0.8)
                    .momentum(0.0)
                    .cautious(true),
            ],
            MuSgdWeights { muon: 1.0, sgd: 0.0 },
        )
        .unwrap()
        .with_normuon(0.95)
        .unwrap()
    };
    let mut o_alias = mk_alias(a_alias.clone(), b_alias.clone());
    let mut o_disj = mk_alias(a_disj.clone(), b_disj.clone());
    let mut g_alias = Grads::default();
    g_alias.insert(&a_alias, Tensor::from_vec(ga_vals.clone(), [4, 4]).unwrap());
    g_alias.insert(&b_alias, a_alias.clone()); // aliases writable parameter a
    let mut g_disj = Grads::default();
    g_disj.insert(&a_disj, Tensor::from_vec(ga_vals, [4, 4]).unwrap());
    g_disj.insert(&b_disj, Tensor::from_vec(a_vals, [4, 4]).unwrap());
    o_alias.step(&g_alias).unwrap();
    o_disj.step(&g_disj).unwrap();
    // Confirm parameter a actually flipped sign so the alias hazard was exercised.
    assert!(f32s(&a_alias).iter().any(|&v| v < 0.0));
    assert_bits_eq(&a_alias, &a_disj, "aliased a");
    assert_bits_eq(&b_alias, &b_disj, "aliased b");
}

#[test]
fn normuon_cautious_musgd_gpu_parity() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let Ok(dev) = folo_gpu::init() else { return };
    eprintln!("[gpu_parity] running on adapter: {:?}", ctx.summary());

    for (norm, cautious, geo) in [
        (MuonNormMode::NorMuon(NorMuonConfig::default()), false, MuonGeoMode::Legacy),
        (MuonNormMode::None, true, MuonGeoMode::Legacy),
        (MuonNormMode::NorMuon(NorMuonConfig::default()), true, MuonGeoMode::Legacy),
        (MuonNormMode::NorMuon(NorMuonConfig::default()), true, MuonGeoMode::Geo),
    ] {
        let mut rng = Rng::seed(2026);
        let shapes: [&[usize]; 5] = [&[16, 8, 3, 3], &[24, 12], &[12, 16], &[16, 1, 3, 3], &[16]];
        let cpu_ps: Vec<Tensor> =
            shapes.iter().map(|s| Tensor::rand_uniform(*s, -0.4, 0.4, &mut rng).requires_grad_()).collect();
        let gpu_ps: Vec<Tensor> =
            cpu_ps.iter().map(|t| t.detach().to_device(dev).unwrap().requires_grad_()).collect();
        let mk = |ps: &[Tensor]| {
            let g0 =
                ParamGroup::new("decay", vec![("c0".into(), ps[0].clone()), ("l0".into(), ps[1].clone())])
                    .lr(0.02)
                    .momentum(0.9)
                    .weight_decay(5e-4)
                    .cautious(cautious);
            let mut g1 = ParamGroup::new(
                "decay.cls",
                vec![("l1".into(), ps[2].clone()), ("dw".into(), ps[3].clone())],
            )
            .lr(0.05)
            .momentum(0.9)
            .weight_decay(5e-4)
            .cautious(cautious);
            if geo == MuonGeoMode::Geo {
                g1 = g1.with_depthwise(vec![false, true]);
            }
            let g2 = ParamGroup::new("bn", vec![("bn".into(), ps[4].clone())])
                .lr(0.02)
                .momentum(0.9)
                .cautious(cautious);
            MuSgd::with_ortho_and_geo(
                vec![g0, g1, g2],
                MuSgdWeights { muon: 0.5, sgd: 0.5 },
                MuonOrtho::Polar4,
                geo,
            )
            .unwrap()
            .with_norm_mode(norm)
            .unwrap()
        };
        let (mut oc, mut og) = (mk(&cpu_ps), mk(&gpu_ps));
        for _ in 0..4 {
            let (mut gc, mut gg) = (Grads::default(), Grads::default());
            for (pc, pg) in cpu_ps.iter().zip(&gpu_ps) {
                let g = Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, &mut rng);
                gc.insert(pc, g.clone());
                gg.insert(pg, g.to_device(dev).unwrap());
            }
            oc.step(&gc).unwrap();
            og.step(&gg).unwrap();
        }
        for (i, (pc, pg)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
            let want: Vec<f64> = f32s(pc).into_iter().map(f64::from).collect();
            close(&f32s(pg), &want, 2e-3);
            if !norm.is_none() && i < 4 {
                let (gi, pi) = if i < 2 { (0, i) } else { (1, i - 2) };
                let vc: Vec<f64> =
                    f32s(oc.normuon_buffer(gi, pi).unwrap()).into_iter().map(f64::from).collect();
                close(&f32s(og.normuon_buffer(gi, pi).unwrap()), &vc, 1e-3);
            }
        }
        if !norm.is_none() {
            og.to_device(folo_core::Device::Cpu).unwrap();
            assert!(og.normuon_buffer(0, 0).unwrap().device().is_cpu());
            og.to_device(dev).unwrap();
            assert_eq!(og.normuon_buffer(0, 0).unwrap().device(), dev);
        }
    }
}

/// Helper for the convergence A/B benchmark: small 2-layer SiLU MLP proxy task with
/// heavily imbalanced target/feature scales across output neurons (simulating multi-scale
/// objectness/box/class heads where dominant channels drown out under-utilised channels).
fn run_convergence_ab(steps: usize, verbose: bool) -> Vec<(&'static str, f64, f64)> {
    let (batch, in_d, hid_d, out_d) = (32usize, 16, 48, 16);
    let mut data_rng = Rng::seed(20250549);
    // Anisotropic input features + heavily skewed per-output-neuron scales (16x spread: 4.0 vs 0.25).
    let x_raw = Tensor::randn([batch, in_d], 0.0, 1.0, &mut data_rng);
    let mut feat_scale = vec![1.0f32; in_d];
    for (j, s) in feat_scale.iter_mut().enumerate() {
        *s = 10.0f32.powf((j as f32) / (in_d as f32) - 0.5);
    }
    let x = x_raw.mul(&Tensor::from_vec(feat_scale, [1, in_d]).unwrap()).unwrap();
    let teacher_w1 = Tensor::randn([hid_d, in_d], 0.0, 0.35, &mut data_rng);
    let teacher_w2 = Tensor::randn([out_d, hid_d], 0.0, 0.35, &mut data_rng);
    let mut out_scale = vec![1.0f32; out_d];
    for (i, s) in out_scale.iter_mut().enumerate() {
        *s = if i < 4 { 4.0 } else { 0.25 };
    }
    let scale_t = Tensor::from_vec(out_scale, [1, out_d]).unwrap();
    let y_target = x
        .matmul(&teacher_w1.t().unwrap().contiguous().unwrap())
        .unwrap()
        .silu()
        .unwrap()
        .matmul(&teacher_w2.t().unwrap().contiguous().unwrap())
        .unwrap()
        .mul(&scale_t)
        .unwrap()
        .detach();

    let init_w1 = f32s(&Tensor::randn([hid_d, in_d], 0.0, 0.15, &mut Rng::seed(7)));
    let init_b1 = vec![0.0f32; hid_d];
    let init_w2 = f32s(&Tensor::randn([out_d, hid_d], 0.0, 0.15, &mut Rng::seed(8)));
    let init_b2 = vec![0.0f32; out_d];

    let configs: [(&str, u8); 4] = [("AdamW", 0), ("MuSgd", 1), ("NorMuon", 2), ("Cautious NorMuon", 3)];
    let mut results = Vec::new();
    for (label, kind) in configs {
        let l1 = Linear::from_tensors(
            Tensor::from_vec(init_w1.clone(), [hid_d, in_d]).unwrap().requires_grad_(),
            Some(Tensor::from_vec(init_b1.clone(), [hid_d]).unwrap().requires_grad_()),
        )
        .unwrap();
        let l2 = Linear::from_tensors(
            Tensor::from_vec(init_w2.clone(), [out_d, hid_d]).unwrap().requires_grad_(),
            Some(Tensor::from_vec(init_b2.clone(), [out_d]).unwrap().requires_grad_()),
        )
        .unwrap();
        let net = Sequential::new().push_named("l1", l1).push(Activation::Silu).push_named("l2", l2);
        let sg = StandardGroups::from_module(&net);
        let mut opt: Box<dyn Optimizer> = match kind {
            0 => Box::new(AdamW::new(sg.into_groups(0.03, 0.9, 1e-4)).unwrap()),
            1 => Box::new(
                MuSgd::with_weights(sg.into_groups(0.06, 0.9, 1e-4), MuSgdWeights { muon: 0.5, sgd: 0.5 })
                    .unwrap(),
            ),
            2 => Box::new(
                MuSgd::with_weights(sg.into_groups(0.06, 0.9, 1e-4), MuSgdWeights { muon: 0.5, sgd: 0.5 })
                    .unwrap()
                    .with_normuon(0.95)
                    .unwrap(),
            ),
            _ => {
                let mut gs = sg.into_groups(0.06, 0.9, 1e-4);
                for g in &mut gs {
                    g.cautious = true;
                }
                Box::new(
                    MuSgd::with_weights(gs, MuSgdWeights { muon: 0.5, sgd: 0.5 })
                        .unwrap()
                        .with_normuon(0.95)
                        .unwrap(),
                )
            }
        };

        let mut last_loss = 0.0f64;
        let mut step_delta_cv_sum = 0.0f64;
        let mut cv_count = 0usize;
        let mut opt_elapsed = std::time::Duration::ZERO;
        for step in 0..steps {
            let t = (step as f64) / (steps as f64);
            let lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
            for g in opt.groups_mut() {
                g.lr = g.base_lr * lr_mult;
            }
            let w2_before = f32s(&net.named_parameters()[2].1);
            let pred = net.forward(&x).unwrap();
            let diff = pred.sub(&y_target).unwrap();
            let loss = diff.square().unwrap().mean_all().unwrap();
            last_loss = loss.item::<f32>().unwrap() as f64;
            let grads = loss.backward().unwrap();
            let t0 = std::time::Instant::now();
            opt.step(&grads).unwrap();
            opt_elapsed += t0.elapsed();
            if step >= steps / 2 {
                let w2_after = f32s(&net.named_parameters()[2].1);
                let row_norms: Vec<f64> = (0..out_d)
                    .map(|r| {
                        (0..hid_d)
                            .map(|c| {
                                let d = (w2_after[r * hid_d + c] - w2_before[r * hid_d + c]) as f64;
                                d * d
                            })
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect();
                let mean = row_norms.iter().sum::<f64>() / (out_d as f64);
                let var = row_norms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (out_d as f64);
                if mean > 0.0 {
                    step_delta_cv_sum += var.sqrt() / mean;
                    cv_count += 1;
                }
            }
            if verbose && (step == 0 || (step + 1) % 20 == 0 || step + 1 == steps) {
                println!("  [{label:<16}] step {:>3}: loss = {:.6}", step + 1, last_loss);
            }
        }
        let mean_cv = step_delta_cv_sum / (cv_count.max(1) as f64);
        let us_per_step = opt_elapsed.as_secs_f64() * 1e6 / (steps.max(1) as f64);
        if verbose {
            println!(
                "==> {label:<16} | final_loss = {last_loss:.6} | w2_row_update_CV = {mean_cv:.4} | opt_step = {us_per_step:.1} us"
            );
        }
        results.push((label, last_loss, mean_cv));
    }
    results
}

#[test]
fn normuon_improves_neuron_utilization_and_converges() {
    let res = run_convergence_ab(25, false);
    let (_, musgd_loss, musgd_cv) = res[1];
    let (_, normuon_loss, normuon_cv) = res[2];
    let (_, cautious_loss, _) = res[3];
    assert!(normuon_loss.is_finite() && cautious_loss.is_finite());
    assert!(normuon_loss < musgd_loss * 1.1, "normuon={normuon_loss} vs musgd={musgd_loss}");
    assert!(normuon_cv < musgd_cv, "NorMuon should lower per-neuron update CV: {normuon_cv} vs {musgd_cv}");
}

#[test]
#[ignore = "Manual A/B convergence benchmark (run with --ignored --nocapture)"]
fn normuon_cautious_convergence_ab_benchmark() {
    let res = run_convergence_ab(80, true);
    assert!(res.iter().all(|(_, l, _)| l.is_finite()));
}
