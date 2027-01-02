//! `NaN`, `Inf`, dead rows and extreme logits on every kernel family, against a CPU reference that touches a value
//! only where the attention does.

use super::test_cfg;
use crate::DType;
use crate::context::{GpuContext, GpuOptions};
use crate::kernels::flash_attn::{
    FlashAttnConfig, FlashAttnGradOut, KeyMask, bwd_coop, flash_attn_backward_masked,
    flash_attn_forward_masked, fwd_coop,
};
use crate::tests::{
    Rng, f16_round, read_dtype as read, read_pod, sg_guard, upload_dtype as upload, upload_pod,
};

const OUTPUTS: [&str; 5] = ["O", "LSE", "dQ", "dK", "dV"];
const INPUTS: [&str; 4] = ["Q", "K", "V", "dO"];

/// One forward and backward pass; `x` holds `[Q, K, V, dO]`, and an empty `mask` leaves every key visible.
struct Job {
    cfg: FlashAttnConfig,
    x: [Vec<f32>; 4],
    mask: Vec<f32>,
}

/// The kernel families: name, dtype, tensor cores, and whether subgroups are ruled out.
const TARGETS: [(&str, DType, bool, bool); 5] = [
    ("tensor cores", DType::F16, true, false),
    ("subgroup F16", DType::F16, false, false),
    ("subgroup F32", DType::F32, false, false),
    ("portable F16", DType::F16, false, true),
    ("portable F32", DType::F32, false, true),
];

/// `[O, LSE, dQ, dK, dV]` of `job`, whose inputs (and `O`, which the backward pass reads) are rounded to `dtype`.
fn reference(job: &Job, dtype: DType) -> [Vec<f32>; 5] {
    let FlashAttnConfig { b, heads, n_q, n_kv, head_dim: hd, scale, causal, past_len, .. } = job.cfg;
    let round = |v: &[f32]| if dtype == DType::F16 { f16_round(v) } else { v.to_vec() };
    let [q, k, v, go] = [0, 1, 2, 3].map(|i| round(&job.x[i]));
    let rows = |n: usize| vec![0.0f32; b * heads * n * hd];
    let (mut o, mut dq, mut dk, mut dv) = (rows(n_q), rows(n_q), rows(n_kv), rows(n_kv));
    let mut lse = vec![f32::NEG_INFINITY; b * heads * n_q];
    let at = |i: usize| i * hd..(i + 1) * hd;
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let axpy = |acc: &mut [f32], w: f32, x: &[f32]| acc.iter_mut().zip(x).for_each(|(a, x)| *a += w * x);
    for (bh, i) in (0..b * heads).flat_map(|bh| (0..n_q).map(move |i| (bh, i))) {
        let qi = bh * n_q + i;
        let seen: Vec<(usize, f32)> = (0..n_kv)
            .filter(|&k| (!causal || k <= past_len + i) && job.mask.get(k).is_none_or(|&m| m >= 0.0))
            .map(|kj| (bh * n_kv + kj, dot(&q[at(qi)], &k[at(bh * n_kv + kj)]) * scale))
            .collect();
        let nan = seen.iter().any(|(_, s)| s.is_nan());
        let m = if nan { f32::NAN } else { seen.iter().fold(f32::NEG_INFINITY, |m, (_, s)| m.max(*s)) };
        if m == f32::NEG_INFINITY {
            continue; // A dead row: it sees no key, or only keys at `-Inf`.
        }
        let l: f32 = seen.iter().map(|(_, s)| (s - m).exp()).sum();
        lse[qi] = m + l.ln();
        for &(kj, s) in seen.iter().filter(|(_, s)| *s != f32::NEG_INFINITY) {
            axpy(&mut o[at(qi)], (s - m).exp() / l, &v[at(kj)]);
        }
        let o_row = round(&o[at(qi)]);
        o[at(qi)].copy_from_slice(&o_row);
        let d = dot(&o_row, &go[at(qi)]);
        for &(kj, s) in &seen {
            let p = (s - lse[qi]).exp();
            let ds = p * (dot(&go[at(qi)], &v[at(kj)]) - d) * scale;
            axpy(&mut dq[at(qi)], ds, &k[at(kj)]);
            axpy(&mut dk[at(kj)], ds, &q[at(qi)]);
            axpy(&mut dv[at(kj)], p, &go[at(qi)]);
        }
    }
    [o, lse, dq, dk, dv]
}

fn run(ctx: &GpuContext, job: &Job, dtype: DType) -> [Vec<f32>; 5] {
    let cfg = FlashAttnConfig { dtype, ..job.cfg };
    let [q, k, v, go] = [0, 1, 2, 3].map(|i| upload(ctx, &job.x[i], dtype));
    let mask = upload_pod(ctx, if job.mask.is_empty() { &[0.0][..] } else { &job.mask });
    let km = (!job.mask.is_empty()).then_some(KeyMask { buf: mask.raw(), num_win: 1 });
    let (nq, nkv) = (job.x[0].len(), job.x[1].len());
    let rows = nq / cfg.head_dim;
    let alloc = |n| ctx.alloc(dtype.bytes(n)).unwrap();
    let (o, dq, dk, dv) = (alloc(nq), alloc(nq), alloc(nkv), alloc(nkv));
    let lse = ctx.alloc(DType::F32.bytes(rows)).unwrap();
    flash_attn_forward_masked(ctx, q.raw(), k.raw(), v.raw(), o.raw(), Some(lse.raw()), km, cfg).unwrap();
    let out = FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) };
    let (qr, kr, vr) = (q.raw(), k.raw(), v.raw());
    flash_attn_backward_masked(ctx, qr, kr, vr, o.raw(), go.raw(), lse.raw(), km, out, cfg).unwrap();
    let get = |buf: &crate::GpuBuffer, n| read(ctx, buf.raw(), n, dtype);
    [get(&o, nq), read_pod(ctx, lse.raw(), rows), get(&dq, nq), get(&dk, nkv), get(&dv, nkv)]
}

/// A private context with tensor cores where the adapter has them; [`check`] switches them per target.
fn context() -> Option<GpuContext> {
    let _shared = crate::tests::ctx()?;
    GpuContext::with_options(&GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() })
        .map_err(|e| eprintln!("note: skipping, no second context: {e}"))
        .ok()
}

/// Run `job` on every kernel family. Finite values must match within `tol` of `(F32, F16)`, relative to
/// `1 + |value|`, a `-Inf` LSE exactly, and `NaN` and `Inf` must appear in the same places.
fn check(ctx: &GpuContext, job: &Job, tol: (f32, f32), tag: &str) {
    let (caps, hd) = (ctx.caps(), job.cfg.head_dim);
    for (name, dtype, tc, portable) in TARGETS {
        let cfg = FlashAttnConfig { dtype, ..job.cfg };
        let has_tc = ctx.set_tensor_cores(tc);
        if dtype == DType::F16 && !caps.shader_f16 || tc && !(has_tc && hd.is_multiple_of(16) && hd <= 128) {
            continue;
        }
        assert_eq!(tc, fwd_coop::can_use_coop(ctx, cfg) && bwd_coop::can_use_coop(ctx, cfg), "{name} {tag}");
        let _g = sg_guard(portable);
        let (got, want) = (run(ctx, job, dtype), reference(job, dtype));
        let tol = if dtype == DType::F16 { tol.1 } else { tol.0 };
        for ((out, got), want) in OUTPUTS.iter().zip(&got).zip(&want) {
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                let ok = if w.is_finite() {
                    (g - w).abs() <= tol * (1.0 + w.abs())
                } else if *out == "LSE" && w == f32::NEG_INFINITY {
                    g == w
                } else {
                    !g.is_finite()
                };
                let row = if *out == "LSE" { (i, 0) } else { (i / hd, i % hd) };
                assert!(ok, "{name}, {tag}: {out}{row:?} is {g}, not {w}");
            }
        }
    }
}

fn random(cfg: FlashAttnConfig, rng: &mut Rng) -> [Vec<f32>; 4] {
    let bh = cfg.b * cfg.heads;
    [cfg.n_q, cfg.n_kv, cfg.n_kv, cfg.n_q].map(|n| rng.vec(bh * n * cfg.head_dim, -0.7, 0.7))
}

fn causal_cfg((b, heads): (usize, usize), [nq, nkv, hd]: [usize; 3], past: Option<usize>) -> FlashAttnConfig {
    FlashAttnConfig { past_len: past.unwrap_or(0), ..test_cfg(b, heads, nq, nkv, hd, past.is_some(), false) }
}

/// One `NaN` or `Inf` in one row of each input: the rows that do not see it keep their exact values.
#[test]
fn a_nonfinite_row_reaches_only_the_rows_that_see_it() {
    let Some(ctx) = context() else { return };
    let mut rng = Rng::new(1652);
    for (bh, n, past) in [
        ((1, 1), [17, 33, 64], Some(16)), // Query 0 shares a workgroup with query 16, the only one to see key 32.
        ((1, 1), [40, 40, 64], Some(0)),
        ((1, 2), [37, 37, 32], Some(0)),   // 64 keys per tile.
        ((1, 2), [20, 50, 128], Some(29)), // Every tile is partial for some row.
        ((16, 8), [70, 81, 48], Some(11)), // 64 rows per workgroup.
        ((1, 2), [9, 12, 10], Some(3)),    // The general kernels.
        ((1, 1), [40, 40, 64], None),      // Queries past the end pad the last tile.
        ((1, 2), [25, 45, 32], None),
    ] {
        let cfg = causal_cfg(bh, n, past);
        let [nq, nkv, hd] = n;
        let base = random(cfg, &mut rng);
        for (input, name) in INPUTS.iter().enumerate() {
            let rows = if input == 1 || input == 2 { nkv } else { nq };
            for (i, row) in
                [rows - 1, rows / 2, (past.unwrap_or(0) + 1).min(rows - 1)].into_iter().enumerate()
            {
                let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][(input + i) % 3];
                let mut x = base.clone();
                x[input][row * hd + (row * 7) % hd] = bad;
                let masked = (input + i) % 2 == 1;
                let mask = |k: usize| if k % 5 == 4 && k != row { -1e9 } else { 0.0 };
                let mask = if masked { (0..nkv).map(mask).collect() } else { Vec::new() };
                let tag = format!("bh={bh:?} n={n:?} past={past:?} masked={masked}: {name}[{row}] has {bad}");
                check(&ctx, &Job { cfg, x, mask }, (1e-4, 1e-2), &tag);
            }
        }
    }
}

/// Queries whose keys are all at `-Inf` have a zero output and take no part in any gradient, whatever their own
/// `Q` and `dO` hold, next to `V` rows at `-Inf` that some queries see.
#[test]
fn dead_queries_and_infinite_values_stay_apart() {
    let Some(ctx) = context() else { return };
    let mut rng = Rng::new(40);
    for (n, past) in [
        ([40, 40, 64], Some(0)),
        ([40, 40, 32], Some(0)),
        ([40, 40, 64], None),
        ([33, 70, 48], None),
        ([9, 12, 10], Some(0)),
    ] {
        let [_, _, hd] = n;
        for masked in [false, true] {
            let cfg = causal_cfg((1, 1), n, past);
            let mut x = random(cfg, &mut rng);
            for v in x[..2].iter_mut().flatten() {
                *v = v.abs() + 0.01; // So that `q . k` is `-Inf`, not `NaN`.
            }
            // A causal query 0 sees key 0 alone. Without `causal`, only `Q` can give a query no finite logit.
            let (input, dead) = if past.is_some() { (1, 0) } else { (0, 3) };
            let mut fill = |input: usize, row: usize, v: f32| x[input][row * hd..(row + 1) * hd].fill(v);
            fill(input, dead, f32::NEG_INFINITY);
            fill(3, dead, f32::NAN);
            fill(2, 5, f32::NEG_INFINITY);
            let mask = if masked {
                (0..n[1]).map(|k| if k % 7 == 6 { -1e9 } else { 0.0 }).collect()
            } else {
                Vec::new()
            };
            let tag = format!("n={n:?} past={past:?} masked={masked}");
            check(&ctx, &Job { cfg, x, mask }, (1e-4, 1e-2), &tag);
        }
    }
}

/// The backward pass recomputes `S` and subtracts the LSE of the forward pass. Unless both scale and sum in the same
/// order, the rounding of a logit of thousands is left over: a weight of one came back as 1.46.
#[test]
fn large_logits_cancel_between_forward_and_backward() {
    let Some(ctx) = context() else { return };
    for hd in [32, 34, 64, 128] {
        // The first logit is `5000 * 11608 - 11608 * 5000 = 0`, and the second one far below it.
        let cfg = causal_cfg((1, 1), [1, 2, hd], None);
        let mut x = [vec![0.0; hd], vec![0.0; 2 * hd], vec![0.0; 2 * hd], vec![1.0; hd]];
        (x[0][0], x[0][4]) = (5000.0, 11608.0);
        (x[1][0], x[1][4], x[1][hd]) = (11608.0, -5000.0, -10.0);
        x[2].iter_mut().enumerate().for_each(|(i, v)| *v = (i % 5) as f32 * 0.25);
        let want = reference(&Job { cfg, x: x.clone(), mask: Vec::new() }, DType::F32);
        assert!(want[4][..hd].iter().all(|&dv| dv == 1.0) && want[4][hd..].iter().all(|&dv| dv == 0.0));
        check(&ctx, &Job { cfg, x, mask: Vec::new() }, (1e-6, 1e-6), &format!("cancellation, hd={hd}"));

        // One key: its weight is `exp(S - S) = 1` for logits of up to a million.
        for val in [100.0f32, 300.0] {
            let cfg = causal_cfg((1, 1), [3, 1, hd], None);
            let v = (0..hd).map(|i| (i % 7) as f32 * 0.125).collect();
            let x = [vec![val; 3 * hd], vec![val; hd], v, vec![0.5; 3 * hd]];
            check(&ctx, &Job { cfg, x, mask: Vec::new() }, (1e-6, 1e-6), &format!("one key, hd={hd} {val}"));
        }
    }
}

/// Every finite logit counts, and every finite LSE belongs to a live row, up to the ends of the `F32` range.
#[test]
fn logits_and_lse_use_the_whole_f32_range() {
    let Some(ctx) = context() else { return };
    let scale = 2.0f32.powi(127);
    for (hd, causal) in [(32, false), (34, false), (64, true), (128, false)] {
        for (tag, keys, lse) in [
            ("an LSE of 2^127", [1.0f32, -1.0], scale),
            ("logits below -3e38", [-1.9, -1.9], f16_round(&[-1.9])[0] * scale),
        ] {
            let past = causal.then_some(1);
            let cfg = FlashAttnConfig { scale, ..causal_cfg((1, 1), [3, 2, hd], past) };
            // Equal values and small sums of eighths keep `dO . V - D` exact, which `scale` would blow up.
            let v = (0..2 * hd).map(|i| (i % hd % 5) as f32 * 0.25).collect();
            let mut x = [vec![0.0; 3 * hd], vec![0.0; 2 * hd], v, vec![0.5; 3 * hd]];
            for i in 0..3 {
                x[0][i * hd] = 1.0;
            }
            (x[1][0], x[1][hd]) = (keys[0], keys[1]);
            let job = Job { cfg, x, mask: Vec::new() };
            let want = reference(&job, DType::F16);
            assert!(want[1].iter().all(|&l| l == lse) && want[4][0] == 1.5, "{tag}: {:?}", want[1]);
            check(&ctx, &job, (1e-6, 1e-3), &format!("{tag}, hd={hd} causal={causal}"));
        }
    }
}
