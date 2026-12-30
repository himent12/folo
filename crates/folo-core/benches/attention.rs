//! Native `F32` attention, forward and backward, against the plain scalar loops that define it.
//! Run with `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench attention` and repeat with `1` (the scalar loops
//! are serial either way). An argument filters by name. To compare two versions on a shared machine, link both into
//! one program and alternate them call by call, as for the ratios in docs/CORE.md.

use folo_core::{Result, Tensor, cpu::in_pool, no_grad, rng::Rng};

mod common;

/// Name, batch, heads, queries, keys, width, `past_len` if causal.
type Shape = (&'static str, usize, usize, usize, usize, usize, Option<usize>);

#[rustfmt::skip]
const SHAPES: &[Shape] = &[
    ("vit-s-224", 1, 6, 257, 257, 64, None),       ("vit-s-640", 1, 6, 1604, 1604, 64, None),
    ("vit-win-10x10", 16, 6, 100, 100, 64, None),  ("dit-16x16", 4, 4, 256, 256, 64, None),
    ("aifi-480x640", 1, 4, 300, 300, 64, None),    ("diff-attn-d12", 1, 16, 256, 256, 12, None),
    ("small-grid-6x6", 4, 4, 36, 36, 64, None),    ("causal-512", 1, 8, 512, 512, 64, Some(0)),
    ("kv-chunk-4", 1, 8, 4, 512, 64, Some(508)),   ("kv-decode-1", 1, 8, 1, 1024, 64, Some(1023)),
];

struct Scalar {
    out: Tensor,
    lse: Vec<f32>,
}

fn rows(x: &Tensor) -> Vec<f32> {
    x.to_vec::<f32>().unwrap()
}

/// One pair at a time, `[B, H, N, D]` in and out.
fn scalar_forward(x: &[Tensor; 3], scale: f32, past: Option<usize>) -> Result<Scalar> {
    let ((b, h, nq, d), nkv) = (x[0].dims4()?, x[1].dims4()?.2);
    let [q, k, v] = x.each_ref().map(rows);
    let (mut out, mut lse, mut score) = (vec![0.0; q.len()], vec![0.0; b * h * nq], vec![0.0; nkv]);
    for (row, (out, lse)) in out.chunks_exact_mut(d).zip(&mut lse).enumerate() {
        let (first, visible) = (row / nq * nkv * d, past.map_or(nkv, |past| nkv.min(past + row % nq + 1)));
        let (k, v) = (k[first..].chunks_exact(d), v[first..].chunks_exact(d));
        let score = &mut score[..visible];
        for (s, k) in score.iter_mut().zip(k) {
            *s = q[row * d..][..d].iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale;
        }
        let peak = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        score.iter_mut().for_each(|s| *s = (*s - peak).exp());
        let sum: f32 = score.iter().sum();
        *lse = peak + sum.ln();
        for (s, v) in score.iter().zip(v) {
            out.iter_mut().zip(v).for_each(|(out, v)| *out += s / sum * v);
        }
    }
    Ok(Scalar { out: Tensor::from_vec(out, x[0].dims())?, lse })
}

fn scalar_backward(
    x: &[Tensor; 3],
    y: &Scalar,
    grad: &Tensor,
    scale: f32,
    past: Option<usize>,
) -> Result<[Tensor; 3]> {
    let ((_, _, nq, d), nkv) = (x[0].dims4()?, x[1].dims4()?.2);
    let ([q, k, v], o, g) = (x.each_ref().map(rows), rows(&y.out), rows(grad));
    let [mut dq, mut dk, mut dv] = [&q, &k, &v].map(|x| vec![0.0f32; x.len()]);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let axpy = |y: &mut [f32], x: &[f32], a: f32| y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
    for (row, &lse) in y.lse.iter().enumerate() {
        let (at, visible) = (row * d..(row + 1) * d, past.map_or(nkv, |past| nkv.min(past + row % nq + 1)));
        let (q, g) = (&q[at.clone()], &g[at.clone()]);
        let mean = dot(&o[at.clone()], g);
        for key in 0..visible {
            let key = (row / nq * nkv + key) * d..(row / nq * nkv + key + 1) * d;
            let p = (dot(q, &k[key.clone()]) * scale - lse).exp();
            let ds = p * (dot(g, &v[key.clone()]) - mean) * scale;
            axpy(&mut dq[at.clone()], &k[key.clone()], ds);
            axpy(&mut dk[key.clone()], q, ds);
            axpy(&mut dv[key], g, p);
        }
    }
    Ok([
        Tensor::from_vec(dq, x[0].dims())?,
        Tensor::from_vec(dk, x[1].dims())?,
        Tensor::from_vec(dv, x[2].dims())?,
    ])
}

/// Largest difference relative to the largest element. Inputs are finite, so anything else is a failure.
fn error(got: &Tensor, want: &Tensor) -> f32 {
    let (got, want) = (rows(got), rows(want));
    if got.len() != want.len() || got.iter().chain(&want).any(|x| !x.is_finite()) {
        return f32::INFINITY;
    }
    let size = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / size
}

fn main() -> Result<()> {
    in_pool(run)
}

fn run() -> Result<()> {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    let mut rng = Rng::seed(2316);
    println!(
        "attention: {} threads, median ms of alternating pairs, scalar -> native",
        rayon::current_num_threads()
    );
    println!("{:<15} {:>20} {:>27} {:>27}", "name", "B x H x Nq x Nkv x D", "forward (training)", "backward");
    for &(name, b, h, nq, nkv, d, past) in SHAPES {
        if filter.as_deref().is_some_and(|f| !name.starts_with(f)) {
            continue;
        }
        let x = [nq, nkv, nkv].map(|n| Tensor::randn([b, h, n, d], 0.0, 0.8, &mut rng));
        let leaves = x.each_ref().map(|x| x.detach().requires_grad_());
        let scale = (d as f32).powf(-0.5);
        let native = |[q, k, v]: &[Tensor; 3]| {
            Tensor::flash_attn_with(q, k, v, scale, past.is_some(), past.unwrap_or(0), false)
        };
        let (y, want) = (native(&leaves)?, scalar_forward(&x, scale, past)?);
        let g = Tensor::randn(y.dims(), 0.0, 1.0, &mut rng);
        let (grads, want_grads) = (y.backward_with(&g)?, scalar_backward(&x, &want, &g, scale, past)?);
        let worst = leaves
            .iter()
            .zip(&want_grads)
            .fold(error(&y, &want.out), |m, (leaf, want)| m.max(error(grads.get(leaf).unwrap(), want)));
        assert!(worst < 1e-5, "{name}: relative error {worst}");
        {
            let _guard = no_grad();
            common::assert_bits_eq(&native(&x)?, &y, name)?;
        }
        let work = b * h * nq * nkv;
        let (rounds, iters) = (if work >= 10_000_000 { 3 } else { 9 }, (200_000 / work).clamp(1, 64));
        let forward = common::paired_medians(rounds, 0, iters, 1e3, |fast| {
            if fast { native(&leaves) } else { scalar_forward(&x, scale, past).map(|y| y.out) }
        })?;
        let backward = common::paired_medians(rounds, 0, iters, 1e3, |fast| {
            if fast {
                Ok(y.backward_with(&g)?.get(&leaves[0]).unwrap().clone())
            } else {
                scalar_backward(&x, &want, &g, scale, past).map(|[dq, ..]| dq)
            }
        })?;
        let cell = |[base, new]: [f64; 2]| format!("{base:.3} -> {new:.4} {:>5.1}x", base / new);
        let shape = format!("{b}x{h}x{nq}x{nkv}x{d}");
        println!("{name:<15} {shape:>20} {:>27} {:>27}   max err {worst:.0e}", cell(forward), cell(backward));
    }
    Ok(())
}
