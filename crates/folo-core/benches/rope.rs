//! Paired alternating A/B micro-benchmarks for CPU `rope2d` and `qkv_qk_norm_rope2d` (forward & backward).
//! Run with:
//! `RAYON_NUM_THREADS=1 cargo bench -p folo-core --bench rope`
//! `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench rope`

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::hint::black_box;
    use std::time::Instant;

    use folo_core::cpu::{in_pool, recycle_buffer, take_buffer};
    use folo_core::rng::Rng;
    use folo_core::{Result, Tensor, no_grad};
    use rayon::prelude::*;

    fn rotate_row(src: &[f32], out: &mut [f32], ch: &[f32], sh: &[f32], cw: &[f32], sw: &[f32], sign: f32) {
        let q = ch.len();
        for j in 0..q {
            let (a, bv, c, s) = (src[j], src[q + j], ch[j], sh[j] * sign);
            (out[j], out[q + j]) = (a * c - bv * s, a * s + bv * c);
            let (a, bv, c, s) = (src[2 * q + j], src[3 * q + j], cw[j], sw[j] * sign);
            (out[2 * q + j], out[3 * q + j]) = (a * c - bv * s, a * s + bv * c);
        }
    }

    fn pooled_copy(t: &Tensor) -> Vec<f32> {
        let mut buf = take_buffer(t.numel());
        t.with_view(|v| {
            let s = v.storage.as_cpu("bench").unwrap().as_f32("bench").unwrap();
            buf.copy_from_slice(&s[v.layout.contiguous_range().unwrap()]);
        });
        buf
    }

    fn rope_tables(gh: usize, gw: usize, d: usize, rng: &mut Rng) -> (Tensor, Tensor, Tensor, Tensor) {
        let (th, tw) = (Tensor::randn([gh, d / 4], 0.0, 0.7, rng), Tensor::randn([gw, d / 4], 0.0, 0.7, rng));
        (th.cos().unwrap(), th.sin().unwrap(), tw.cos().unwrap(), tw.sin().unwrap())
    }

    /// Exact pre-PR `rope2d_cpu_f32` baseline: zero-copy contiguous borrow under read guards, scalar
    /// `rotate_2d_head`, parallel over `b * heads` planes when `total >= 32_768 && b * heads > 1`.
    fn rope2d_baseline(
        x: &Tensor,
        ch: &Tensor,
        sh: &Tensor,
        cw: &Tensor,
        sw: &Tensor,
        inv: bool,
    ) -> Result<Tensor> {
        let ((b, heads, n, d), (h, q), (w, _), total) = (x.dims4()?, ch.dims2()?, cw.dims2()?, x.numel());
        let (sign, plane, mut dst) = (if inv { -1.0f32 } else { 1.0f32 }, n * d, take_buffer(total));
        fn as_f32<'a>(v: folo_core::backend::View<'a>) -> &'a [f32] {
            v.storage.as_cpu("rope2d").unwrap().as_f32("rope2d").unwrap()
        }
        x.with_view(|xv| {
            ch.with_view(|chv| {
                sh.with_view(|shv| {
                    cw.with_view(|cwv| {
                        sw.with_view(|swv| {
                            let (xs, ch, sh, cw, sw) =
                                (as_f32(xv), as_f32(chv), as_f32(shv), as_f32(cwv), as_f32(swv));
                            let run_plane = |p: usize, out_plane: &mut [f32]| {
                                let src_plane = &xs[p * plane..(p + 1) * plane];
                                for yi in 0..h {
                                    let (chr, shr) = (&ch[yi * q..(yi + 1) * q], &sh[yi * q..(yi + 1) * q]);
                                    for xi in 0..w {
                                        let off = (yi * w + xi) * d;
                                        rotate_row(
                                            &src_plane[off..off + d],
                                            &mut out_plane[off..off + d],
                                            chr,
                                            shr,
                                            &cw[xi * q..(xi + 1) * q],
                                            &sw[xi * q..(xi + 1) * q],
                                            sign,
                                        );
                                    }
                                }
                            };
                            if total >= (1 << 15) && b * heads > 1 {
                                dst.par_chunks_mut(plane).enumerate().for_each(|(p, o)| run_plane(p, o));
                            } else {
                                dst.chunks_mut(plane).enumerate().for_each(|(p, o)| run_plane(p, o));
                            }
                        })
                    })
                })
            })
        });
        Tensor::from_vec(dst, x.shape().clone())
    }

    fn rms_rstd_baseline(xs: &[f32], eps: f32) -> (f32, f32, f32) {
        let (sq, amax) = xs.iter().fold((0.0f32, 0.0f32), |(sq, m), &v| (sq + v * v, m.max(v.abs())));
        let (ms, eps_sqrt) = (sq / (xs.len() as f32), eps.sqrt());
        if !sq.is_nan() && (sq.is_infinite() || (ms < 1e-30 && eps < 1e-30)) && amax > 0.0 && amax.is_finite()
        {
            let s = amax.max(eps_sqrt) as f64;
            let usq: f64 = xs.iter().map(|&v| ((v as f64) / s).powi(2)).sum();
            let es = (eps_sqrt as f64) / s;
            let inv_rms_s = (1.0 / (usq / (xs.len() as f64) + es * es).sqrt()) as f32;
            return (((inv_rms_s as f64) / s) as f32, (1.0 / s) as f32, inv_rms_s);
        }
        (1.0 / (ms + eps).sqrt(), 0.0, 0.0)
    }

    /// Exact pre-PR `qkv_cpu_f32` baseline: pooled snapshots recycled on drop, `(b, h, n)` chunking,
    /// scalar RMSNorm + separate in-place RoPE pass.
    #[allow(clippy::too_many_arguments)]
    fn qkv_baseline(
        qkv: &Tensor,
        h: usize,
        wq: &Tensor,
        wk: &Tensor,
        ch: &Tensor,
        sh: &Tensor,
        cw: &Tensor,
        sw: &Tensor,
        gw: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n, three_d) = qkv.dims3()?;
        let hd = three_d / (3 * h);
        let (d, q_dim, total) = (h * hd, hd / 4, b * h * n * hd);
        let bufs = [qkv, wq, wk, ch, sh, cw, sw].map(pooled_copy);
        let [xs, wq, wk, ch, sh, cw, sw] = &bufs;
        let (mut qo, mut ko, mut vo) = (take_buffer(total), take_buffer(total), take_buffer(total));
        let project = |idx: usize, qd: &mut [f32], kd: &mut [f32], vd: &mut [f32]| {
            let (bi, hi, ni) = (idx / (h * n), idx / n % h, idx % n);
            let row = (bi * n + ni) * (3 * d);
            let (qs, ks) = (&xs[row + hi * hd..][..hd], &xs[row + d + hi * hd..][..hd]);
            vd.copy_from_slice(&xs[row + 2 * d + hi * hd..][..hd]);
            let ((rq, siq, iq), (rk, sik, ik)) = (rms_rstd_baseline(qs, 1e-6), rms_rstd_baseline(ks, 1e-6));
            for j in 0..hd {
                qd[j] = if siq == 0.0 { qs[j] * rq } else { (qs[j] * siq) * iq } * wq[j];
                kd[j] = if sik == 0.0 { ks[j] * rk } else { (ks[j] * sik) * ik } * wk[j];
            }
            let (yi, xi) = (ni / gw, ni % gw);
            let (chr, shr) = (&ch[yi * q_dim..][..q_dim], &sh[yi * q_dim..][..q_dim]);
            let (cwr, swr) = (&cw[xi * q_dim..][..q_dim], &sw[xi * q_dim..][..q_dim]);
            for s_out in [qd, kd] {
                for j in 0..q_dim {
                    let (a, bv, cc, ss) = (s_out[j], s_out[q_dim + j], chr[j], shr[j]);
                    (s_out[j], s_out[q_dim + j]) = (a * cc - bv * ss, a * ss + bv * cc);
                    let (a, bv, cc, ss) = (s_out[2 * q_dim + j], s_out[3 * q_dim + j], cwr[j], swr[j]);
                    (s_out[2 * q_dim + j], s_out[3 * q_dim + j]) = (a * cc - bv * ss, a * ss + bv * cc);
                }
            }
        };
        if total >= 8192 {
            (qo.par_chunks_mut(hd), ko.par_chunks_mut(hd), vo.par_chunks_mut(hd))
                .into_par_iter()
                .with_min_len((1024 / hd).max(1))
                .enumerate()
                .for_each(|(idx, (q, k, v))| project(idx, q, k, v));
        } else {
            qo.chunks_mut(hd)
                .zip(ko.chunks_mut(hd))
                .zip(vo.chunks_mut(hd))
                .enumerate()
                .for_each(|(idx, ((q, k), v))| project(idx, q, k, v));
        }
        bufs.into_iter().for_each(recycle_buffer);
        Ok((
            Tensor::from_vec(qo, [b, h, n, hd])?,
            Tensor::from_vec(ko, [b, h, n, hd])?,
            Tensor::from_vec(vo, [b, h, n, hd])?,
        ))
    }

    fn paired_ab(rounds: usize, iters: usize, mut f: impl FnMut(bool)) -> (f64, f64, usize) {
        let (mut base, mut fast, mut wins) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds), 0);
        for _ in 0..2 {
            f(false);
            f(true);
        }
        for r in 0..rounds {
            let mut pair = [0.0f64; 2];
            for step in 0..2 {
                let k = (r + step) % 2;
                let t0 = Instant::now();
                for _ in 0..iters {
                    f(k == 1);
                }
                pair[k] = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            }
            wins += usize::from(pair[1] < pair[0]);
            base.push(pair[0]);
            fast.push(pair[1]);
        }
        (common::median(base), common::median(fast), wins)
    }

    let (mut rng, rounds) = (Rng::seed(2026), 11usize);
    println!(
        "RoPE / QKV-RMSNorm-RoPE2d paired A/B ({} threads, median ms of {rounds} alternating pairs):",
        rayon::current_num_threads()
    );
    let shapes = [
        ("DiT-Nano 64p4", 1usize, 4usize, 16usize, 16usize, 64usize),
        ("DiT-Nano d48", 1, 4, 16, 16, 48),
        ("DiT-Nano B=4", 4, 4, 16, 16, 64),
        ("DiT-Nano B=16", 16, 4, 16, 16, 64),
        ("DiT-Small 24x24", 1, 8, 24, 24, 64),
        ("DiT-p2 32x32", 1, 4, 32, 32, 64),
        ("ViT-S 40x40", 1, 6, 40, 40, 64),
    ];

    in_pool(|| {
        let _ng = no_grad();
        println!("\n[1] rope2d forward (zero-copy scalar baseline vs AVX2, 0-ULP bitwise parity):");
        for &(label, b, h, gh, gw, d) in &shapes {
            let n = gh * gw;
            let (x, (ch, sh, cw, sw)) =
                (Tensor::randn([b, h, n, d], 0.0, 1.0, &mut rng), rope_tables(gh, gw, d, &mut rng));
            let run = |fast| {
                if fast {
                    x.rope2d(&ch, &sh, &cw, &sw)
                } else {
                    rope2d_baseline(&x, &ch, &sh, &cw, &sw, false)
                }
                .unwrap()
            };
            common::assert_bits_eq(&run(false), &run(true), label).unwrap();
            let (ms_a, ms_b, wins) = paired_ab(rounds, (400_000 / (b * h * n)).clamp(4, 120), |f| {
                black_box(run(f));
            });
            println!(
                "  {label:<18} {b:>2}x{h}x{n:<4}x{d:<2}  {ms_a:7.4} -> {ms_b:7.4} ms  {:5.2}x  ({wins}/{rounds} wins, bitwise eq)",
                ms_a / ms_b
            );
        }

        println!("\n[2] qkv_qk_norm_rope2d forward (pooled scalar baseline vs zero-copy AVX2+FMA):");
        for &(label, b, h, gh, gw, d) in &shapes {
            let n = gh * gw;
            let (qkv, wq, wk) = (
                Tensor::randn([b, n, 3 * h * d], 0.0, 1.0, &mut rng),
                Tensor::randn([d], 1.0, 0.2, &mut rng),
                Tensor::randn([d], 1.0, 0.2, &mut rng),
            );
            let (ch, sh, cw, sw) = rope_tables(gh, gw, d, &mut rng);
            let run = |fast| {
                if fast {
                    qkv.qkv_qk_norm_rope2d(
                        h,
                        true,
                        Some(&wq),
                        Some(&wk),
                        1e-6,
                        1e-6,
                        Some((&ch, &sh, &cw, &sw, gh, gw)),
                    )
                } else {
                    qkv_baseline(&qkv, h, &wq, &wk, &ch, &sh, &cw, &sw, gw)
                }
                .unwrap()
            };
            let ((qb, kb, vb), (qf, kf, vf)) = (run(false), run(true));
            let err_qk = common::max_abs_diff(&qb, &qf, label).max(common::max_abs_diff(&kb, &kf, label));
            assert!(err_qk < 2e-5, "{label}: Q/K diff {err_qk}");
            common::assert_bits_eq(&vb, &vf, label).unwrap();
            let (ms_a, ms_b, wins) = paired_ab(rounds, (300_000 / (b * h * n)).clamp(3, 80), |f| {
                black_box(run(f));
            });
            println!(
                "  {label:<18} {b:>2}x{h}x{n:<4}x{d:<2}  {ms_a:7.4} -> {ms_b:7.4} ms  {:5.2}x  ({wins}/{rounds} wins, max_err={err_qk:.1e})",
                ms_a / ms_b
            );
        }
    });

    println!("\n[3] qkv_qk_norm_rope2d backward (pre-PR composite w/ saved rstd vs autograd fused AVX2):");
    in_pool(|| {
        for &(label, b, h, gh, gw, d) in &[shapes[0], shapes[2], shapes[4], shapes[5]] {
            let n = gh * gw;
            let qkv = Tensor::randn([b, n, 3 * h * d], 0.0, 1.0, &mut rng).requires_grad_();
            let (wq, wk) = (
                Tensor::randn([d], 1.0, 0.2, &mut rng).requires_grad_(),
                Tensor::randn([d], 1.0, 0.2, &mut rng).requires_grad_(),
            );
            let (ch, sh, cw, sw) = rope_tables(gh, gw, d, &mut rng);
            let [dq, dk, dv] = [0, 1, 2].map(|_| Tensor::randn([b, h, n, d], 0.0, 0.5, &mut rng));
            let (q, k, v) = qkv
                .qkv_qk_norm_rope2d(
                    h,
                    true,
                    Some(&wq),
                    Some(&wk),
                    1e-6,
                    1e-6,
                    Some((&ch, &sh, &cw, &sw, gh, gw)),
                )
                .unwrap();
            let loss = q
                .mul(&dq)
                .unwrap()
                .add(&k.mul(&dk).unwrap())
                .unwrap()
                .add(&v.mul(&dv).unwrap())
                .unwrap()
                .sum_all()
                .unwrap();
            let split = |i: usize| -> Result<Tensor> {
                qkv.detach().narrow(2, i * h * d, h * d)?.reshape([b, n, h, d])?.transpose(1, 2)
            };
            // Pre-compute saved `rstd_q` / `rstd_k` once (mirroring pre-PR `qkv_bwd_composite`).
            let [rq_saved, rk_saved] = {
                let _ng = no_grad();
                [0, 1].map(|i| {
                    split(i)
                        .unwrap()
                        .square()
                        .unwrap()
                        .mean(-1, true)
                        .unwrap()
                        .add_scalar(1e-6)
                        .unwrap()
                        .rsqrt()
                        .unwrap()
                })
            };
            // Pre-PR `qkv_bwd_composite` baseline (with saved rstd and zero-copy scalar `rope2d_baseline`,
            // giving the fused autograd arm a conservative comparison that still includes its graph walk).
            let comp_bwd = || -> Result<(Tensor, Tensor, Tensor)> {
                let _ng = no_grad();
                let (mut dxs, mut dws) = (Vec::with_capacity(3), Vec::with_capacity(2));
                for (idx, g, w, r) in [(0usize, &dq, &wq, &rq_saved), (1, &dk, &wk, &rk_saved)] {
                    let (gp, xh) = (rope2d_baseline(g, &ch, &sh, &cw, &sw, true)?, split(idx)?.mul(r)?);
                    let gw_t = gp.mul(w)?;
                    let c2 = gw_t.mul(&xh)?.mean(-1, true)?;
                    dxs.push(r.mul(&gw_t.sub(&xh.mul(&c2)?)?)?.transpose(1, 2)?.reshape([b, n, h * d])?);
                    dws.push(gp.mul(&xh)?.sum([0, 1, 2], false)?);
                }
                dxs.push(dv.transpose(1, 2)?.reshape([b, n, h * d])?);
                Ok((Tensor::cat(&[&dxs[0], &dxs[1], &dxs[2]], 2)?, dws.remove(0), dws.remove(0)))
            };
            let ((c_dqkv, c_dwq, c_dwk), gs) = (comp_bwd().unwrap(), loss.backward().unwrap());
            let err = common::max_abs_diff(gs.get(&qkv).unwrap(), &c_dqkv, label)
                .max(common::max_abs_diff(gs.get(&wq).unwrap(), &c_dwq, label))
                .max(common::max_abs_diff(gs.get(&wk).unwrap(), &c_dwk, label));
            assert!(err < 5e-4, "{label} bwd diff {err}");
            let (ms_a, ms_b, wins) = paired_ab(rounds, (60_000 / (b * h * n)).clamp(2, 20), |fast| {
                if fast {
                    black_box(loss.backward().unwrap());
                } else {
                    black_box(comp_bwd().unwrap());
                }
            });
            println!(
                "  {label:<18} {b:>2}x{h}x{n:<4}x{d:<2}  {ms_a:7.4} -> {ms_b:7.4} ms  {:5.2}x  ({wins}/{rounds} wins, max_err={err:.1e})",
                ms_a / ms_b
            );
        }
    });
}
