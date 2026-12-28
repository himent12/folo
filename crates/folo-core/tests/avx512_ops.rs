//! Integration tests for 16-wide AVX-512F activations, binary ops, and conditioned GroupNorm+FiLM+GELU:
//! odd lengths, extreme values, multi-thread determinism, and exact parity against `FOLO_NO_AVX512=1`.

use folo_core::rng::Rng;
use folo_core::{NormAct, Result, Tensor, no_grad};

#[cfg(not(target_arch = "wasm32"))]
const ODD_LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 24, 31, 33, 1024, 65537];
#[cfg(not(target_arch = "wasm32"))]
const EXTREMES: &[f32] =
    &[-100.0, -20.0, -1.0, -0.0, 0.0, 1.0, 20.0, 100.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

fn assert_bits_or_nan(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]: {a} vs {b}");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn push_tensor_bits(out: &mut Vec<u32>, t: &Tensor) -> Result<()> {
    for v in t.to_vec::<f32>()? {
        out.push(if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn build_fixture() -> Result<Vec<u32>> {
    let (mut rng, mut out) = (Rng::seed(512_2026), Vec::new());
    {
        let _ng = no_grad();
        for &len in ODD_LENS {
            let (mut a_data, mut b_data): (Vec<f32>, Vec<f32>) = (
                (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect(),
                (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect(),
            );
            for (i, &v) in EXTREMES.iter().enumerate().take(len) {
                (a_data[i], b_data[len - 1 - i]) = (v, v);
            }
            let (a, b) = (Tensor::from_slice(&a_data, [len])?, Tensor::from_slice(&b_data, [len])?);
            for t in [
                a.exp()?,
                a.sigmoid()?,
                a.silu()?,
                a.gelu()?,
                a.tanh()?,
                a.relu()?,
                a.round()?,
                a.sign()?,
                a.clamp(-1.5, 1.5)?,
                a.add(&b)?,
                a.sub(&b)?,
                a.mul(&b)?,
                a.div(&b)?,
                a.maximum(&b)?,
                a.minimum(&b)?,
                a.eq(&b)?,
                a.ne(&b)?,
            ] {
                push_tensor_bits(&mut out, &t)?;
            }
        }
        for (rows, cols, take) in [(16, 16, 12), (8, 40, 27)] {
            let [a, b] = [0, 1].map(|_| Tensor::randn([rows, cols], 0.0, 2.0, &mut rng).narrow(1, 0, take));
            let (a, b) = (a?, b?);
            for t in [a.relu()?, a.add(&b)?] {
                push_tensor_bits(&mut out, &t)?;
            }
        }
        for (b, c, g, h, w) in [(1, 16, 4, 17, 19), (2, 32, 8, 16, 16), (1, 15, 5, 31, 41), (32, 32, 8, 2, 2)]
        {
            let (x, gamma, beta) = (
                Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
                Tensor::randn([c], 1.0, 0.25, &mut rng),
                Tensor::randn([c], 0.0, 0.25, &mut rng),
            );
            let (scale, shift) =
                (Tensor::randn([b, c], 0.0, 0.25, &mut rng), Tensor::randn([b, c], 0.0, 0.25, &mut rng));
            for (sc, sh) in [(Some(&scale), Some(&shift)), (None, None)] {
                push_tensor_bits(
                    &mut out,
                    &x.group_norm_film_act(g, Some(&gamma), Some(&beta), sc, sh, 1e-5, NormAct::Gelu)?,
                )?;
            }
        }
        for d in [24usize, 31, 127] {
            let (x, w, b) = (
                Tensor::randn([3, d], 0.0, 1.5, &mut rng),
                Tensor::randn([d], 1.0, 0.3, &mut rng),
                Tensor::randn([d], 0.0, 0.3, &mut rng),
            );
            push_tensor_bits(&mut out, &x.layer_norm(Some(&w), Some(&b), 1e-5)?)?;
            push_tensor_bits(&mut out, &x.rms_norm(Some(&w), 1e-5)?)?;
        }
        let mut x24 = vec![0.0f32; 24];
        for idx in [0usize, 2, 16] {
            (x24[idx], x24[idx + 1]) = (2.0, -2.0);
        }
        push_tensor_bits(
            &mut out,
            &Tensor::from_slice(&x24, [1, 24])?.layer_norm(
                Some(&Tensor::from_slice(&[f32::MAX; 24], [24])?),
                Some(&Tensor::from_slice(&[-f32::MAX; 24], [24])?),
                0.0,
            )?,
        )?;
        let (x_ln, sc_ln, sh_ln) = (
            Tensor::randn([2, 65, 97], 0.0, 1.0, &mut rng),
            Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng),
            Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng),
        );
        push_tensor_bits(&mut out, &x_ln.layer_norm_adaln(None, None, Some(&sc_ln), Some(&sh_ln), 1e-5)?)?;
    }
    for len in [24usize, 31, 127] {
        let base: Vec<f32> = (0..len).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let pos: Vec<f32> = (0..len).map(|_| rng.uniform(0.2, 4.0)).collect();
        let g = Tensor::randn([len], 0.0, 1.0, &mut rng);
        for (data, f) in [
            (&base, Tensor::silu as fn(&Tensor) -> Result<Tensor>),
            (&base, Tensor::gelu),
            (&base, Tensor::tanh),
            (&pos, Tensor::log),
        ] {
            let x = Tensor::from_slice(data, [len])?.requires_grad_();
            push_tensor_bits(&mut out, f(&x)?.mul(&g)?.sum(0, false)?.backward()?.get(&x).expect("grad"))?;
        }
    }
    Ok(out)
}

#[test]
fn avx512_activations_and_conditioned_norm_deterministic_across_threads() -> Result<()> {
    let mut rng = Rng::seed(90512);
    let (x, y) = (Tensor::randn([65537], 0.0, 2.5, &mut rng), Tensor::randn([65537], 0.0, 2.5, &mut rng));
    let (img, g, b) = (
        Tensor::randn([2, 32, 33, 31], 0.0, 1.0, &mut rng),
        Tensor::randn([32], 1.0, 0.2, &mut rng),
        Tensor::randn([32], 0.0, 0.2, &mut rng),
    );
    let (s, t) = (Tensor::randn([2, 32], 0.0, 0.2, &mut rng), Tensor::randn([2, 32], 0.0, 0.2, &mut rng));
    let run_all = || -> Result<Vec<Vec<f32>>> {
        let _ng = no_grad();
        [
            x.silu()?,
            x.gelu()?,
            x.sigmoid()?,
            x.exp()?,
            x.add(&y)?,
            img.group_norm_film_act(8, Some(&g), Some(&b), Some(&s), Some(&t), 1e-5, NormAct::Gelu)?,
        ]
        .into_iter()
        .map(|v| v.to_vec::<f32>())
        .collect()
    };
    let in_pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(run_all);
    let base = in_pool(1)?;
    for threads in [2, 4] {
        for (idx, (gv, bv)) in in_pool(threads)?.iter().zip(&base).enumerate() {
            assert_bits_or_nan(gv, bv, &format!("threads={threads} op={idx}"));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn avx512_matches_no_avx512_env_override() -> Result<()> {
    if std::env::var_os("FOLO_AVX512_SUBPROC_DUMP").is_some() {
        let words = build_fixture()?;
        let (h1, h2) =
            words.iter().fold((0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15u64), |(h1, h2), &w| {
                (
                    (h1 ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3),
                    h2.wrapping_add((w as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)).rotate_left(27),
                )
            });
        println!("\nFOLO_AVX512_DIGEST:{}:{h1:016x}:{h2:016x}", words.len());
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let host_has_avx512f = std::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let host_has_avx512f = false;
    if !host_has_avx512f {
        assert!(!build_fixture()?.is_empty());
        return Ok(());
    }
    let run_child = |disable: bool| -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().expect("current test exe"));
        cmd.env("FOLO_AVX512_SUBPROC_DUMP", "1");
        if disable {
            cmd.env("FOLO_NO_AVX512", "1");
        } else {
            cmd.env_remove("FOLO_NO_AVX512");
        }
        let out =
            cmd.args(["--exact", "avx512_matches_no_avx512_env_override", "--nocapture"]).output().unwrap();
        assert!(out.status.success(), "child ({disable}) failed: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        stdout.lines().find_map(|l| l.find("FOLO_AVX512_DIGEST:").map(|i| l[i..].to_owned())).expect("digest")
    };
    assert_eq!(run_child(false), run_child(true), "AVX-512F vs FOLO_NO_AVX512=1 output mismatch!");
    Ok(())
}
