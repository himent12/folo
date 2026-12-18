//! Integration tests for 16-wide AVX-512F activations, binary ops, and conditioned GroupNorm+FiLM+GELU:
//! odd lengths, extreme values, multi-thread determinism, and exact parity against `FOLO_NO_AVX512=1`.

use folo_core::rng::Rng;
use folo_core::{NormAct, Result, Tensor, no_grad};

const ODD_LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 31, 33, 1024, 65537];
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

fn build_fixture() -> Result<Vec<u32>> {
    let _ng = no_grad();
    let mut rng = Rng::seed(512_2026);
    let mut out = Vec::new();

    for &len in ODD_LENS {
        let mut a_data: Vec<f32> = (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect();
        let mut b_data: Vec<f32> = (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect();
        for (i, &v) in EXTREMES.iter().enumerate() {
            if i < len {
                a_data[i] = v;
                b_data[len - 1 - i] = v;
            }
        }
        let a = Tensor::from_slice(&a_data, [len])?;
        let b = Tensor::from_slice(&b_data, [len])?;
        for t in [
            a.exp()?,
            a.sigmoid()?,
            a.silu()?,
            a.gelu()?,
            a.tanh()?,
            a.relu()?,
            a.add(&b)?,
            a.sub(&b)?,
            a.mul(&b)?,
            a.div(&b)?,
            a.maximum(&b)?,
            a.minimum(&b)?,
        ] {
            for v in t.to_vec::<f32>()? {
                out.push(if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() });
            }
        }
    }

    for (b, c, g, h, w) in [(1, 16, 4, 17, 19), (2, 32, 8, 16, 16), (1, 15, 5, 31, 41)] {
        let x = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);
        let gamma = Tensor::randn([c], 1.0, 0.25, &mut rng);
        let beta = Tensor::randn([c], 0.0, 0.25, &mut rng);
        let scale = Tensor::randn([b, c], 0.0, 0.25, &mut rng);
        let shift = Tensor::randn([b, c], 0.0, 0.25, &mut rng);
        let y_film = x.group_norm_film_act(
            g,
            Some(&gamma),
            Some(&beta),
            Some(&scale),
            Some(&shift),
            1e-5,
            NormAct::Gelu,
        )?;
        let y_plain = x.group_norm_film_act(g, Some(&gamma), Some(&beta), None, None, 1e-5, NormAct::Gelu)?;
        for t in [y_film, y_plain] {
            for v in t.to_vec::<f32>()? {
                out.push(if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() });
            }
        }
    }

    let x_ln = Tensor::randn([2, 65, 97], 0.0, 1.0, &mut rng);
    let sc_ln = Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng);
    let sh_ln = Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng);
    let y_ln = x_ln.layer_norm_adaln(None, None, Some(&sc_ln), Some(&sh_ln), 1e-5)?;
    for v in y_ln.to_vec::<f32>()? {
        out.push(if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() });
    }

    Ok(out)
}

#[test]
fn avx512_activations_and_conditioned_norm_deterministic_across_threads() -> Result<()> {
    let mut rng = Rng::seed(90512);
    let x = Tensor::randn([65537], 0.0, 2.5, &mut rng);
    let y = Tensor::randn([65537], 0.0, 2.5, &mut rng);
    let img = Tensor::randn([2, 32, 33, 31], 0.0, 1.0, &mut rng);
    let g = Tensor::randn([32], 1.0, 0.2, &mut rng);
    let b = Tensor::randn([32], 0.0, 0.2, &mut rng);
    let s = Tensor::randn([2, 32], 0.0, 0.2, &mut rng);
    let t = Tensor::randn([2, 32], 0.0, 0.2, &mut rng);

    let run_all = || -> Result<Vec<Vec<f32>>> {
        let _ng = no_grad();
        Ok(vec![
            x.silu()?.to_vec::<f32>()?,
            x.gelu()?.to_vec::<f32>()?,
            x.sigmoid()?.to_vec::<f32>()?,
            x.exp()?.to_vec::<f32>()?,
            x.add(&y)?.to_vec::<f32>()?,
            img.group_norm_film_act(8, Some(&g), Some(&b), Some(&s), Some(&t), 1e-5, NormAct::Gelu)?
                .to_vec::<f32>()?,
        ])
    };

    let base = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run_all)?;
    for threads in [2, 4] {
        let got = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(run_all)?;
        for (idx, (gv, bv)) in got.iter().zip(&base).enumerate() {
            assert_bits_or_nan(gv, bv, &format!("threads={threads} op={idx}"));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn avx512_matches_no_avx512_env_override() -> Result<()> {
    fn hash_words(words: &[u32]) -> (u64, u64) {
        // Two independent 64-bit hashes over all exact IEEE-754 output words.
        let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15u64);
        for &w in words {
            h1 ^= w as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_add((w as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)).rotate_left(27);
        }
        (h1, h2)
    }

    let words = build_fixture()?;
    let (h1, h2) = hash_words(&words);
    if std::env::var_os("FOLO_AVX512_SUBPROC_DUMP").is_some() {
        println!("FOLO_AVX512_DIGEST:{}:{h1:016x}:{h2:016x}", words.len());
        return Ok(());
    }

    let exe = std::env::current_exe().expect("current test executable");
    let out = std::process::Command::new(exe)
        .env("FOLO_NO_AVX512", "1")
        .env("FOLO_AVX512_SUBPROC_DUMP", "1")
        .args(["--exact", "avx512_matches_no_avx512_env_override", "--nocapture"])
        .output()
        .expect("spawn FOLO_NO_AVX512=1 subprocess");
    assert!(out.status.success(), "FOLO_NO_AVX512=1 child failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let want_line = format!("FOLO_AVX512_DIGEST:{}:{h1:016x}:{h2:016x}", words.len());
    assert!(
        stdout.contains(&want_line),
        "AVX-512 vs FOLO_NO_AVX512=1 output mismatch!\nexpected digest: {want_line}\nchild stdout:\n{stdout}"
    );
    Ok(())
}
