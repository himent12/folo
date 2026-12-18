{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "main_language": "rust",
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".rs",
        "format_name": "light"
      }
    }
  },
  "cells": [
    {
      "id": "273723a0",
      "cell_type": "markdown",
      "source": "! Integration tests for 16-wide AVX-512F activations, binary ops, and conditioned GroupNorm+FiLM+GELU:\n! odd lengths, extreme values, multi-thread determinism, and exact parity against `FOLO_NO_AVX512=1`.",
      "metadata": {}
    },
    {
      "id": "cc8ee17d",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "use folo_core::rng::Rng;\nuse folo_core::{NormAct, Result, Tensor, no_grad};",
      "outputs": []
    },
    {
      "id": "68746ace",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "#[cfg(not(target_arch = \"wasm32\"))]\nconst ODD_LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 24, 31, 33, 1024, 65537];\n#[cfg(not(target_arch = \"wasm32\"))]\nconst EXTREMES: &[f32] =\n    &[-100.0, -20.0, -1.0, -0.0, 0.0, 1.0, 20.0, 100.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];",
      "outputs": []
    },
    {
      "id": "3a5e6988",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "fn assert_bits_or_nan(got: &[f32], want: &[f32], label: &str) {\n    assert_eq!(got.len(), want.len(), \"{label}: length mismatch\");\n    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {\n        if b.is_nan() {\n            assert!(a.is_nan(), \"{label}[{i}]: expected NaN, got {a}\");\n        } else {\n            assert_eq!(a.to_bits(), b.to_bits(), \"{label}[{i}]: {a} vs {b}\");\n        }\n    }\n}",
      "outputs": []
    },
    {
      "id": "fd616844",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "#[cfg(not(target_arch = \"wasm32\"))]\nfn push_tensor_bits(out: &mut Vec<u32>, t: &Tensor) -> Result<()> {\n    for v in t.to_vec::<f32>()? {\n        out.push(if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() });\n    }\n    Ok(())\n}",
      "outputs": []
    },
    {
      "id": "1780ba74",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "#[cfg(not(target_arch = \"wasm32\"))]\nfn build_fixture() -> Result<Vec<u32>> {\n    let mut rng = Rng::seed(512_2026);\n    let mut out = Vec::new();\n\n    {\n        let _ng = no_grad();\n        for &len in ODD_LENS {\n            let mut a_data: Vec<f32> = (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect();\n            let mut b_data: Vec<f32> = (0..len).map(|_| rng.uniform(-6.0, 6.0)).collect();\n            for (i, &v) in EXTREMES.iter().enumerate() {\n                if i < len {\n                    a_data[i] = v;\n                    b_data[len - 1 - i] = v;\n                }\n            }\n            let a = Tensor::from_slice(&a_data, [len])?;\n            let b = Tensor::from_slice(&b_data, [len])?;\n            for t in [\n                a.exp()?,\n                a.sigmoid()?,\n                a.silu()?,\n                a.gelu()?,\n                a.tanh()?,\n                a.relu()?,\n                a.round()?,\n                a.sign()?,\n                a.clamp(-1.5, 1.5)?,\n                a.add(&b)?,\n                a.sub(&b)?,\n                a.mul(&b)?,\n                a.div(&b)?,\n                a.maximum(&b)?,\n                a.minimum(&b)?,\n                a.eq(&b)?,\n                a.ne(&b)?,\n            ] {\n                push_tensor_bits(&mut out, &t)?;\n            }\n        }\n\n        // Non-contiguous views with short (< 16) and wide (>= 16) inner unit-stride rows.\n        for (rows, cols, take) in [(16, 16, 12), (8, 40, 27)] {\n            let a = Tensor::randn([rows, cols], 0.0, 2.0, &mut rng).narrow(1, 0, take)?;\n            let b = Tensor::randn([rows, cols], 0.0, 2.0, &mut rng).narrow(1, 0, take)?;\n            push_tensor_bits(&mut out, &a.relu()?)?;\n            push_tensor_bits(&mut out, &a.add(&b)?)?;\n        }\n\n        // Conditioned GroupNorm + FiLM + GELU, including small-plane (< 16) fallback shape (>= 4096 elements).\n        for (b, c, g, h, w) in [(1, 16, 4, 17, 19), (2, 32, 8, 16, 16), (1, 15, 5, 31, 41), (32, 32, 8, 2, 2)]\n        {\n            let x = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);\n            let gamma = Tensor::randn([c], 1.0, 0.25, &mut rng);\n            let beta = Tensor::randn([c], 0.0, 0.25, &mut rng);\n            let scale = Tensor::randn([b, c], 0.0, 0.25, &mut rng);\n            let shift = Tensor::randn([b, c], 0.0, 0.25, &mut rng);\n            let y_film = x.group_norm_film_act(\n                g,\n                Some(&gamma),\n                Some(&beta),\n                Some(&scale),\n                Some(&shift),\n                1e-5,\n                NormAct::Gelu,\n            )?;\n            let y_plain =\n                x.group_norm_film_act(g, Some(&gamma), Some(&beta), None, None, 1e-5, NormAct::Gelu)?;\n            push_tensor_bits(&mut out, &y_film)?;\n            push_tensor_bits(&mut out, &y_plain)?;\n        }\n\n        // Affine LayerNorm & RMSNorm on 8..15 remainders (d = 24, 31, 127) plus extreme FMA edge case.\n        for d in [24usize, 31, 127] {\n            let x = Tensor::randn([3, d], 0.0, 1.5, &mut rng);\n            let w = Tensor::randn([d], 1.0, 0.3, &mut rng);\n            let b = Tensor::randn([d], 0.0, 0.3, &mut rng);\n            push_tensor_bits(&mut out, &x.layer_norm(Some(&w), Some(&b), 1e-5)?)?;\n            push_tensor_bits(&mut out, &x.rms_norm(Some(&w), 1e-5)?)?;\n        }\n        let mut x24 = vec![0.0f32; 24];\n        for idx in [0usize, 2, 16] {\n            x24[idx] = 2.0;\n            x24[idx + 1] = -2.0;\n        }\n        let x24_t = Tensor::from_slice(&x24, [1, 24])?;\n        let w_max = Tensor::from_slice(&[f32::MAX; 24], [24])?;\n        let b_min = Tensor::from_slice(&[-f32::MAX; 24], [24])?;\n        push_tensor_bits(&mut out, &x24_t.layer_norm(Some(&w_max), Some(&b_min), 0.0)?)?;\n\n        let x_ln = Tensor::randn([2, 65, 97], 0.0, 1.0, &mut rng);\n        let sc_ln = Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng);\n        let sh_ln = Tensor::randn([2, 1, 97], 0.0, 0.2, &mut rng);\n        push_tensor_bits(&mut out, &x_ln.layer_norm_adaln(None, None, Some(&sc_ln), Some(&sh_ln), 1e-5)?)?;\n    }\n\n    // Representative transcendental backward kernels (silu, gelu, tanh, log) across odd lengths.\n    for len in [24usize, 31, 127] {\n        let base: Vec<f32> = (0..len).map(|_| rng.uniform(-3.0, 3.0)).collect();\n        let pos: Vec<f32> = (0..len).map(|_| rng.uniform(0.2, 4.0)).collect();\n        let g = Tensor::randn([len], 0.0, 1.0, &mut rng);\n        for (input_data, kind) in [(&base, 0), (&base, 1), (&base, 2), (&pos, 3)] {\n            let x = Tensor::from_slice(input_data, [len])?.requires_grad_();\n            let y = match kind {\n                0 => x.silu()?,\n                1 => x.gelu()?,\n                2 => x.tanh()?,\n                _ => x.log()?,\n            };\n            let loss = y.mul(&g)?.sum(0, false)?;\n            let grads = loss.backward()?;\n            let dx = grads.get(&x).expect(\"missing grad\");\n            push_tensor_bits(&mut out, dx)?;\n        }\n    }\n\n    Ok(out)\n}",
      "outputs": []
    },
    {
      "id": "461f4d1f",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "#[test]\nfn avx512_activations_and_conditioned_norm_deterministic_across_threads() -> Result<()> {\n    let mut rng = Rng::seed(90512);\n    let x = Tensor::randn([65537], 0.0, 2.5, &mut rng);\n    let y = Tensor::randn([65537], 0.0, 2.5, &mut rng);\n    let img = Tensor::randn([2, 32, 33, 31], 0.0, 1.0, &mut rng);\n    let g = Tensor::randn([32], 1.0, 0.2, &mut rng);\n    let b = Tensor::randn([32], 0.0, 0.2, &mut rng);\n    let s = Tensor::randn([2, 32], 0.0, 0.2, &mut rng);\n    let t = Tensor::randn([2, 32], 0.0, 0.2, &mut rng);\n\n    let run_all = || -> Result<Vec<Vec<f32>>> {\n        let _ng = no_grad();\n        Ok(vec![\n            x.silu()?.to_vec::<f32>()?,\n            x.gelu()?.to_vec::<f32>()?,\n            x.sigmoid()?.to_vec::<f32>()?,\n            x.exp()?.to_vec::<f32>()?,\n            x.add(&y)?.to_vec::<f32>()?,\n            img.group_norm_film_act(8, Some(&g), Some(&b), Some(&s), Some(&t), 1e-5, NormAct::Gelu)?\n                .to_vec::<f32>()?,\n        ])\n    };\n\n    let base = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run_all)?;\n    for threads in [2, 4] {\n        let got = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(run_all)?;\n        for (idx, (gv, bv)) in got.iter().zip(&base).enumerate() {\n            assert_bits_or_nan(gv, bv, &format!(\"threads={threads} op={idx}\"));\n        }\n    }\n    Ok(())\n}",
      "outputs": []
    },
    {
      "id": "8ec999ec",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "#[cfg(not(target_arch = \"wasm32\"))]\n#[test]\nfn avx512_matches_no_avx512_env_override() -> Result<()> {\n    fn hash_words(words: &[u32]) -> (u64, u64) {\n        // Two independent 64-bit hashes over all exact IEEE-754 output words.\n        let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15u64);\n        for &w in words {\n            h1 ^= w as u64;\n            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);\n            h2 = h2.wrapping_add((w as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)).rotate_left(27);\n        }\n        (h1, h2)\n    }\n\n    if std::env::var_os(\"FOLO_AVX512_SUBPROC_DUMP\").is_some() {\n        let words = build_fixture()?;\n        let (h1, h2) = hash_words(&words);\n        println!(\"\\nFOLO_AVX512_DIGEST:{}:{h1:016x}:{h2:016x}\", words.len());\n        return Ok(());\n    }\n\n    #[cfg(target_arch = \"x86_64\")]\n    let host_has_avx512f = std::is_x86_feature_detected!(\"avx512f\");\n    #[cfg(not(target_arch = \"x86_64\"))]\n    let host_has_avx512f = false;\n\n    if !host_has_avx512f {\n        // Host lacks AVX-512F; still execute the fixture once to keep it verified on all CI hosts.\n        let words = build_fixture()?;\n        assert!(!words.is_empty());\n        return Ok(());\n    }\n\n    let run_child = |disable_avx512: bool| -> String {\n        let exe = std::env::current_exe().expect(\"current test executable\");\n        let mut cmd = std::process::Command::new(exe);\n        cmd.env(\"FOLO_AVX512_SUBPROC_DUMP\", \"1\");\n        if disable_avx512 {\n            cmd.env(\"FOLO_NO_AVX512\", \"1\");\n        } else {\n            cmd.env_remove(\"FOLO_NO_AVX512\");\n        }\n        let out = cmd\n            .args([\"--exact\", \"avx512_matches_no_avx512_env_override\", \"--nocapture\"])\n            .output()\n            .expect(\"spawn avx512 parity subprocess\");\n        assert!(\n            out.status.success(),\n            \"child (disable_avx512={disable_avx512}) failed: {}\",\n            String::from_utf8_lossy(&out.stderr)\n        );\n        let stdout = String::from_utf8_lossy(&out.stdout);\n        stdout\n            .lines()\n            .find_map(|line| line.find(\"FOLO_AVX512_DIGEST:\").map(|i| line[i..].to_owned()))\n            .unwrap_or_else(|| panic!(\"missing digest line in stdout:\\n{stdout}\"))\n    };\n\n    let avx512_digest = run_child(false);\n    let fallback_digest = run_child(true);\n    assert_eq!(avx512_digest, fallback_digest, \"AVX-512F vs FOLO_NO_AVX512=1 output mismatch!\");\n    Ok(())\n}",
      "outputs": []
    }
  ]
}