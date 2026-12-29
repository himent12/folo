//! Native F32 self-attention, including scratch and output allocation.
//! Run with `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench attention`.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod common;

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_core::{Tensor, cpu::in_pool, no_grad, rng::Rng};

    assert!(folo_core::is_grad_enabled());
    let mut rng = Rng::seed(2316);
    println!(
        "Rayon workers = {}, BNHD output, median ms of nine alternating pairs",
        rayon::current_num_threads()
    );
    for (b, h, gh, gw, d) in [
        (1, 4, 8, 8, 48),
        (1, 4, 16, 16, 64),
        (4, 4, 16, 16, 64),
        (1, 4, 12, 40, 48),
        (1, 8, 24, 24, 64),
        (1, 4, 32, 32, 64),
    ] {
        let n = gh * gw;
        let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn([b, h, n, d], 0., 0.8, &mut rng));
        let scale = (d as f64).powf(-0.5) as f32;
        let qkv = Tensor::randn([b, n, 3 * h * d], 0., 0.8, &mut rng);
        let [a, z] = [0, 1].map(|_| Tensor::randn([d], 1., 0.2, &mut rng));
        let [th, tw] = [gh, gw].map(|dim| Tensor::randn([dim, d / 4], 0., 0.5, &mut rng));
        let (ch, sh, cw, sw) = (th.cos().unwrap(), th.sin().unwrap(), tw.cos().unwrap(), tw.sin().unwrap());
        let rope = Some((&ch, &sh, &cw, &sw, gh, gw));
        for label in ["attention", "qkv+rope+attention"] {
            let run = |fast: bool| {
                let _guard = fast.then(no_grad);
                if label == "attention" {
                    Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
                } else {
                    qkv.fused_qkv_flash_attn(
                        h,
                        true,
                        Some(&a),
                        Some(&z),
                        1e-6,
                        1e-6,
                        rope,
                        scale,
                        false,
                        true,
                    )
                }
            };
            let [base, new] = in_pool(|| {
                common::assert_bits_eq(&run(false).unwrap(), &run(true).unwrap(), label).unwrap();
                common::paired_medians(9, 0, (65536 / (b * n * n)).max(1), 1e3, run).unwrap()
            });
            println!(
                "{label:<20} {b}x{h}x{n}x{d}  {base:.4} -> {new:.4} ms  {:.2}x, bitwise equal",
                base / new
            );
        }
    }

    println!("\nGeneralized shapes (previously scalar fallback on CPU):");
    for (name, b, h, n_q, n_kv, d, causal, past_len, out_bnhd) in [
        ("vit-win-10x10", 16usize, 6usize, 100usize, 100usize, 64usize, false, 0usize, true),
        ("vit-global-480", 1, 6, 900, 900, 64, false, 0, true),
        ("vit-reg4-640", 1, 6, 1604, 1604, 64, false, 0, true),
        ("aifi-480x640", 1, 4, 300, 300, 64, false, 0, true),
        ("aifi-320", 1, 4, 100, 100, 64, false, 0, true),
        ("causal-512", 1, 8, 512, 512, 64, true, 0, true),
        ("kv-decode-1024", 1, 8, 1, 1024, 64, true, 1023, true),
        ("kv-chunk-4x512", 1, 8, 4, 512, 64, true, 508, true),
        ("diff-attn-d12", 1, 16, 256, 256, 12, false, 0, false),
        ("small-grid-6x6", 4, 4, 36, 36, 64, false, 0, true),
    ] {
        let scale = (d as f64).powf(-0.5) as f32;
        let q = Tensor::randn([b, h, n_q, d], 0., 0.8, &mut rng);
        let k = Tensor::randn([b, h, n_kv, d], 0., 0.8, &mut rng);
        let v = Tensor::randn([b, h, n_kv, d], 0., 0.8, &mut rng);
        let run = |fast: bool| {
            let _guard = fast.then(no_grad);
            Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, out_bnhd)
        };
        let work = b * h * n_q * n_kv;
        let iters = (400_000 / work.max(1)).clamp(1, 32);
        let rounds = if work >= 10_000_000 { 5 } else { 9 };
        let [base, new] = in_pool(|| {
            common::assert_bits_eq(&run(false).unwrap(), &run(true).unwrap(), name).unwrap();
            common::paired_medians(rounds, 0, iters, 1e3, run).unwrap()
        });
        println!(
            "{name:<20} {b}x{h}x{n_q}x{n_kv}x{d}  {base:.4} -> {new:.4} ms  {:.2}x, bitwise equal",
            base / new
        );
    }
}
