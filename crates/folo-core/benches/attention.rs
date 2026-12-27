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
}
