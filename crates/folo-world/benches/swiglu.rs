//! Native F32 DiT feed-forward inference with deterministic output checks.
//! Run with `RAYON_NUM_THREADS=8 cargo bench -p folo-world --bench swiglu`.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    folo_core::cpu::in_pool(bench)
}

#[cfg(not(target_arch = "wasm32"))]
fn bench() {
    use folo_core::{Tensor, no_grad, rng::Rng};
    use folo_nn::Forward;
    use folo_world::SwiGluFfn;
    use std::{hint::black_box, time::Instant};
    let _ng = no_grad();
    let mut rng = Rng::seed(86925);
    println!("F32 | B x tokens x D x H | ordinary ms | striped ms | ratio | cold ms");
    for (b, n, d, h) in [
        (1, 64, 128, 344),
        (1, 64, 256, 680),
        (1, 256, 256, 680),
        (1, 256, 256, 1024),
        (4, 256, 256, 680),
        (1, 256, 384, 1024),
        (1, 256, 512, 1368),
    ] {
        let model = SwiGluFfn::new(d, h, &mut rng).unwrap();
        let x = Tensor::randn([b, n, d], 0., 0.6, &mut rng);
        let run = |fast: bool| {
            if fast {
                model.forward(&x).unwrap()
            } else {
                let hidden = model.w_gate_up.forward(&x).unwrap().swiglu_split().unwrap();
                model.w_down.forward(&hidden).unwrap()
            }
        };
        let y = run(false).to_vec::<f32>().unwrap();
        let t = Instant::now();
        let got = run(true);
        let cold = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(got.dims(), x.dims());
        for (a, v) in got.to_vec::<f32>().unwrap().iter().zip(y) {
            assert!(v.is_finite() && a.to_bits() == v.to_bits(), "{a} vs {v}");
        }
        let mut samples = [[0.; 2]; 11];
        let rounds = (1024 / (b * n)).clamp(1, 10);
        for (i, p) in samples.iter_mut().enumerate() {
            for j in 0..2 {
                let k = (i + j) % 2;
                black_box(run(k == 1));
                let t = Instant::now();
                for _ in 0..rounds {
                    black_box(run(k == 1));
                }
                p[k] = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            }
        }
        let [old, new] = [0, 1].map(|i| {
            let mut s = samples.map(|z| z[i]);
            s.sort_by(f64::total_cmp);
            s[5]
        });
        println!("{b}x{n}x{d}x{h} {old:.4} {new:.4} {:.3}x {cold:.4} bitwise equal", old / new)
    }
}
