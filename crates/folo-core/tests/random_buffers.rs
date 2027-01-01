//! Random tensors take their memory from the CPU buffer cache, with the same values as in new memory.
//! This file has one test, because the cache belongs to the whole process.

use folo_core::rng::Rng;
use folo_core::{Tensor, cpu};

/// Around the pairs that `Rng::fill_normal` writes and the smallest buffer that is cached (4,096 floats).
const SIZES: [usize; 9] = [0, 1, 2, 3, 4095, 4096, 4097, 4098, 70_001];

#[test]
fn random_tensors_reuse_cached_buffers_and_keep_their_values() {
    type Make = fn(usize, &mut Rng) -> Tensor;
    type Want = fn(&mut [f32], &mut Rng);
    let cases: [(&str, Make, Want); 2] = [
        ("randn", |n, rng| Tensor::randn([n], 0.5, 2.0, rng), |v, rng| rng.fill_normal(v, 0.5, 2.0)),
        (
            "rand_uniform",
            |n, rng| Tensor::rand_uniform([n], -1.0, 3.0, rng),
            |v, rng| v.fill_with(|| rng.uniform(-1.0, 3.0)),
        ),
    ];
    for (name, make, fill) in cases {
        for n in SIZES {
            let (mut want, mut end) = (vec![0.0; n], Rng::seed(7));
            fill(&mut want, &mut end);
            let check = |buffer: &str| {
                let mut rng = Rng::seed(7);
                let got = make(n, &mut rng).to_vec::<f32>().unwrap();
                let same = got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits()));
                assert!(same && rng.state() == end.state(), "{name} of {n} values in a {buffer} buffer");
            };
            // Every value is written: new buffers are full of NaN here.
            cpu::poison_uninit(true);
            check("poisoned");
            cpu::poison_uninit(false);
            // A used buffer of the same length is taken, whatever it holds.
            cpu::clear_buffer_cache();
            cpu::recycle_buffer(vec![9.0; n]);
            let held = cpu::buffer_cache_bytes();
            assert_eq!(held, if n < 4096 { 0 } else { n * 4 }, "{n} values");
            let t = make(n, &mut Rng::seed(7));
            assert_eq!(cpu::buffer_cache_bytes(), 0, "{name} of {n} values left the used buffer alone");
            drop(t);
            check("used");
        }
        // So memory stays flat while models are built and dropped.
        cpu::clear_buffer_cache();
        let round = || {
            let model = [4096, 4096, 10_000].map(|n| make(n, &mut Rng::seed(1)));
            drop(model);
            cpu::buffer_cache_bytes()
        };
        let first = round();
        assert_eq!(first, (4096 + 4096 + 10_000) * 4, "{name}");
        for i in 0..10 {
            assert_eq!(round(), first, "{name}, round {i}");
        }
    }
}
