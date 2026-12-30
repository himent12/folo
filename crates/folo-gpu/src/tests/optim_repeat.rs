//! Manual run: repeated `AdamW` steps on equal inputs give equal bits, whatever GPU devices come and go meanwhile.
//!
//! `cargo test -p folo-gpu --lib optim_repeat -- --ignored` takes about 5 s. With the old formula it failed in 4 of 6
//! runs, so repeat it after changing that formula. `adamw_kernels_fix_the_direction_before_scaling_it` guards the
//! generated WGSL in every ordinary run.

use super::{Rng, try_private_gpu, upload_pod};
use crate::kernels::optim::{ManyHeteroItem, OptimUpdate, optimizer_step_many_hetero};
use crate::{GpuBuffer, GpuContext};

// A quarter of the elements or of the copies never showed a changed bit.
const N: usize = 65_536;
const COPIES: usize = 32;
const DEVICES: usize = 40;

/// One step of two tensors with their own learning rates, each given as `[p, m, v]`.
fn step(ctx: &GpuContext, g: &GpuBuffer, tensors: &[[GpuBuffer; 3]; 2]) {
    let items = [(&tensors[0], 1.3e-3), (&tensors[1], 1.4e-3)].map(|([p, m, v], step_size)| ManyHeteroItem {
        p: p.raw(),
        g: g.raw(),
        s0: Some(m.raw()),
        s1: Some(v.raw()),
        n: N,
        update: OptimUpdate::AdamW {
            decay: None,
            beta1: 0.9,
            one_minus_beta1: 0.1,
            beta2: 0.999,
            one_minus_beta2: 0.001,
            step_size,
            bc2_sqrt: 0.0447,
            eps: 1e-8,
        },
    });
    optimizer_step_many_hetero(ctx, &items).unwrap();
}

/// See `adamw_direction` in `kernels/optim/step.rs`: a training run could differ from its own resume.
#[test]
#[ignore = "manual run: 5 s of GPU work that finds a driver's rounding change only by chance"]
fn adamw_repeats_bit_for_bit_while_devices_come_and_go() {
    let ctx = try_private_gpu!();
    let mut rng = Rng::new(46);
    let g = upload_pod(&ctx, &rng.vec(N, -1e-3, 1e-3));
    // `p` starts at 0, so the result is the scaled direction itself and shows a change of its last bit.
    let init = [vec![0.0; N], rng.vec(N, -1e-4, 1e-4), rng.vec(N, 0.0, 1e-9)].map(|v| upload_pod(&ctx, &v));
    let bytes = (N * 4) as u64;
    let work: Vec<[[GpuBuffer; 3]; 2]> =
        (0..COPIES).map(|_| [0; 2].map(|_| [0; 3].map(|_| ctx.alloc(bytes).unwrap()))).collect();
    let reads: Vec<_> = work.iter().flatten().map(|[p, ..]| (p.raw(), 0, bytes)).collect();
    let mut want: Option<[Vec<u8>; 2]> = None;
    std::thread::scope(|s| {
        // A device that cannot be created only makes the test weaker.
        let devices = s.spawn(|| (0..DEVICES).all(|_| GpuContext::new().is_ok()));
        let mut batch = 0;
        while !devices.is_finished() || batch < 2 {
            for (src, dst) in work.iter().flatten().flat_map(|w| init.iter().zip(w)) {
                ctx.copy(src.raw(), 0, dst.raw(), 0, bytes);
            }
            work.iter().for_each(|tensors| step(&ctx, &g, tensors));
            let got = ctx.read_batch(&reads).unwrap();
            let (got, _) = got.as_chunks::<2>();
            let want = want.get_or_insert_with(|| got[0].clone());
            let changed = got.iter().filter(|pair| *pair != want).count();
            assert_eq!(changed, 0, "batch {batch}: {changed} of {COPIES} equal steps gave other bits");
            batch += 1;
        }
    });
}
