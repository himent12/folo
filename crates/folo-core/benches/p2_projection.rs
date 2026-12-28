//! Paired FOLO v2 P2 projection timings, including the baseline's space-to-depth copy.
//! RAYON_NUM_THREADS=4 cargo bench -p folo-core --bench p2_projection

use folo_core::{
    Conv2dParams, Result, Tensor, UnaryOp,
    cpu::{in_pool, try_project_spd2x_silu},
    no_grad,
    rng::Rng,
};

mod common;

fn main() -> Result<()> {
    in_pool(measure)
}

fn measure() -> Result<()> {
    let (_guard, mut rng) = (no_grad(), Rng::seed(2341));
    let rounds = (common::env_u64("FOLO_BENCH_ROUNDS", 51) as usize).max(1);
    println!("CPU F32, {} workers, {rounds} pairs, medians in us", rayon::current_num_threads());
    #[rustfmt::skip]
    let shapes = [
        (1, 64, 160, 160), (1, 64, 96, 160), (1, 64, 128, 128), (1, 64, 80, 80),
        (2, 64, 160, 160), (1, 32, 160, 160), (1, 96, 80, 80), (1, 160, 80, 80),
    ];
    for (batch, c, h, w) in shapes {
        let (x, weight, bias) = (
            Tensor::randn([batch, c, h, w], 0., 0.45, &mut rng),
            Tensor::randn([c, 4 * c, 1, 1], 0., 0.1, &mut rng),
            Tensor::randn([c], 0., 0.25, &mut rng),
        );
        let fast = || try_project_spd2x_silu(&x, &weight, &bias);
        let Some(y) = fast()? else {
            println!("P2 [{batch}, {c}, {h}, {w}] uses the ordinary projection");
            continue;
        };
        let run = |f: bool| {
            if f {
                Ok(fast()?.expect("eligible"))
            } else {
                x.space_to_depth_2x2()?.conv2d_act(
                    &weight,
                    Some(&bias),
                    &Conv2dParams::default(),
                    Some(UnaryOp::Silu),
                )
            }
        };
        let reference = run(false)?;
        assert_eq!(reference.dims(), y.dims());
        common::assert_bits_eq(&y, &reference, &format!("P2 [{batch}, {c}, {h}, {w}]"))?;
        for _ in 0..5 {
            std::hint::black_box((run(false)?, run(true)?));
        }
        let [a, b] = common::paired_medians(rounds, 0, 1, 1e6, run)?;
        println!(
            "P2 [{batch}, {c}, {h}, {w}] {a:.1} -> {b:.1} {:.2}x, SPD {:.2} MiB",
            a / b,
            x.numel() as f64 * 4. / 1048576.
        );
    }
    Ok(())
}
