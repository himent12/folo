//! Paired FOLO v2 P2 projection timings, including the baseline's space-to-depth copy.
//! RAYON_NUM_THREADS=4 cargo bench -p folo-core --bench p2_projection

use std::{hint::black_box, time::Instant};

use folo_core::{
    Conv2dParams, Result, Tensor, UnaryOp,
    cpu::{in_pool, try_project_spd2x_silu},
    no_grad,
    rng::Rng,
};

fn main() -> Result<()> {
    in_pool(measure)
}

fn measure() -> Result<()> {
    let _guard = no_grad();
    let mut rng = Rng::seed(2341);
    let rounds =
        std::env::var("FOLO_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(51usize).max(1);
    println!("CPU F32, {} workers, {rounds} pairs, medians in us", rayon::current_num_threads());
    for (batch, c, h, w) in [
        (1, 64, 160, 160),
        (1, 64, 96, 160),
        (1, 64, 128, 128),
        (1, 64, 80, 80),
        (2, 64, 160, 160),
        (1, 32, 160, 160),
        (1, 96, 80, 80),
        (1, 160, 80, 80),
    ] {
        let x = Tensor::randn([batch, c, h, w], 0., 0.45, &mut rng);
        let weight = Tensor::randn([c, 4 * c, 1, 1], 0., 0.1, &mut rng);
        let bias = Tensor::randn([c], 0., 0.25, &mut rng);
        let fast = || try_project_spd2x_silu(&x, &weight, &bias);
        let Some(y) = fast()? else {
            println!("P2 [{batch}, {c}, {h}, {w}] uses the ordinary projection");
            continue;
        };
        let run = |i| match i {
            0 => x.space_to_depth_2x2()?.conv2d_act(
                &weight,
                Some(&bias),
                &Conv2dParams::default(),
                Some(UnaryOp::Silu),
            ),
            _ => Ok(fast()?.expect("eligible")),
        };
        let reference = run(0)?;
        assert_eq!(reference.dims(), y.dims());
        let bits = |t: Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits);
        assert!(bits(y).eq(bits(reference)), "P2 [{batch}, {c}, {h}, {w}]");
        let mut times = [vec![], vec![]];
        for r in 0..rounds + 5 {
            for i in [r % 2, 1 - r % 2] {
                let t = Instant::now();
                black_box(run(i)?);
                if r >= 5 {
                    times[i].push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let [a, b] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[rounds / 2]
        });
        let mib = x.numel() as f64 * 4. / 1048576.;
        println!("P2 [{batch}, {c}, {h}, {w}] {a:.1} -> {b:.1} {:.2}x, SPD {mib:.2} MiB", a / b);
    }
    Ok(())
}
