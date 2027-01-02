//! folo2 + DINOv2 GPU AMP training step bench (`cargo bench -p folo-vision --bench vit_step`).
//! Env: `FOLO_BENCH_VIT`, `FOLO_BENCH_SCALE`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_SIZE`, `FOLO_BENCH_STEPS`, `FOLO_GPU_PROFILE=1`.

mod common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::{env, env_list, env_str, gpu_banner, gpu_init, median, ms};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_gpu::GpuContext;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

fn bench(dev: Device, ctx: &GpuContext, scale: &str, vit: &str, (batch, size): (usize, usize), steps: usize) {
    let cfg = FoloV2Config::new(scale, 80).expect("config").with_vit_backbone(Some(vit.to_string()));
    let mut model = FoloV2Model::new(cfg).expect("model");
    model.to_device(dev).expect("to_device");
    let x =
        Tensor::rand_uniform([batch, 3, size, size], 0.0, 1.0, &mut Rng::seed(1)).to_device(dev).expect("x");
    let step = || {
        let t = Instant::now();
        let out = {
            let _amp = folo_core::autocast();
            model.forward(&x).expect("forward")
        };
        let mean = |t: &Tensor| t.to_dtype(DType::F32).and_then(|t| t.mean_all()).expect("mean");
        drop((
            mean(&out.box_raw).add(&mean(&out.cls_raw)).and_then(|l| l.backward()).expect("backward"),
            out,
        ));
        synchronize(dev).expect("sync");
        ms(t.elapsed())
    };
    (0..3).for_each(|_| {
        step();
    });
    ctx.profile_take();
    let (mut wall, mut labels) = (Vec::new(), BTreeMap::<String, (u64, f64)>::new());
    for _ in 0..steps {
        wall.push(step());
        for r in ctx.profile_take() {
            let e = labels.entry(r.label).or_insert((r.count, f64::INFINITY));
            e.1 = e.1.min(r.ms);
        }
    }
    let fastest = wall.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "\nfolo2-{scale} + {vit} b{batch} {size}px: min {fastest:.2} ms, median {:.2} ms",
        median(&mut wall)
    );
    let total: f64 = labels.values().map(|r| r.1).sum();
    if total <= 0.0 {
        return;
    }
    println!("  GPU {total:.2} ms (sum over the labels of each one's fastest step)");
    let mut kernels = BTreeMap::<String, (u64, f64)>::new();
    for (label, (n, t)) in labels {
        let op = label.split(' ').next().unwrap_or_default();
        let kernel = label.rsplit_once('/').map_or("", |(_, k)| k);
        let e = kernels.entry(format!("{op}/{kernel}")).or_default();
        *e = (e.0 + n, e.1 + t);
    }
    let mut rows: Vec<_> = kernels.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    rows.into_iter()
        .for_each(|(name, (n, t))| println!("  {t:>8.3} ms {:>5.1}%  {n:>4} x  {name}", 100.0 * t / total));
}

crate::common::short_fns!(
    fn main() => { let Some((dev, ctx)) = gpu_init("vit_step") else { return }; gpu_banner("folo2 + DINOv2 training step", &ctx); let shape = (env("FOLO_BENCH_BATCH", 8), env("FOLO_BENCH_SIZE", 640)); for vit in env_list("FOLO_BENCH_VIT", "dinov2_s_reg4,dinov2_b") { bench(dev, &ctx, &env_str("FOLO_BENCH_SCALE", "l"), &vit, shape, env("FOLO_BENCH_STEPS", 8)); } };
);
