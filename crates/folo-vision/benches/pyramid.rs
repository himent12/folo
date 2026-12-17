//! Paired CPU benchmark for FOLO-n downsampling and Nano and Small top-down neck projections.
//! RAYON_NUM_THREADS=8 cargo bench -p folo-vision --bench pyramid
//! Set FOLO_BENCH_WEIGHTS and FOLO_BENCH_IMAGES for a trained FOLO-n parity check.
mod common;
use folo_core::{Conv2dParams, Result, Tensor, UnaryOp, no_grad, rng::Rng};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    // Match the worker context of the CPU predictor.
    folo_core::cpu::in_pool(measure)
}

fn measure() -> Result<()> {
    let _no_grad = no_grad();
    let mut rng = Rng::seed(2316);
    println!("{} Rayon workers, batch 1, F32, SiLU", rayon::current_num_threads());
    for (c, h, extra, o, x, y) in [
        (256, 128, 0, 128, 20, 20),
        (128, 128, 0, 64, 40, 40),
        (256, 128, 0, 128, 12, 20),
        (128, 128, 0, 64, 24, 40),
        (256, 128, 0, 128, 10, 10),
        (128, 128, 0, 64, 20, 20),
        (384, 256, 0, 256, 20, 20),
        (256, 256, 64, 128, 40, 40),
        (384, 256, 0, 256, 12, 20),
        (256, 256, 64, 128, 24, 40),
        (384, 256, 0, 256, 14, 14),
        (256, 256, 64, 128, 28, 28),
    ] {
        let low = Tensor::randn([1, c, x, y], 0., 0.4, &mut rng);
        let high = Tensor::randn([1, h, x * 2, y * 2], 0., 0.4, &mut rng);
        let detail = (extra > 0).then(|| Tensor::randn([1, extra, x * 2, y * 2], 0., 0.4, &mut rng));
        let weights = Tensor::randn([o, c + h + extra, 1, 1], 0., 0.05, &mut rng);
        let b = Tensor::randn([o], 0., 0.5, &mut rng);
        let act = Some(UnaryOp::Silu);
        let fast = || folo_core::cpu::try_project_upcat2x_silu(&low, &high, detail.as_ref(), &weights, &b);
        if fast()?.is_none() {
            println!("{c}+{h}+{extra}->{o} at {x}x{y} uses resize + convolution at this worker count");
            continue;
        }
        let run = |i: usize| -> Result<Tensor> {
            if i == 0 {
                let up = low.upsample_nearest2d(2)?;
                let parts = [&up, &high, detail.as_ref().unwrap_or(&high)];
                Tensor::conv2d_act_cat(
                    &parts[..2 + usize::from(extra > 0)],
                    &weights,
                    Some(&b),
                    &Conv2dParams::default(),
                    act,
                )
            } else {
                Ok(fast()?.unwrap())
            }
        };
        let (ref0, ref1) = (run(0)?.to_vec::<f32>()?, run(1)?.to_vec::<f32>()?);
        let neq = ref0.iter().zip(&ref1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(neq, 0, "{c}+{h}+{extra}->{o} at {x}x{y}");
        let [a, b] = compare(run)?;
        println!("{c}+{h}+{extra}->{o} at {x}x{y} {a:.2}us -> {b:.2}us {:.3}x", a / b);
    }
    for (c, o, h, w) in [
        (16, 32, 320, 320),
        (64, 64, 160, 160),
        (128, 128, 80, 80),
        (16, 32, 192, 320),
        (64, 64, 96, 160),
        (128, 128, 48, 80),
        (64, 64, 80, 80),
        (16, 32, 640, 640),
        (64, 64, 320, 320),
        (128, 128, 160, 160),
    ] {
        let x = Tensor::randn([1, c, h, w], 0., 0.5, &mut rng);
        let weight = Tensor::randn([o, c, 3, 3], 0., 0.04, &mut rng);
        let bias = Tensor::randn([o], 0., 0.3, &mut rng);
        let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
        let fast = || folo_core::cpu::try_downsample_silu(&x, &weight, &bias);
        let Some(y) = fast()? else {
            println!("stride 2 {c}->{o} at {h}x{w} uses the ordinary convolution");
            continue;
        };
        let run = |i| match i {
            0 => x.conv2d_act(&weight, Some(&bias), &p, Some(UnaryOp::Silu)),
            _ => Ok(fast()?.unwrap()),
        };
        let max_error = compare_downsampling(&y, &run(0)?)?;
        let [a, b] = compare(run)?;
        println!("stride 2 {c}->{o} at {h}x{w} {a:.2}us -> {b:.2}us {:.3}x max error {max_error:.3e}", a / b);
    }
    check_trained();
    Ok(())
}

fn compare(run: impl Fn(usize) -> Result<Tensor>) -> Result<[f64; 2]> {
    let mut timings = [vec![], vec![]];
    for r in 0..110 {
        for i in [r % 2, 1 - r % 2] {
            let t = Instant::now();
            black_box(run(i)?);
            if r >= 9 {
                timings[i].push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    let [a, b] = timings.map(|mut ts| {
        ts.sort_by(f64::total_cmp);
        ts[ts.len() / 2]
    });

    Ok([a, b])
}

fn compare_downsampling(y: &Tensor, reference: &Tensor) -> Result<f32> {
    assert_eq!(y.dims(), reference.dims());
    let mut max_error = 0f32;
    for (x, y) in y.to_vec::<f32>()?.into_iter().zip(reference.to_vec::<f32>()?) {
        let err = (x - y).abs();
        assert!(err < 3e-5 + 1e-5 * y.abs(), "transformed {x}, direct {y}, error {err}");
        max_error = max_error.max(err);
    }
    Ok(max_error)
}

// Tracing materializes the actual resize and concatenation. Compare both heads
// before thresholds or NMS can hide a difference.
fn check_trained() {
    use folo_vision::predict::{PredictConfig, Predictor, letterbox_on_host};
    let Some((weights, dir)) = common::env_weights_images(
        "Trained check skipped. Set FOLO_BENCH_WEIGHTS and FOLO_BENCH_IMAGES to include it.",
    ) else {
        return;
    };
    let pred = Predictor::open(&weights, PredictConfig::default()).expect("FOLO-n weights");
    let m = pred.model();
    assert_eq!(m.config().scale, "n", "trained check needs FOLO-n");
    let images = common::load_images(dir, common::env("FOLO_BENCH_IMAGES_N", 16));
    assert!(!images.is_empty(), "empty image folder");
    for (w, h) in [(640, 640), (640, 384)] {
        let mut count = 0;
        let mut accepted = [0; 3];
        let mut layer_errors = [0f32; 3];
        for (i, img) in images.iter().enumerate() {
            let lb = folo_data::Letterbox::compute(img.width, img.height, w, h, &Default::default());
            let x = letterbox_on_host(std::slice::from_ref(img), &[lb]).unwrap();
            let fast = m.forward(&x).unwrap();
            let reference = m
                .forward_traced(&x, &mut |index, activation| {
                    let conv = match index {
                        0 => &m.backbone.down2.conv,
                        2 => &m.backbone.down3.conv,
                        4 => &m.backbone.down4.conv,
                        _ => return,
                    };
                    let bias = conv.bias.as_ref().expect("fused bias");
                    let Some(y) =
                        folo_core::cpu::try_downsample_silu(activation, &conv.weight, bias).unwrap()
                    else {
                        return;
                    };
                    let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
                    let plain =
                        activation.conv2d_act(&conv.weight, Some(bias), &p, Some(UnaryOp::Silu)).unwrap();
                    let err = compare_downsampling(&y, &plain).unwrap();
                    accepted[index / 2] += 1;
                    layer_errors[index / 2] = layer_errors[index / 2].max(err);
                })
                .unwrap();
            for (head, a, b) in
                [("boxes", fast.box_raw, reference.box_raw), ("classes", fast.cls_raw, reference.cls_raw)]
            {
                assert_eq!(a.dims(), b.dims());
                let bits = |v: Tensor| v.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits);
                count += a.numel();
                assert!(bits(a).eq(bits(b)), "image {i}, {w}x{h}, {head}");
            }
        }
        println!("Trained {w}x{h} downsampling: accepted {accepted:?}, max errors {layer_errors:?}");
        println!("Trained {w}x{h}: {count} bit-identical logits across {} images", images.len());
    }
}
