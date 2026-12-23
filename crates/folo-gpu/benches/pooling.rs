//! Micro-benchmark for GPU pooling, global average pooling, and 2x upsample backward kernels.

mod common;

use folo_gpu::DType;
use folo_gpu::kernels::pool_grad::{self, Pool2d};
use folo_gpu::kernels::pooling::{self, Window2d};

fn main() {
    let Some(ctx) = common::init_ctx("pooling") else { return };
    let [a, b_buf] = [0; 2].map(|_| common::alloc_zeroed(&ctx, DType::F32.bytes(16 * 128 * 160 * 160)));
    let idx = common::alloc_zeroed(&ctx, DType::F32.bytes(16 * 128 * 80 * 80 * 2));
    println!("{:<52} {:>10} {:>10}", "case", "ms", "GB/s");
    let run = |name: String, traffic: f64, f: &mut dyn FnMut()| {
        common::row(52, (4, 0), &name, common::time_ctx(&ctx, common::FAST, f), traffic);
    };

    for &dt in common::dtypes(&ctx) {
        let eb = dt.size() as f64;
        for (label, planes, h, w, win) in [
            ("max_val SPPF 5x5 s1 [16,256,20,20]", 16 * 256, 20, 20, Window2d::square(5, 1, 2)),
            ("max_val SPPF 5x5 s1 [16,256,40,40]", 16 * 256, 40, 40, Window2d::square(5, 1, 2)),
            ("max_val 3x3 s1 [16,128,80,80]", 16 * 128, 80, 80, Window2d::square(3, 1, 1)),
            ("max_val 2x2 s2 [16,128,80,80]", 16 * 128, 80, 80, Window2d::square(2, 2, 0)),
        ] {
            let (oh, ow) = win.output(h, w).unwrap();
            run(format!("{label} {dt:?}"), (planes * (h * w + oh * ow)) as f64 * eb, &mut || {
                pooling::max_pool2d(&ctx, a.raw(), b_buf.raw(), planes, h, w, &win, dt).unwrap();
            });
        }
        for (label, b, c, h, w) in [
            ("sppf_unfused 3x5x5 [1,128,20,20]", 1, 128, 20, 20),
            ("sppf_unfused 3x5x5 [16,128,20,20]", 16, 128, 20, 20),
            ("sppf_unfused 3x5x5 [1,256,20,20]", 1, 256, 20, 20),
            ("sppf_unfused 3x5x5 [16,256,20,20]", 16, 256, 20, 20),
            ("sppf_unfused 3x5x5 [16,192,40,40]", 16, 192, 40, 40),
        ] {
            let win = Window2d::square(5, 1, 2);
            let planes = b * c;
            let traffic_unfused = (6 * planes * h * w) as f64 * eb;
            let traffic_fused = (5 * planes * h * w) as f64 * eb;
            run(format!("{label} {dt:?}"), traffic_unfused, &mut || {
                pooling::max_pool2d(&ctx, a.raw(), b_buf.raw(), planes, h, w, &win, dt).unwrap();
                pooling::max_pool2d(&ctx, b_buf.raw(), a.raw(), planes, h, w, &win, dt).unwrap();
                pooling::max_pool2d(&ctx, a.raw(), b_buf.raw(), planes, h, w, &win, dt).unwrap();
            });
            run(
                format!("{} {dt:?}", label.replacen("sppf_unfused", "sppf_maxpool3", 1)),
                traffic_fused,
                &mut || {
                    pooling::sppf_maxpool3(&ctx, a.raw(), b_buf.raw(), [b, c, h, w], dt).unwrap();
                },
            );
        }
        for (label, planes, h, w, k, p) in [
            ("max_idx SPPF 5x5 s1 [16,256,20,20]", 16 * 256, 20, 20, 5, 2),
            ("max_idx SPPF 5x5 s1 [16,256,40,40]", 16 * 256, 40, 40, 5, 2),
            ("max_idx 3x3 s1 [16,128,80,80]", 16 * 128, 80, 80, 3, 1),
        ] {
            let win = Pool2d { kernel: (k, k), stride: (1, 1), padding: (p, p) };
            let (oh, ow) = win.output(h, w).unwrap();
            let traffic = (planes * h * w) as f64 * eb + (planes * oh * ow) as f64 * (eb + 8.0);
            run(format!("{label} {dt:?}"), traffic, &mut || {
                pool_grad::max_pool2d_indices(
                    &ctx,
                    a.raw(),
                    b_buf.raw(),
                    idx.raw(),
                    (planes, h, w),
                    &win,
                    dt,
                )
                .unwrap();
            });
            run(format!("{} {dt:?}", label.replacen("max_idx", "max_bwd", 1)), traffic, &mut || {
                pool_grad::max_pool2d_backward(
                    &ctx,
                    b_buf.raw(),
                    idx.raw(),
                    a.raw(),
                    (planes, h, w),
                    &win,
                    dt,
                )
                .unwrap();
            });
        }
        for (label, planes, h, w) in [
            ("upsample_bwd 2x2 [16,128,40->20]", 16 * 128, 20, 20),
            ("upsample_bwd 2x2 [16,64,80->40]", 16 * 64, 40, 40),
            ("upsample_bwd 2x2 [16,128,160->80]", 16 * 128, 80, 80),
        ] {
            run(format!("{label} {dt:?}"), (planes * 5 * h * w) as f64 * eb, &mut || {
                pool_grad::upsample_nearest2d_backward(
                    &ctx,
                    a.raw(),
                    b_buf.raw(),
                    (planes, h, w),
                    (2, 2),
                    dt,
                )
                .unwrap();
            });
        }
        let avg2 = Pool2d { kernel: (2, 2), stride: (2, 2), padding: (0, 0) };
        for (label, planes, h, w) in
            [("[16,128,80,80]", 16 * 128, 80, 80), ("[16,128,160,160]", 16 * 128, 160, 160)]
        {
            let traffic = (planes * (h * w + (h / 2) * (w / 2))) as f64 * eb;
            run(format!("avg_pool 2x2 s2 fwd {label} {dt:?}"), traffic, &mut || {
                pool_grad::avg_pool2d(&ctx, a.raw(), b_buf.raw(), (planes, h, w), &avg2, dt).unwrap();
            });
            run(format!("avg_pool 2x2 s2 bwd {label} {dt:?}"), traffic, &mut || {
                pool_grad::avg_pool2d_backward(&ctx, b_buf.raw(), a.raw(), (planes, h, w), &avg2, dt)
                    .unwrap();
            });
        }
    }

    for (label, planes, h, w) in [
        ("[16,512,20,20]", 16 * 512, 20, 20),
        ("[16,256,40,40]", 16 * 256, 40, 40),
        ("[1,64,160,160]", 64, 160, 160),
    ] {
        let traffic = (planes * (h * w + 1)) as f64 * 4.0;
        run(format!("adaptive_avg GAP 1x1 fwd {label}"), traffic, &mut || {
            pool_grad::adaptive_avg_pool2d(&ctx, a.raw(), b_buf.raw(), (planes, h, w), (1, 1)).unwrap();
        });
        run(format!("adaptive_avg GAP 1x1 bwd {label}"), traffic, &mut || {
            pool_grad::adaptive_avg_pool2d_backward(&ctx, b_buf.raw(), a.raw(), (planes, h, w), (1, 1))
                .unwrap();
        });
    }
}
