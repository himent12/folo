//! LayerNorm, RMSNorm, Softmax backward, depthwise conv2d, BatchNorm, arg_reduce, and mixed optim throughput.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType as CoreDType, Tensor, no_grad};
use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::norm::{self, BnAct, BnDesc, BnRunning};
use folo_gpu::kernels::optim::{self, ManyItem};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::kernels::reduce;
use folo_gpu::{DType, UnaryOp};

fn main() {
    let Some((dev, ctx)) = common::init_dev("norm_softmax") else { return };
    println!("adapter: {}", ctx.summary());
    println!("{:<48} {:>9} {:>10}", "case", "ms", "GB/s");

    let run_dev = |label: String, traffic: f64, f: &mut dyn FnMut()| {
        let s = common::time_dev(dev, f);
        println!("{label:<48} {:>9.3} {:>10.1}", s * 1e3, traffic / s / 1e9);
    };
    let mut rng = Rng::seed(42);
    for &(rows, d) in &[(4096usize, 768usize), (16384, 512), (2048, 2048)] {
        let bytes = (rows * d * 4) as f64;
        let x = Tensor::randn([rows, d], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let g = Tensor::randn([rows, d], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let w = Tensor::ones([d]).to_device(dev).unwrap();
        let b = Tensor::zeros([d]).to_device(dev).unwrap();
        let (xl, wl, bl) =
            (x.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
        run_dev(format!("layer_norm fwd [{rows}x{d}]"), 2.0 * bytes, &mut || {
            let _ng = no_grad();
            drop(x.layer_norm(Some(&w), Some(&b), 1e-5).unwrap());
        });
        run_dev(format!("layer_norm fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.layer_norm(Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&g).unwrap());
        });
        run_dev(format!("rms_norm fwd [{rows}x{d}]"), 2.0 * bytes, &mut || {
            let _ng = no_grad();
            drop(x.rms_norm(Some(&w), 1e-5).unwrap());
        });
        run_dev(format!("rms_norm fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.rms_norm(Some(&wl), 1e-5).unwrap().backward_with(&g).unwrap());
        });
        if folo_core::backend::computes_f16(dev) {
            let hbytes = (rows * d * 2) as f64;
            let x16 = x.to_dtype(CoreDType::F16).unwrap();
            let g16 = g.to_dtype(CoreDType::F16).unwrap();
            let xl16 = x16.detach().requires_grad_();
            run_dev(format!("f16 layer_norm fwd [{rows}x{d}]"), 2.0 * hbytes, &mut || {
                let _ng = no_grad();
                drop(x16.layer_norm(Some(&w), Some(&b), 1e-5).unwrap());
            });
            run_dev(format!("f16 layer_norm fwd+bwd [{rows}x{d}]"), 5.0 * hbytes, &mut || {
                drop(xl16.layer_norm(Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&g16).unwrap());
            });
            run_dev(format!("f16 rms_norm fwd [{rows}x{d}]"), 2.0 * hbytes, &mut || {
                let _ng = no_grad();
                drop(x16.rms_norm(Some(&w), 1e-5).unwrap());
            });
            run_dev(format!("f16 rms_norm fwd+bwd [{rows}x{d}]"), 5.0 * hbytes, &mut || {
                drop(xl16.rms_norm(Some(&wl), 1e-5).unwrap().backward_with(&g16).unwrap());
            });
        }
        run_dev(format!("softmax fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.softmax(1).unwrap().backward_with(&g).unwrap());
        });
        run_dev(format!("log_softmax fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.log_softmax(1).unwrap().backward_with(&g).unwrap());
        });
    }
    println!("\n{:<48} {:>9} {:>10}", "group_norm", "ms", "GB/s");
    for &(n, c, h, w_dim, groups) in &[
        (8usize, 64usize, 64usize, 64usize, 32usize),
        (8, 128, 32, 32, 32),
        (8, 256, 16, 16, 32),
        (4, 512, 8, 8, 32),
    ] {
        let elems = n * c * h * w_dim;
        let x = Tensor::randn([n, c, h, w_dim], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let g = Tensor::randn([n, c, h, w_dim], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let wt = Tensor::ones([c]).to_device(dev).unwrap();
        let bi = Tensor::zeros([c]).to_device(dev).unwrap();
        let (xl, wl, bl) =
            (x.detach().requires_grad_(), wt.detach().requires_grad_(), bi.detach().requires_grad_());
        let bytes = (elems * 4) as f64;
        run_dev(format!("gn [{n},{c},{h},{w_dim}] g={groups} fwd"), 2.0 * bytes, &mut || {
            let _ng = no_grad();
            drop(x.group_norm(groups, Some(&wt), Some(&bi), 1e-5).unwrap());
        });
        run_dev(format!("gn [{n},{c},{h},{w_dim}] g={groups} fwd+bwd"), 5.0 * bytes, &mut || {
            drop(xl.group_norm(groups, Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&g).unwrap());
        });
        if folo_core::backend::computes_f16(dev) {
            let x16 = x.to_dtype(CoreDType::F16).unwrap();
            let g16 = g.to_dtype(CoreDType::F16).unwrap();
            let xl16 = x16.detach().requires_grad_();
            let hbytes = (elems * 2) as f64;
            run_dev(format!("f16 gn [{n},{c},{h},{w_dim}] g={groups} fwd"), 2.0 * hbytes, &mut || {
                let _ng = no_grad();
                drop(x16.group_norm(groups, Some(&wt), Some(&bi), 1e-5).unwrap());
            });
            run_dev(format!("f16 gn [{n},{c},{h},{w_dim}] g={groups} fwd+bwd"), 5.0 * hbytes, &mut || {
                drop(
                    xl16.group_norm(groups, Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&g16).unwrap(),
                );
            });
        }
    }
    {
        let (o, d, inn) = (8usize, 16usize, 8400usize);
        let x =
            Tensor::randn([o, d, inn], 0.0, 1.0, &mut rng).to_device(dev).unwrap().detach().requires_grad_();
        let g = Tensor::randn([o, d, inn], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        run_dev(format!("softmax cols fwd+bwd [{o}x{d}x{inn}]"), 5.0 * (o * d * inn * 4) as f64, &mut || {
            drop(x.softmax(1).unwrap().backward_with(&g).unwrap());
        });
    }

    let dtypes = common::dtypes(&ctx);
    println!("\n{:<48} {:>9} {:>10}", "depthwise conv2d", "ms", "GFLOPS");
    let dw_cases = [
        ("dw 3x3 s1 p1  8x128x80x80", 8usize, 128usize, 80usize, 80usize, 3usize, 1usize, 1usize),
        ("dw 5x5 s1 p2  8x128x80x80", 8, 128, 80, 80, 5, 1, 2),
        ("dw 7x7 s1 p3  8x128x80x80", 8, 128, 80, 80, 7, 1, 3),
        ("dw 7x7 s1 p3  8x256x40x40", 8, 256, 40, 40, 7, 1, 3),
        ("dw 3x3 s2 p1  8x128x80x80", 8, 128, 80, 80, 3, 2, 1),
    ];
    for &dt in dtypes {
        let pfx = if dt == DType::F16 { "f16 " } else { "" };
        for &(name, n, c, h, w, k, st, pad) in &dw_cases {
            let d = Conv2dDesc {
                n,
                c_in: c,
                h,
                w,
                c_out: c,
                groups: c,
                win: Window2d::square(k, st, pad),
                act: UnaryOp::Silu,
                dtype: dt,
            };
            let (x, wt, b, y) = common::alloc_conv_bufs(&ctx, &d);
            let flops = d.flops().unwrap();
            let s = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
                conv::conv2d(&ctx, &d, x.raw(), wt.raw(), Some(b.raw()), y.raw()).unwrap();
            });
            println!("{:<48} {:>9.3} {:>10.0}", format!("{pfx}{name}"), s * 1e3, flops / s / 1e9);
            let gx = ctx.alloc(dt.bytes(n * c * h * w)).unwrap();
            let sb = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
                conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), gx.raw()).unwrap();
            });
            println!("{:<48} {:>9.3} {:>10.0}", format!("{pfx}bwd_in {name}"), sb * 1e3, flops / sb / 1e9);
        }
    }

    println!("\n{:<48} {:>9} {:>10}", "batch_norm + silu", "ms", "GB/s");
    for &dt in dtypes {
        let pfx = if dt == DType::F16 { "f16 " } else { "" };
        for &(label, n, c, h, w) in &[
            ("bn [16,512,20,20]", 16usize, 512usize, 20usize, 20usize),
            ("bn [16,256,20,20]", 16, 256, 20, 20),
            ("bn [8,256,20,20]", 8, 256, 20, 20),
            ("bn [4,256,40,40]", 4, 256, 40, 40),
            ("bn [16,128,40,40]", 16, 128, 40, 40),
            ("bn [16,64,80,80]", 16, 64, 80, 80),
            ("bn [4,64,21,21] odd", 4, 64, 21, 21),
        ] {
            let elems = n * c * h * w;
            let bytes = (elems * dt.size()) as f64;
            let [x, g] = [0; 2].map(|_| common::alloc_zeroed(&ctx, dt.bytes(elems)));
            let [y, dx] = [0; 2].map(|_| ctx.alloc(dt.bytes(elems)).unwrap());
            let [wt, b, rm, rv] = [0; 4].map(|_| common::alloc_zeroed(&ctx, DType::F32.bytes(c)));
            let [mean, inv, dw, db] = [0; 4].map(|_| ctx.alloc(DType::F32.bytes(c)).unwrap());
            let desc = BnDesc { n, c, hw: h * w, act: BnAct::Silu, dtype: dt };
            let sf = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
                let run = BnRunning { mean: rm.raw(), var: rv.raw(), momentum: 0.03 };
                norm::batch_norm_forward(
                    &ctx,
                    &desc,
                    x.raw(),
                    wt.raw(),
                    b.raw(),
                    1e-3,
                    Some(run),
                    y.raw(),
                    mean.raw(),
                    inv.raw(),
                )
                .unwrap();
            });
            println!(
                "{:<48} {:>9.4} {:>10.1}",
                format!("{pfx}{label} fwd"),
                sf * 1e3,
                2.0 * bytes / sf / 1e9
            );
            let sb = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
                norm::batch_norm_backward(
                    &ctx,
                    &desc,
                    x.raw(),
                    g.raw(),
                    wt.raw(),
                    b.raw(),
                    mean.raw(),
                    inv.raw(),
                    dx.raw(),
                    dw.raw(),
                    db.raw(),
                )
                .unwrap();
            });
            println!(
                "{:<48} {:>9.4} {:>10.1}",
                format!("{pfx}{label} bwd"),
                sb * 1e3,
                3.0 * bytes / sb / 1e9
            );
        }
    }

    println!("\n{:<48} {:>9} {:>10}", "arg_reduce / mixed optim", "ms", "GB/s");
    for &(label, rows, r) in &[
        ("argmax [8400, 80]", 8400usize, 80usize),
        ("argmax [4096, 1024]", 4096, 1024),
        ("argmax [64, 8400]", 64, 8400),
        ("argmax [1, 65536]", 1, 65536),
    ] {
        let x = common::alloc_zeroed(&ctx, DType::F32.bytes(rows * r));
        let y = ctx.alloc(DType::F32.bytes(rows * 2)).unwrap();
        let s = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
            reduce::arg_reduce(&ctx, true, x.raw(), y.raw(), rows, r, 1).unwrap();
        });
        println!("{label:<48} {:>9.4} {:>10.1}", s * 1e3, (rows * r * 4 + rows * 8) as f64 / s / 1e9);
    }
    {
        let lens: Vec<usize> = (0..15).map(|_| 1usize << 20).chain([3]).collect();
        let total: usize = lens.iter().sum();
        let mk = || lens.iter().map(|&n| common::alloc_zeroed(&ctx, DType::F32.bytes(n))).collect::<Vec<_>>();
        let (ps, gs, s0s, s1s) = (mk(), mk(), mk(), mk());
        let items: Vec<_> = (0..lens.len())
            .map(|i| ManyItem {
                p: ps[i].raw(),
                g: gs[i].raw(),
                s0: Some(s0s[i].raw()),
                s1: Some(s1s[i].raw()),
                n: lens[i],
            })
            .collect();
        let adamw = common::adamw_sample();
        let s = common::time_ctx(&ctx, 0.15, 3, 1, 3, 300, || {
            optim::optimizer_step_many(&ctx, &adamw, &items).unwrap()
        });
        println!(
            "{:<48} {:>9.4} {:>10.1}",
            "adamw_many mixed (15x1Mi + 3)",
            s * 1e3,
            7.0 * (total * 4) as f64 / s / 1e9
        );
    }
}
