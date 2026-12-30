//! LayerNorm, RMSNorm, Softmax backward, depthwise conv2d, BatchNorm, arg_reduce, column sum, and mixed optim throughput.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType as CoreDType, Tensor, no_grad};
use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::norm::{self, BnAct, BnDesc, BnRunning};
use folo_gpu::kernels::optim;
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::kernels::reduce::{self, ReduceOp};
use folo_gpu::{DType, UnaryOp};

fn variants(x: &Tensor, g: &Tensor, elems: usize, f16: bool) -> Vec<(&'static str, Tensor, Tensor, f64)> {
    let mut out = vec![("", x.clone(), g.clone(), (elems * 4) as f64)];
    if f16 {
        out.push((
            "f16 ",
            x.to_dtype(CoreDType::F16).unwrap(),
            g.to_dtype(CoreDType::F16).unwrap(),
            (elems * 2) as f64,
        ));
    }
    out
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("norm_softmax") else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(42);
    let run_dev = |label: String, traffic: f64, f: &mut dyn FnMut()| {
        common::row(48, (3, 1), &label, common::time_dev(dev, f), traffic);
    };
    let run_ctx = |prec: (usize, usize), label: String, units: f64, f: &mut dyn FnMut()| {
        common::row(48, prec, &label, common::time_ctx(&ctx, common::STD, f), units);
    };

    println!("{:<48} {:>10} {:>10}", "case", "ms", "GB/s");
    for &(rows, d) in &[(4096usize, 768usize), (16384, 512), (2048, 2048)] {
        let x = Tensor::randn([rows, d], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let g = Tensor::randn([rows, d], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let w = Tensor::ones([d]).to_device(dev).unwrap();
        let b = Tensor::zeros([d]).to_device(dev).unwrap();
        let (xl, wl, bl) =
            (x.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
        for (pfx, xi, gi, sz) in variants(&x, &g, rows * d, has_f16) {
            let xil = xi.detach().requires_grad_();
            run_dev(format!("{pfx}layer_norm fwd [{rows}x{d}]"), 2.0 * sz, &mut || {
                let _ng = no_grad();
                drop(xi.layer_norm(Some(&w), Some(&b), 1e-5).unwrap());
            });
            run_dev(format!("{pfx}layer_norm fwd+bwd [{rows}x{d}]"), 5.0 * sz, &mut || {
                drop(xil.layer_norm(Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&gi).unwrap());
            });
            run_dev(format!("{pfx}rms_norm fwd [{rows}x{d}]"), 2.0 * sz, &mut || {
                let _ng = no_grad();
                drop(xi.rms_norm(Some(&w), 1e-5).unwrap());
            });
            run_dev(format!("{pfx}rms_norm fwd+bwd [{rows}x{d}]"), 5.0 * sz, &mut || {
                drop(xil.rms_norm(Some(&wl), 1e-5).unwrap().backward_with(&gi).unwrap());
            });
        }
        let bytes = (rows * d * 4) as f64;
        run_dev(format!("softmax fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.softmax(1).unwrap().backward_with(&g).unwrap());
        });
        run_dev(format!("log_softmax fwd+bwd [{rows}x{d}]"), 5.0 * bytes, &mut || {
            drop(xl.log_softmax(1).unwrap().backward_with(&g).unwrap());
        });
    }

    println!("\n{:<48} {:>10} {:>10}", "group_norm", "ms", "GB/s");
    for &(n, c, h, w_dim, groups) in &[
        (8usize, 64usize, 64usize, 64usize, 32usize),
        (8, 128, 32, 32, 32),
        (8, 256, 16, 16, 32),
        (4, 512, 8, 8, 32),
    ] {
        let x = Tensor::randn([n, c, h, w_dim], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let g = Tensor::randn([n, c, h, w_dim], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let wt = Tensor::ones([c]).to_device(dev).unwrap();
        let bi = Tensor::zeros([c]).to_device(dev).unwrap();
        let (wl, bl) = (wt.detach().requires_grad_(), bi.detach().requires_grad_());
        for (pfx, xi, gi, sz) in variants(&x, &g, n * c * h * w_dim, has_f16) {
            let xil = xi.detach().requires_grad_();
            run_dev(format!("{pfx}gn [{n},{c},{h},{w_dim}] g={groups} fwd"), 2.0 * sz, &mut || {
                let _ng = no_grad();
                drop(xi.group_norm(groups, Some(&wt), Some(&bi), 1e-5).unwrap());
            });
            run_dev(format!("{pfx}gn [{n},{c},{h},{w_dim}] g={groups} fwd+bwd"), 5.0 * sz, &mut || {
                drop(xil.group_norm(groups, Some(&wl), Some(&bl), 1e-5).unwrap().backward_with(&gi).unwrap());
            });
        }
    }
    let (o, d, inn) = (8usize, 16usize, 8400usize);
    let x = Tensor::randn([o, d, inn], 0.0, 1.0, &mut rng).to_device(dev).unwrap().detach().requires_grad_();
    let g = Tensor::randn([o, d, inn], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    run_dev(format!("softmax cols fwd+bwd [{o}x{d}x{inn}]"), 5.0 * (o * d * inn * 4) as f64, &mut || {
        drop(x.softmax(1).unwrap().backward_with(&g).unwrap());
    });

    let dtypes = common::dtypes(&ctx);
    println!("\n{:<48} {:>10} {:>10}", "depthwise conv2d", "ms", "GFLOPS");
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
            run_ctx((3, 0), format!("{pfx}{name}"), flops, &mut || {
                conv::conv2d(&ctx, &d, x.raw(), wt.raw(), Some(b.raw()), y.raw()).unwrap();
            });
            let gx = ctx.alloc(dt.bytes(n * c * h * w)).unwrap();
            run_ctx((3, 0), format!("{pfx}bwd_in {name}"), flops, &mut || {
                conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), gx.raw()).unwrap();
            });
        }
    }

    println!("\n{:<48} {:>10} {:>10}", "batch_norm + silu", "ms", "GB/s");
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
            let (elems, bytes) = (n * c * h * w, (n * c * h * w * dt.size()) as f64);
            let [x, g] = [0; 2].map(|_| common::alloc_zeroed(&ctx, dt.bytes(elems)));
            let [y, dx] = [0; 2].map(|_| ctx.alloc(dt.bytes(elems)).unwrap());
            let [wt, b, rm, rv] = [0; 4].map(|_| common::alloc_zeroed(&ctx, DType::F32.bytes(c)));
            let [mean, inv, dw, db] = [0; 4].map(|_| ctx.alloc(DType::F32.bytes(c)).unwrap());
            let desc = BnDesc { n, c, hw: h * w, act: BnAct::Silu, dtype: dt };
            run_ctx((4, 1), format!("{pfx}{label} fwd"), 2.0 * bytes, &mut || {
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
            run_ctx((4, 1), format!("{pfx}{label} bwd"), 3.0 * bytes, &mut || {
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
        }
    }

    println!("\n{:<48} {:>10} {:>10}", "arg_reduce / column sum / mixed optim", "ms", "GB/s");
    for &(label, rows, r) in &[
        ("argmax [8400, 80]", 8400usize, 80usize),
        ("argmax [4096, 1024]", 4096, 1024),
        ("argmax [64, 8400]", 64, 8400),
        ("argmax [1, 65536]", 1, 65536),
    ] {
        let x = common::alloc_zeroed(&ctx, DType::F32.bytes(rows * r));
        let y = ctx.alloc(DType::F32.bytes(rows * 2)).unwrap();
        run_ctx((4, 1), label.into(), (rows * r * 4 + rows * 8) as f64, &mut || {
            reduce::arg_reduce(&ctx, true, x.raw(), y.raw(), rows, r, 1).unwrap();
        });
    }
    // Column sums: the gradient of a linear layer's bias over `r` tokens.
    for (r, d) in [(1024usize, 384usize), (4096, 384), (4096, 1152), (16384, 384)] {
        let x = common::alloc_zeroed(&ctx, DType::F32.bytes(r * d));
        let y = ctx.alloc(DType::F32.bytes(d)).unwrap();
        run_ctx((4, 1), format!("column sum [{r}, {d}]"), (r * d * 4) as f64, &mut || {
            reduce::reduce_split(&ctx, ReduceOp::Sum, x.raw(), y.raw(), 1, r, d, DType::F32).unwrap();
        });
    }
    let lens: Vec<usize> = (0..15).map(|_| 1usize << 20).chain([3]).collect();
    let total: usize = lens.iter().sum();
    let many = common::alloc_many_optim(&ctx, &lens);
    let items = common::many_items(&many, &lens);
    let adamw = common::adamw_sample();
    run_ctx((4, 1), "adamw_many mixed (15x1Mi + 3)".into(), 7.0 * (total * 4) as f64, &mut || {
        optim::optimizer_step_many(&ctx, &adamw, &items).unwrap()
    });
}
