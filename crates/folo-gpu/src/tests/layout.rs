//! Permute / transpose, concat, upsample, max_pool2d and casts.

use super::{Rng, close, f16_round, gpu, sq, tensor, to_f16, win};
use crate::kernels::pooling::Window2d;
use crate::{DType, GpuTensor};

fn cpu_permute(x: &[f32], shape: &[usize], perm: &[usize]) -> Vec<f32> {
    let r = shape.len();
    let mut strides = vec![1; r];
    (0..r.saturating_sub(1)).rev().for_each(|i| strides[i] = strides[i + 1] * shape[i + 1]);
    let out: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    (0..out.iter().product())
        .map(|i| {
            let (mut rem, mut src) = (i, 0);
            for d in (0..r).rev() {
                (src, rem) = (src + (rem % out[d]) * strides[perm[d]], rem / out[d]);
            }
            x[src]
        })
        .collect()
}

#[test]
fn permute_and_transpose() {
    let (ctx, mut rng) = (gpu!(), Rng::new(30));
    for &(shape, perm) in &[
        (&[2usize, 3, 4, 5][..], &[0usize, 2, 3, 1][..]),
        (&[2, 3, 4, 5], &[0, 3, 1, 2]),
        (&[37, 45], &[1, 0]),
        (&[3, 65, 33], &[0, 2, 1]),
        (&[2, 3, 4, 5], &[3, 1, 0, 2]),
        (&[2, 3, 4], &[0, 1, 2]),
        (&[1, 6, 1, 7], &[3, 2, 1, 0]),
        (&[2, 2, 2, 2, 2, 2], &[5, 3, 1, 4, 2, 0]),
    ] {
        let x = rng.vec(shape.iter().product(), -1.0, 1.0);
        let got = tensor(&ctx, &x, shape).permute(perm).unwrap();
        let ws: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        assert_eq!((got.shape(), got.to_vec().unwrap()), (ws.as_slice(), cpu_permute(&x, shape, perm)));
    }
    let gx = tensor(&ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(gx.transpose(0, 1).unwrap().to_vec().unwrap(), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert!(gx.permute(&[0, 0]).is_err());
}

#[test]
fn concat_along_dims() {
    let (ctx, mut rng) = (gpu!(), Rng::new(31));
    let cases: &[(&[&[usize]], usize)] = &[
        (&[&[2, 3, 5, 5], &[2, 1, 5, 5], &[2, 4, 5, 5]], 1),
        (&[&[2, 8, 4, 4], &[2, 4, 4, 4]], 1),
        (&[&[1, 8, 4, 4], &[1, 4, 4, 4]], 1),
        (&[&[3, 2], &[1, 2]], 0),
        (&[&[2, 3], &[2, 1], &[2, 2]], 1),
    ];
    for &(shapes, dim) in cases {
        let data: Vec<Vec<f32>> = shapes.iter().map(|s| rng.vec(s.iter().product(), -1.0, 1.0)).collect();
        let parts: Vec<GpuTensor> = data.iter().zip(shapes).map(|(d, s)| tensor(&ctx, d, s)).collect();
        let refs: Vec<&GpuTensor> = parts.iter().collect();
        let mut want = Vec::new();
        for o in 0..shapes[0][..dim].iter().product() {
            for (d, s) in data.iter().zip(shapes) {
                let row: usize = s[dim..].iter().product();
                want.extend_from_slice(&d[o * row..(o + 1) * row]);
            }
        }
        assert_eq!(GpuTensor::concat(&refs, dim).unwrap().to_vec().unwrap(), want);
    }
    assert!(
        GpuTensor::concat(
            &[
                &GpuTensor::zeros(&ctx, &[2, 3], DType::F32).unwrap(),
                &GpuTensor::zeros(&ctx, &[3, 3], DType::F32).unwrap()
            ],
            1
        )
        .is_err()
    );
}

#[test]
fn upsample_nearest() {
    let (ctx, mut rng) = (gpu!(), Rng::new(32));
    for (h, w, oh, ow) in [(5, 4, 10, 8), (3, 3, 8, 5), (6, 6, 3, 3)] {
        let x = rng.vec(6 * h * w, -1.0, 1.0);
        let got = tensor(&ctx, &x, &[2, 3, h, w]).upsample_nearest2d(oh, ow).unwrap().to_vec().unwrap();
        let want: Vec<f32> = (0..6 * oh * ow)
            .map(|i| x[((i / (oh * ow)) * h + ((i / ow) % oh) * h / oh) * w + (i % ow) * w / ow])
            .collect();
        assert_eq!(got, want);
    }
}

fn cpu_max_pool(x: &[f32], planes: usize, h: usize, w: usize, win: &Window2d) -> Vec<f32> {
    let ((oh, ow), (kh, kw)) = (win.output(h, w).unwrap(), win.kernel);
    (0..planes * oh * ow)
        .map(|i| {
            let (p, oy, ox, mut m) = (i / (oh * ow), (i / ow) % oh, i % ow, f32::NEG_INFINITY);
            for k in 0..kh * kw {
                let (iy, ix) = (
                    (oy * win.stride.0 + (k / kw) * win.dilation.0) as isize - win.padding.0 as isize,
                    (ox * win.stride.1 + (k % kw) * win.dilation.1) as isize - win.padding.1 as isize,
                );
                if (0..h as isize).contains(&iy) && (0..w as isize).contains(&ix) {
                    m = m.max(x[(p * h + iy as usize) * w + ix as usize]);
                }
            }
            m
        })
        .collect()
}

#[test]
fn max_pool() {
    let (ctx, mut rng) = (gpu!(), Rng::new(33));
    for w in [sq(2, 2, 0), sq(3, 2, 1), sq(5, 1, 2), win((3, 2), (1, 2), (1, 0), (2, 1))] {
        let x = rng.vec(6 * 9 * 11, -1.0, 1.0);
        let (got, (oh, ow)) =
            (tensor(&ctx, &x, &[2, 3, 9, 11]).max_pool2d(w).unwrap(), w.output(9, 11).unwrap());
        assert_eq!(
            (got.shape(), got.to_vec().unwrap()),
            (&[2, 3, oh, ow][..], cpu_max_pool(&x, 6, 9, 11, &w))
        );
    }
    let gx = GpuTensor::zeros(&ctx, &[1, 1, 4, 4], DType::F32).unwrap();
    [sq(2, 2, 2), sq(1, 1, usize::MAX), win((3, 3), (1, 1), (0, 0), (usize::MAX, 1))]
        .into_iter()
        .for_each(|bad| assert!(gx.max_pool2d(bad).is_err()));
    let w = GpuTensor::zeros(&ctx, &[1, 1, 3, 3], DType::F32).unwrap();
    assert!(gx.conv2d(&w, None, (1, 1), (usize::MAX, 0), (1, 1), 1, crate::UnaryOp::Identity).is_err());
}

#[test]
fn casts_round_trip() {
    let (ctx, mut rng) = (gpu!(), Rng::new(34));
    for n in [1, 2, 7, 1000] {
        let x = rng.vec(n, -100.0, 100.0);
        let h = tensor(&ctx, &x, &[n]).to_dtype(DType::F16).unwrap();
        assert_eq!(h.dtype(), DType::F16);
        close(&h.to_vec().unwrap(), &f16_round(&x), 0.0, 1e-3);
        assert_eq!(h.to_dtype(DType::F32).unwrap().to_vec().unwrap(), h.to_vec().unwrap());
        assert_eq!(GpuTensor::from_f16(&ctx, &to_f16(&x), &[n]).unwrap().to_f16_vec().unwrap(), to_f16(&x));
    }
}

#[test]
fn f16_layout_ops() {
    let ctx = gpu!();
    if !ctx.caps().shader_f16 {
        return;
    }
    let x = f16_round(&Rng::new(35).vec(2 * 4 * 36, -1.0, 1.0));
    let gx = GpuTensor::from_f16(&ctx, &to_f16(&x), &[2, 4, 6, 6]).unwrap();
    assert_eq!(
        gx.permute(&[0, 2, 3, 1]).unwrap().to_vec().unwrap(),
        cpu_permute(&x, &[2, 4, 6, 6], &[0, 2, 3, 1])
    );
    let w = sq(3, 2, 1);
    assert_eq!(gx.max_pool2d(w).unwrap().to_vec().unwrap(), cpu_max_pool(&x, 8, 6, 6, &w));
    let up = gx.upsample_nearest2d(12, 12).unwrap().to_vec().unwrap();
    assert_eq!((up[144 + 13], up[144 + 3 * 12 + 5]), (x[36], x[36 + 6 + 2]));
    let cat = GpuTensor::concat(&[&gx, &gx], 1).unwrap();
    let cv = cat.to_vec().unwrap();
    assert_eq!((cat.shape(), &cv[..144], &cv[144..288]), (&[2, 8, 6, 6][..], &x[..144], &x[..144]));
}

#[test]
fn space_to_depth_2x2_f32_and_f16_bit_exact() {
    let Some((ctx, dev)) = super::alloc_private_dev() else { return };
    let mut rng = Rng::new(36);
    for shape @ [b, c, h, w] in [
        [1, 1, 2, 2],
        [1, 3, 6, 6],
        [2, 5, 10, 6],
        [2, 3, 14, 18],
        [1, 3, 640, 640],
        [1, 64, 160, 160],
        [16, 3, 64, 64],
        [16, 64, 32, 32],
    ] {
        let x_cpu = folo_core::Tensor::from_vec(rng.vec(b * c * h * w, -4.0, 4.0), shape).unwrap();
        for dt in [folo_core::DType::F32, folo_core::DType::F16] {
            let xc = if dt == folo_core::DType::F32 { x_cpu.clone() } else { x_cpu.to_dtype(dt).unwrap() };
            let xg = xc.to_device(dev).unwrap();
            let d0 = ctx.work_stats().dispatches;
            let yg = xg.space_to_depth_2x2().unwrap();
            assert_eq!((ctx.work_stats().dispatches - d0, yg.dims()), (1, &[b, 4 * c, h / 2, w / 2][..]));
            let yc = xc.space_to_depth_2x2().unwrap();
            assert_eq!(
                yg.to_cpu_storage().unwrap().as_bytes(),
                yc.to_cpu_storage().unwrap().as_bytes(),
                "{dt:?} {shape:?}"
            );
        }
    }

    let base = folo_core::Tensor::from_vec(rng.vec(2 * 3 * 6 * 8, -2.0, 2.0), [2, 3, 6, 8]).unwrap();
    let (cpu_t, gpu_t) = (
        base.transpose(2, 3).unwrap().requires_grad_(),
        base.to_device(dev).unwrap().transpose(2, 3).unwrap().requires_grad_(),
    );
    let weights = folo_core::Tensor::from_vec(rng.vec(2 * 12 * 4 * 3, -1.0, 1.0), [2, 12, 4, 3]).unwrap();
    let (cpu_y, gpu_y) = (cpu_t.space_to_depth_2x2().unwrap(), gpu_t.space_to_depth_2x2().unwrap());
    assert_eq!(gpu_y.to_vec::<f32>().unwrap(), cpu_y.to_vec::<f32>().unwrap());
    let g_cpu = cpu_y.mul(&weights).unwrap().sum_all().unwrap().backward().unwrap();
    let g_gpu = gpu_y.mul(&weights.to_device(dev).unwrap()).unwrap().sum_all().unwrap().backward().unwrap();
    assert_eq!(
        g_gpu.get(&gpu_t).unwrap().to_vec::<f32>().unwrap(),
        g_cpu.get(&cpu_t).unwrap().to_vec::<f32>().unwrap()
    );
}
