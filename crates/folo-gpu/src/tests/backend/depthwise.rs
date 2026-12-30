//! Stride-1 depthwise convs (`conv/dw_rows.rs`): forward and both gradients against the CPU over every alignment of
//! the window, and the rule that padding is skipped rather than multiplied by zero.
//!
//! Each test has a context of its own, so its many small buffers never sit in the shared context's pool, where a
//! test that checks bounds against an exact buffer size could be handed a slightly larger one.

use folo_core::{Conv2dParams, DType, Tensor};

use super::fixtures::{assert_registered, check, check_f16_fwd_bwd, force_no_subgroups, randn};
use crate::tests::{alloc_private_dev, on_dev};

#[test]
fn depthwise_rows_match_the_cpu() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    // `(input, weight, [pad_h, pad_w])`. Output heights 8, 6 and 7 give weight-gradient blocks of 4, 2 and 1 rows.
    let cases = [
        ([2, 4, 8, 16], [4, 1, 3, 3], [1, 1]),
        ([1, 4, 6, 12], [4, 1, 5, 5], [2, 2]),
        ([2, 2, 7, 8], [2, 1, 7, 7], [3, 3]),
        ([1, 3, 9, 11], [6, 1, 5, 5], [2, 2]),
        ([2, 3, 8, 8], [6, 1, 3, 3], [1, 1]),
        // The output is narrower or wider than the input: vec4 with `p = 0` and `p = 4`, pixels otherwise.
        ([1, 4, 8, 16], [4, 1, 5, 5], [0, 0]),
        ([1, 4, 8, 12], [4, 1, 5, 5], [4, 4]),
        ([1, 4, 8, 16], [4, 1, 3, 3], [0, 0]),
        ([1, 4, 8, 14], [4, 1, 3, 3], [2, 2]),
        // Even and oblong kernels, a kernel larger than the plane, and a one-pixel plane.
        ([1, 4, 9, 9], [4, 1, 2, 2], [0, 0]),
        ([1, 4, 8, 13], [4, 1, 4, 4], [2, 2]),
        ([2, 4, 5, 16], [4, 1, 1, 7], [0, 3]),
        ([2, 4, 16, 4], [4, 1, 7, 1], [3, 0]),
        ([1, 4, 3, 4], [4, 1, 7, 7], [3, 3]),
        ([1, 4, 1, 1], [4, 1, 3, 3], [1, 1]),
    ];
    for (i, &(xs, ws, padding)) in cases.iter().enumerate() {
        let seed = 1200 + 4 * i as u64;
        let (x, w, b) =
            (randn(&xs, seed), randn(&ws, seed + 1).mul_scalar(0.3).unwrap(), randn(&[ws[0]], seed + 2));
        let p = Conv2dParams { stride: [1, 1], padding, dilation: [1, 1], groups: xs[1] };
        for portable in [false, true] {
            let (_fg, label) = (
                force_no_subgroups(portable),
                format!("dw rows {xs:?} {ws:?} p{padding:?} portable={portable}"),
            );
            let conv = move |v: &[Tensor]| v[0].conv2d_with(&v[1], Some(&v[2]), &p);
            check(dev, &[x.clone(), w.clone(), b.clone()], 5e-4, 1e-4, &label, conv);
            if has_f16 {
                let ins = [x.clone(), w.clone(), b.clone()];
                check_f16_fwd_bwd(dev, &ins, seed + 3, None, &[3e-3, 5e-3], &label, conv);
            }
        }
    }
    assert_registered(&ctx);
}

/// Every tap is 1 except one infinite corner tap, so an output (or gradient) pixel is finite exactly where that tap
/// falls into the padding, and then counts the taps inside the plane.
#[test]
fn depthwise_rows_skip_padding() {
    let Some((_ctx, dev)) = alloc_private_dev() else { return };
    let (c, h, w) = (2usize, 8usize, 12usize);
    let p = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: c };
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let inside = |v: usize, len: usize| (0..3).filter(|k| (1..=len).contains(&(v + k))).count() as f32;
    for (&dt, corner) in dtypes.iter().flat_map(|d| [0usize, 2, 6, 8].map(|k| (d, k))) {
        let (ky, kx) = (corner / 3, corner % 3);
        let mut wv = vec![1.0f32; c * 9];
        (0..c).for_each(|ch| wv[ch * 9 + corner] = f32::INFINITY);
        let to = |t: Tensor| on_dev(t, dev).to_dtype(dt).unwrap().detach();
        let (x, wt) = (to(Tensor::ones([1, c, h, w])), to(Tensor::from_vec(wv, [c, 1, 3, 3]).unwrap()));
        let x = x.requires_grad_();
        let y = x.conv2d_with(&wt, None, &p).unwrap();
        let gx = y.backward_with(&to(Tensor::ones([1, c, h, w]))).unwrap().get(&x).unwrap().clone();
        let f32s = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        // The tap reads row `y + k - 1` in the forward and writes row `y - k + 1` in the gradient.
        for (what, vals, (dy, dx)) in [
            ("y", f32s(&y), (ky as i64 - 1, kx as i64 - 1)),
            ("dx", f32s(&gx), (1 - ky as i64, 1 - kx as i64)),
        ] {
            for (i, &v) in vals.iter().enumerate() {
                let (r, q) = (i / w % h, i % w);
                let hit =
                    (0..h as i64).contains(&(r as i64 + dy)) && (0..w as i64).contains(&(q as i64 + dx));
                let want = if hit { f32::INFINITY } else { inside(r, h) * inside(q, w) };
                assert_eq!(v, want, "{dt:?} {what} tap {corner} at [{r}, {q}]");
            }
        }
    }

    // The weight gradient: an infinite output gradient in each corner reaches only the taps inside the plane there.
    for (r, q) in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)] {
        let mut g = vec![1.0f32; c * h * w];
        (0..c).for_each(|ch| g[(ch * h + r) * w + q] = f32::INFINITY);
        let wt = on_dev(Tensor::ones([c, 1, 3, 3]), dev).detach().requires_grad_();
        let y = on_dev(Tensor::ones([1, c, h, w]), dev).conv2d_with(&wt, None, &p).unwrap();
        let g = on_dev(Tensor::from_vec(g, [1, c, h, w]).unwrap(), dev);
        let dw = y.backward_with(&g).unwrap().get(&wt).unwrap().to_vec::<f32>().unwrap();
        for (t, &v) in dw.iter().enumerate() {
            let (ky, kx) = (t % 9 / 3, t % 3);
            let hit = (1..=h).contains(&(r + ky)) && (1..=w).contains(&(q + kx));
            let pixels = |k: usize, len: usize| if k == 1 { len } else { len - 1 };
            let want = if hit { f32::INFINITY } else { (pixels(ky, h) * pixels(kx, w)) as f32 };
            assert_eq!(v, want, "dw tap [{ky}, {kx}], infinite gradient at [{r}, {q}]");
        }
    }
}

/// A plane without pixels has only padding under the window, so the output is the bias even for infinite weights.
#[test]
fn depthwise_of_an_empty_plane_is_the_bias() {
    let Some((_ctx, dev)) = alloc_private_dev() else { return };
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut wv = vec![1.0f32; 18];
    (wv[4], wv[13]) = (f32::INFINITY, f32::NEG_INFINITY);
    for (&dt, (h, w, padding, stride)) in dtypes.iter().flat_map(|d| {
        [(4usize, 0usize, [1usize, 3usize], 1usize), (0, 4, [3, 1], 1), (0, 0, [2, 2], 1), (4, 0, [1, 3], 2)]
            .map(|c| (d, c))
    }) {
        let to = |t: Tensor| on_dev(t, dev).to_dtype(dt).unwrap();
        let wt = to(Tensor::from_vec(wv.clone(), [2, 1, 3, 3]).unwrap());
        let bias = to(Tensor::from_vec(vec![0.5f32, -2.0], [2]).unwrap());
        let p = Conv2dParams { stride: [stride, stride], padding, dilation: [1, 1], groups: 2 };
        let y = to(Tensor::zeros([1, 2, h, w])).conv2d_with(&wt, Some(&bias), &p).unwrap();
        let y = y.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let plane = y.len() / 2;
        assert!(plane > 0);
        let want: Vec<f32> = (0..2 * plane).map(|i| if i < plane { 0.5 } else { -2.0 }).collect();
        assert_eq!(y, want, "{dt:?} {h}x{w} padding {padding:?} stride {stride}");
    }
}
