use super::*;

fn direct_max(x: &[f32], (np, h, w): Planes, p: &Pool2dParams, [oh, ow]: [usize; 2]) -> (Vec<f32>, Vec<i64>) {
    let (mut v, mut ix) = (Vec::new(), Vec::new());
    for pl in 0..np {
        for oy in 0..oh {
            for ox in 0..ow {
                let (mut best, mut bi) = (f32::NEG_INFINITY, -1i64);
                for ky in 0..p.kernel[0] {
                    for kx in 0..p.kernel[1] {
                        let yy = (oy * p.stride[0] + ky) as isize - p.padding[0] as isize;
                        let xx = (ox * p.stride[1] + kx) as isize - p.padding[1] as isize;
                        if yy >= 0 && xx >= 0 && yy < h as isize && xx < w as isize {
                            let i = yy as usize * w + xx as usize;
                            if beats(x[pl * h * w + i], best, bi) {
                                (best, bi) = (x[pl * h * w + i], i as i64);
                            }
                        }
                    }
                }
                v.push(best);
                ix.push(bi.max(0));
            }
        }
    }
    (v, ix)
}

fn eq_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn assert_max_matches_direct(x: &[f32], planes: Planes, p: &Pool2dParams, ctx: &str) {
    let Some(ohw) = p.output_hw(planes.1, planes.2) else { return };
    let ((v, ix), fast) = (max_pool2d(x, planes, p, ohw), max_pool2d_values(x, planes, p, ohw));
    let (wv, wix) =
        if p.kernel[0] > 1 << 20 { (x.to_vec(), vec![0; planes.0]) } else { direct_max(x, planes, p, ohw) };
    assert_eq!(ix, wix, "{ctx} idx {planes:?} {p:?}");
    assert!(eq_bits(&v, &wv) && eq_bits(&fast, &wv), "{ctx} val {planes:?} {p:?}");
}

#[test]
fn max_pool_values_and_indexed_match_direct_across_widths_ties_nans_and_edges() {
    let special = [
        0.0f32,
        -0.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_0007),
    ];
    let configs = [
        ([5, 5], [1, 1], [2, 2]),
        ([3, 3], [1, 1], [1, 1]),
        ([2, 2], [2, 2], [0, 0]),
        ([2, 2], [2, 2], [1, 1]),
        ([7, 7], [1, 1], [3, 3]),
        ([3, 2], [2, 1], [1, 1]),
        ([2, 3], [2, 3], [0, 1]),
        ([3, 3], [3, 2], [1, 0]),
        ([1, 1], [1, 1], [0, 0]),
        ([2, 2], [1, 1], [2, 2]),
    ];
    for (np, h, w) in [(2, 5, 1), (2, 7, 7), (2, 8, 8), (2, 9, 9), (3, 11, 17), (5, 1, 1), (2, 13, 37)] {
        let x: Vec<f32> = (0..np * h * w)
            .map(|i: usize| match i.wrapping_mul(2654435761) % 13 {
                k @ 0..=5 => special[k],
                k => (k as f32 - 8.0) * 0.25,
            })
            .collect();
        for (kernel, stride, padding) in configs {
            assert_max_matches_direct(&x, (np, h, w), &Pool2dParams { kernel, stride, padding }, "special");
        }
    }
    let big = |k: usize| Pool2dParams { kernel: [k, 1], stride: [1, 1], padding: [k / 2, 0] };
    for (planes, p) in [
        ((1, 1, 1), Pool2dParams { kernel: [1, 1], stride: [10, 10], padding: [2, 2] }),
        ((1, 1, 1), big(isize::MAX as usize)),
        ((1, 1, 1), big(usize::MAX)),
        ((2, 3, 4), Pool2dParams { kernel: [41, 5], stride: [7, 1], padding: [20, 2] }),
        ((2, 0, 3), Pool2dParams { kernel: [2, 1], stride: [1, 1], padding: [1, 0] }),
        ((2, 3, 0), Pool2dParams { kernel: [1, 4], stride: [1, 2], padding: [0, 2] }),
    ] {
        let x: Vec<f32> = (0..planes.0 * planes.1 * planes.2).map(|i| (i * 7 % 5) as f32 - 1.5).collect();
        assert_max_matches_direct(&x, planes, &p, "edge");
    }
    let neg_inf = vec![f32::NEG_INFINITY; 2 * 10 * 19];
    let par_x: Vec<f32> = (0..128 * 17 * 19).map(|i| ((i as f32 * 0.13).sin()) * 3.0).collect();
    for p in [
        Pool2dParams { kernel: [5, 5], stride: [1, 1], padding: [2, 2] },
        Pool2dParams { kernel: [2, 2], stride: [2, 2], padding: [0, 0] },
    ] {
        assert_max_matches_direct(&neg_inf, (2, 10, 19), &p, "neg_inf");
        assert_max_matches_direct(&par_x, (128, 17, 19), &p, "par");
    }
}

#[test]
fn separable_avg_pool_and_backward_match_direct_including_edges() {
    for (np, h, w) in [(3, 19, 23), (2, 16, 16), (4, 1, 1), (2, 0, 3)] {
        let x: Vec<f32> = (0..np * h * w).map(|i| ((i as f32 * 0.37).sin()) * 3.0).collect();
        for (kernel, stride, padding) in [
            ([2, 2], [2, 2], [0, 0]),
            ([3, 3], [1, 1], [1, 1]),
            ([5, 5], [1, 1], [2, 2]),
            ([3, 2], [2, 3], [1, 1]),
            ([41, 5], [7, 1], [20, 2]),
        ] {
            let p = Pool2dParams { kernel, stride, padding };
            let Some([oh, ow]) = p.output_hw(h, w) else { continue };
            let gy: Vec<f32> = (0..np * oh * ow).map(|i| ((i as f32 * 0.19).cos()) * 2.0).collect();
            let (got, gx) = (
                avg_pool2d(&x, (np, h, w), &p, [oh, ow]),
                avg_pool2d_backward(&gy, (np, h, w), &p, [oh, ow]),
            );
            let (inv, mut ref_gx) = (1.0 / (kernel[0] * kernel[1]) as f64, vec![0.0f64; np * h * w]);
            for pl in 0..np {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let (mut sum, gv) = (0.0f64, gy[(pl * oh + oy) * ow + ox] as f64 * inv);
                        for ky in 0..kernel[0] {
                            for kx in 0..kernel[1] {
                                let (yy, xx) = (
                                    (oy * stride[0] + ky) as isize - padding[0] as isize,
                                    (ox * stride[1] + kx) as isize - padding[1] as isize,
                                );
                                if yy >= 0 && xx >= 0 && yy < h as isize && xx < w as isize {
                                    let idx = (pl * h + yy as usize) * w + xx as usize;
                                    (sum, ref_gx[idx]) = (sum + x[idx] as f64, ref_gx[idx] + gv);
                                }
                            }
                        }
                        let (want, g) = ((sum * inv) as f32, got[(pl * oh + oy) * ow + ox]);
                        assert!((g - want).abs() <= 1e-5 * (1.0 + want.abs()));
                    }
                }
            }
            assert!(gx.iter().zip(&ref_gx).all(|(&a, &b)| (a as f64 - b).abs() <= 1e-5 * (1.0 + b.abs())));
        }
    }
    let p_huge = Pool2dParams { kernel: [1, usize::MAX], stride: [1, 1], padding: [0, usize::MAX / 2] };
    let ohw = p_huge.output_hw(1, 1).unwrap();
    assert_eq!(avg_pool2d(&[3.0], (1, 1, 1), &p_huge, ohw).len(), 1);
    assert_eq!(avg_pool2d_backward(&[5.0], (1, 1, 1), &p_huge, ohw), vec![5.0 / usize::MAX as f32]);
    let p_ext = Pool2dParams { kernel: [1, 1], stride: [10, 10], padding: [2, 2] };
    assert_eq!(avg_pool2d(&[7.0], (1, 1, 1), &p_ext, p_ext.output_hw(1, 1).unwrap()), vec![0.0]);
    assert_eq!(avg_pool2d_backward(&[7.0], (1, 1, 1), &p_ext, p_ext.output_hw(1, 1).unwrap()), vec![0.0]);
    let p_pad = Pool2dParams { kernel: [1, 9], stride: [1, 1], padding: [0, 4] };
    assert_eq!(
        avg_pool2d_backward(&[1.0, 2.0], (1, 1, 2), &p_pad, p_pad.output_hw(1, 2).unwrap()),
        vec![3.0 / 9.0; 2]
    );
}

#[test]
fn upsample2x2_forward_and_backward_match_reference_bit_for_bit() {
    for (np, h, w) in [(2, 5, 1), (3, 7, 7), (4, 8, 8), (3, 9, 19), (64, 21, 37)] {
        let (oh, ow) = (2 * h, 2 * w);
        let x: Vec<f32> = (0..np * h * w).map(|i| ((i as f32 * 0.29).sin()) * 4.0).collect();
        let up = upsample_nearest2d(&x, (np, h, w), [2, 2]);
        for pl in 0..np {
            for oy in 0..oh {
                for ox in 0..ow {
                    assert_eq!(
                        up[(pl * oh + oy) * ow + ox].to_bits(),
                        x[(pl * h + oy / 2) * w + ox / 2].to_bits()
                    );
                }
            }
        }
        let gy: Vec<f32> = (0..np * oh * ow).map(|i| ((i as f32 * 0.43).cos()) * 2.5).collect();
        let gx = upsample_nearest2d_backward(&gy, (np, h, w), [2, 2]);
        for pl in 0..np {
            for y in 0..h {
                for x0 in 0..w {
                    let (r0, r1) = (&gy[(pl * oh + 2 * y) * ow..], &gy[(pl * oh + 2 * y + 1) * ow..]);
                    let want = (r0[2 * x0] + r0[2 * x0 + 1]) + (r1[2 * x0] + r1[2 * x0 + 1]);
                    assert_eq!(gx[(pl * h + y) * w + x0].to_bits(), want.to_bits());
                }
            }
        }
    }
}

#[test]
fn adaptive_avg_pool_and_backward_match_direct_across_sizes() {
    for ((np, h, w), [oh, ow]) in [
        ((3, 19, 23), [1, 1]),
        ((3, 19, 23), [3, 5]),
        ((2, 9, 41), [2, 2]),
        ((2, 3, 5), [7, 11]),
        ((2, 7, 17), [7, 17]),
        ((128, 17, 19), [1, 1]),
        ((64, 21, 29), [5, 7]),
        ((2, 0, 5), [1, 1]),
    ] {
        let x: Vec<f32> = (0..np * h * w).map(|i| ((i as f32 * 0.31).sin()) * 2.5).collect();
        let gy: Vec<f32> = (0..np * oh * ow).map(|i| ((i as f32 * 0.23).cos()) * 1.5).collect();
        let (got, gx) = (
            adaptive_avg_pool2d(&x, (np, h, w), [oh, ow]),
            adaptive_avg_pool2d_backward(&gy, (np, h, w), [oh, ow]),
        );
        let mut ref_gx = vec![0.0f64; np * h * w];
        if h * w > 0 {
            for pl in 0..np {
                for oy in 0..oh {
                    let ys = adaptive_range(oy, h, oh);
                    for ox in 0..ow {
                        let xs = adaptive_range(ox, w, ow);
                        let denom = (ys.len() * xs.len()) as f64;
                        let (mut s, v) = (0.0f64, gy[(pl * oh + oy) * ow + ox] as f64 / denom);
                        for yy in ys.clone() {
                            for xx in xs.clone() {
                                let idx = (pl * h + yy) * w + xx;
                                (s, ref_gx[idx]) = (s + x[idx] as f64, ref_gx[idx] + v);
                            }
                        }
                        let (want, g) = ((s / denom) as f32, got[(pl * oh + oy) * ow + ox]);
                        assert!((g - want).abs() <= 1e-5 * (1.0 + want.abs()));
                    }
                }
            }
        }
        assert!(gx.iter().zip(&ref_gx).all(|(&a, &b)| (a as f64 - b).abs() <= 1e-5 * (1.0 + b.abs())));
    }
    let cancel_in = vec![f32::MAX, -f32::MAX, 0.0, 0.0, f32::MAX, -f32::MAX, 0.0, 0.0];
    assert_eq!(adaptive_avg_pool2d(&cancel_in, (1, 2, 4), [1, 2]), vec![0.0, 0.0]);
    assert_eq!(adaptive_avg_pool2d(&cancel_in, (1, 2, 4), [1, 1]), vec![0.0]);
    assert_eq!(adaptive_avg_pool2d_backward(&[4e8, 0.0, -4e8, 4.0], (1, 3, 3), [2, 2])[4], 1.0);
}
