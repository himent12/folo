use super::*;

fn direct_max(x: &[f32], (np, h, w): Planes, p: &Pool2dParams, [oh, ow]: [usize; 2]) -> (Vec<f32>, Vec<i64>) {
    let (mut v, mut ix) = (Vec::with_capacity(np * oh * ow), Vec::with_capacity(np * oh * ow));
    for pl in 0..np {
        for oy in 0..oh {
            for ox in 0..ow {
                let (mut best, mut bi) = (f32::NEG_INFINITY, -1i64);
                for ky in 0..p.kernel[0] {
                    let yy = (oy * p.stride[0] + ky) as isize - p.padding[0] as isize;
                    if !(0..h as isize).contains(&yy) {
                        continue;
                    }
                    for kx in 0..p.kernel[1] {
                        let xx = (ox * p.stride[1] + kx) as isize - p.padding[1] as isize;
                        if (0..w as isize).contains(&xx) {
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

fn pp(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Pool2dParams {
    Pool2dParams { kernel, stride, padding }
}

fn wave(n: usize, freq: f32, scale: f32, cos: bool) -> Vec<f32> {
    (0..n).map(|i| if cos { (i as f32 * freq).cos() } else { (i as f32 * freq).sin() } * scale).collect()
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

fn check_avg_ref(
    [x, gy, got, gx]: [&[f32]; 4],
    (np, h, w): Planes,
    [oh, ow]: [usize; 2],
    yr: impl Fn(usize) -> std::ops::Range<usize>,
    xr: impl Fn(usize) -> std::ops::Range<usize>,
    fixed_denom: Option<f64>,
) {
    let mut ref_gx = vec![0.0f64; np * h * w];
    if h * w > 0 || fixed_denom.is_some() {
        for pl in 0..np {
            for oy in 0..oh {
                let ys = yr(oy);
                for ox in 0..ow {
                    let xs = xr(ox);
                    let denom = fixed_denom.unwrap_or_else(|| (ys.len() * xs.len()) as f64);
                    let (mut sum, gv) = (0.0f64, gy[(pl * oh + oy) * ow + ox] as f64 / denom);
                    for yy in ys.clone() {
                        for xx in xs.clone() {
                            let idx = (pl * h + yy) * w + xx;
                            (sum, ref_gx[idx]) = (sum + x[idx] as f64, ref_gx[idx] + gv);
                        }
                    }
                    let (want, g) = ((sum / denom) as f32, got[(pl * oh + oy) * ow + ox]);
                    assert!((g - want).abs() <= 1e-5 * (1.0 + want.abs()));
                }
            }
        }
    }
    assert!(gx.iter().zip(&ref_gx).all(|(&a, &b)| (a as f64 - b).abs() <= 1e-5 * (1.0 + b.abs())));
}

#[test]
fn max_pool_values_and_indexed_match_direct_across_widths_ties_nans_and_edges() {
    #[rustfmt::skip]
    let special = [0.0f32, -0.0, f32::NEG_INFINITY, f32::INFINITY, f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0007)];
    #[rustfmt::skip]
    let configs = [
        ([5, 5], [1, 1], [2, 2]), ([3, 3], [1, 1], [1, 1]), ([2, 2], [2, 2], [0, 0]),
        ([2, 2], [2, 2], [1, 1]), ([7, 7], [1, 1], [3, 3]), ([3, 2], [2, 1], [1, 1]),
        ([2, 3], [2, 3], [0, 1]), ([3, 3], [3, 2], [1, 0]), ([1, 1], [1, 1], [0, 0]),
        ([2, 2], [1, 1], [2, 2]),
    ];
    for (np, h, w) in [(2, 5, 1), (2, 7, 7), (2, 8, 8), (2, 9, 9), (3, 11, 17), (5, 1, 1), (2, 13, 37)] {
        let x: Vec<f32> = (0..np * h * w)
            .map(|i: usize| match i.wrapping_mul(2654435761) % 13 {
                k @ 0..=5 => special[k],
                k => (k as f32 - 8.0) * 0.25,
            })
            .collect();
        configs
            .iter()
            .for_each(|&(k, s, pad)| assert_max_matches_direct(&x, (np, h, w), &pp(k, s, pad), "special"));
    }
    let big = |k: usize| pp([k, 1], [1, 1], [k / 2, 0]);
    for (planes, p) in [
        ((1, 1, 1), pp([1, 1], [10, 10], [2, 2])),
        ((1, 1, 1), big(isize::MAX as usize)),
        ((1, 1, 1), big(usize::MAX)),
        ((2, 3, 4), pp([41, 5], [7, 1], [20, 2])),
        ((2, 0, 3), pp([2, 1], [1, 1], [1, 0])),
        ((2, 3, 0), pp([1, 4], [1, 2], [0, 2])),
    ] {
        let x: Vec<f32> = (0..planes.0 * planes.1 * planes.2).map(|i| (i * 7 % 5) as f32 - 1.5).collect();
        assert_max_matches_direct(&x, planes, &p, "edge");
    }
    let (neg_inf, par_x) = (vec![f32::NEG_INFINITY; 2 * 10 * 19], wave(128 * 17 * 19, 0.13, 3.0, false));
    for p in [pp([5, 5], [1, 1], [2, 2]), pp([2, 2], [2, 2], [0, 0])] {
        assert_max_matches_direct(&neg_inf, (2, 10, 19), &p, "neg_inf");
        assert_max_matches_direct(&par_x, (128, 17, 19), &p, "par");
    }
}

#[test]
fn separable_avg_pool_and_backward_match_direct_including_edges() {
    #[rustfmt::skip]
    let cfgs = [
        ([2, 2], [2, 2], [0, 0]), ([3, 3], [1, 1], [1, 1]), ([5, 5], [1, 1], [2, 2]),
        ([3, 2], [2, 3], [1, 1]), ([41, 5], [7, 1], [20, 2]),
    ];
    for (np, h, w) in [(3, 19, 23), (2, 16, 16), (4, 1, 1), (2, 0, 3)] {
        let x = wave(np * h * w, 0.37, 3.0, false);
        for (kernel, stride, padding) in cfgs {
            let p = pp(kernel, stride, padding);
            let Some(ohw) = p.output_hw(h, w) else { continue };
            let gy = wave(np * ohw[0] * ohw[1], 0.19, 2.0, true);
            let (got, gx) =
                (avg_pool2d(&x, (np, h, w), &p, ohw), avg_pool2d_backward(&gy, (np, h, w), &p, ohw));
            let win = |o: usize, s: usize, pad: usize, k: usize, lim: usize| {
                let lo = (o * s) as isize - pad as isize;
                lo.max(0) as usize..(lo + k as isize).clamp(0, lim as isize) as usize
            };
            let yr = |oy| win(oy, stride[0], padding[0], kernel[0], h);
            let xr = |ox| win(ox, stride[1], padding[1], kernel[1], w);
            check_avg_ref(
                [&x, &gy, &got, &gx],
                (np, h, w),
                ohw,
                yr,
                xr,
                Some((kernel[0] * kernel[1]) as f64),
            );
        }
    }
    let (p_huge, p_ext, p_pad) = (
        pp([1, usize::MAX], [1, 1], [0, usize::MAX / 2]),
        pp([1, 1], [10, 10], [2, 2]),
        pp([1, 9], [1, 1], [0, 4]),
    );
    let (ohw, o1) = (p_huge.output_hw(1, 1).unwrap(), p_ext.output_hw(1, 1).unwrap());
    assert_eq!(avg_pool2d(&[3.0], (1, 1, 1), &p_huge, ohw).len(), 1);
    assert_eq!(avg_pool2d_backward(&[5.0], (1, 1, 1), &p_huge, ohw), [5.0 / usize::MAX as f32]);
    assert_eq!(
        (avg_pool2d(&[7.0], (1, 1, 1), &p_ext, o1), avg_pool2d_backward(&[7.0], (1, 1, 1), &p_ext, o1)),
        (vec![0.0], vec![0.0])
    );
    assert_eq!(
        avg_pool2d_backward(&[1.0, 2.0], (1, 1, 2), &p_pad, p_pad.output_hw(1, 2).unwrap()),
        [3.0 / 9.0; 2]
    );
}

#[test]
fn upsample2x2_forward_and_backward_match_reference_bit_for_bit() {
    for (np, h, w) in [(2, 5, 1), (3, 7, 7), (4, 8, 8), (3, 9, 19), (64, 21, 37)] {
        let (oh, ow, x, gy) =
            (2 * h, 2 * w, wave(np * h * w, 0.29, 4.0, false), wave(np * 4 * h * w, 0.43, 2.5, true));
        let (up, gx) = (
            upsample_nearest2d(&x, (np, h, w), [2, 2]),
            upsample_nearest2d_backward(&gy, (np, h, w), [2, 2]),
        );
        assert!(
            (0..np * oh * ow).all(|i| up[i].to_bits()
                == x[(i / (oh * ow) * h + i % (oh * ow) / ow / 2) * w + i % ow / 2].to_bits())
        );
        for pl in 0..np {
            for y in 0..h {
                let (r0, r1) = (&gy[(pl * oh + 2 * y) * ow..], &gy[(pl * oh + 2 * y + 1) * ow..]);
                assert!((0..w).all(|x0| gx[(pl * h + y) * w + x0].to_bits()
                    == ((r0[2 * x0] + r0[2 * x0 + 1]) + (r1[2 * x0] + r1[2 * x0 + 1])).to_bits()));
            }
        }
    }
}

#[test]
fn adaptive_avg_pool_and_backward_match_direct_across_sizes() {
    #[rustfmt::skip]
    let cases = [
        ((3, 19, 23), [1, 1]), ((3, 19, 23), [3, 5]), ((2, 9, 41), [2, 2]), ((2, 3, 5), [7, 11]),
        ((2, 7, 17), [7, 17]), ((128, 17, 19), [1, 1]), ((64, 21, 29), [5, 7]), ((2, 0, 5), [1, 1]),
    ];
    for ((np, h, w), [oh, ow]) in cases {
        let (x, gy) = (wave(np * h * w, 0.31, 2.5, false), wave(np * oh * ow, 0.23, 1.5, true));
        let (got, gx) = (
            adaptive_avg_pool2d(&x, (np, h, w), [oh, ow]),
            adaptive_avg_pool2d_backward(&gy, (np, h, w), [oh, ow]),
        );
        check_avg_ref(
            [&x, &gy, &got, &gx],
            (np, h, w),
            [oh, ow],
            |oy| adaptive_range(oy, h, oh),
            |ox| adaptive_range(ox, w, ow),
            None,
        );
    }
    let cancel_in = [f32::MAX, -f32::MAX, 0.0, 0.0, f32::MAX, -f32::MAX, 0.0, 0.0];
    assert_eq!(
        (
            adaptive_avg_pool2d(&cancel_in, (1, 2, 4), [1, 2]),
            adaptive_avg_pool2d(&cancel_in, (1, 2, 4), [1, 1])
        ),
        (vec![0.0, 0.0], vec![0.0])
    );
    assert_eq!(adaptive_avg_pool2d_backward(&[4e8, 0.0, -4e8, 4.0], (1, 3, 3), [2, 2])[4], 1.0);
}

fn direct_spd2x2(x: &[f32], (b, c, h, w): (usize, usize, usize, usize)) -> Vec<f32> {
    let (oh, ow) = (h / 2, w / 2);
    let mut out = vec![0.0f32; b * 4 * c * oh * ow];
    for bi in 0..b {
        for phase in 0..4 {
            let (dy, dx) = (phase / 2, phase % 2);
            for ch in 0..c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let dst = (((bi * 4 + phase) * c + ch) * oh + oy) * ow + ox;
                        let src = (((bi * c + ch) * h + 2 * oy + dy) * w) + 2 * ox + dx;
                        out[dst] = x[src];
                    }
                }
            }
        }
    }
    out
}

#[test]
fn space_to_depth_2x2_matches_reference_across_widths_specials_and_threads() {
    #[rustfmt::skip]
    let special = [0.0f32, -0.0, f32::NEG_INFINITY, f32::INFINITY, f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0007)];
    let shapes = [
        (1, 1, 2, 2),
        (1, 3, 6, 6),
        (2, 3, 10, 14),
        (1, 2, 8, 16),
        (2, 3, 6, 18),
        (1, 3, 12, 30),
        (1, 3, 12, 32),
        (1, 3, 12, 34),
        (1, 3, 640, 640),
        (4, 16, 32, 34),
        (16, 4, 24, 26),
        (0, 3, 4, 4),
        (2, 0, 4, 4),
        (2, 3, 0, 4),
    ];
    for (b, c, h, w) in shapes {
        let n = b * c * h * w;
        let x: Vec<f32> = (0..n)
            .map(|i: usize| match i.wrapping_mul(2654435761) % 13 {
                k @ 0..=5 => special[k],
                _ => ((i % 97) as f32 - 48.0) * 0.125,
            })
            .collect();
        let got = space_to_depth_2x2(&x, (b, c, h, w));
        let want = direct_spd2x2(&x, (b, c, h, w));
        assert!(eq_bits(&got, &want), "mismatch for shape ({b}, {c}, {h}, {w})");
    }

    // Determinism across thread counts (1 vs 4) on both row-band (B=1, C=3) and plane-parallel shapes.
    let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for shape in [(1, 3, 256, 258), (8, 8, 32, 34)] {
        let x = wave(shape.0 * shape.1 * shape.2 * shape.3, 0.17, 5.0, false);
        let r1 = p1.install(|| space_to_depth_2x2(&x, shape));
        let r4 = p4.install(|| space_to_depth_2x2(&x, shape));
        assert!(eq_bits(&r1, &r4), "non-deterministic for shape {shape:?}");
    }
}
