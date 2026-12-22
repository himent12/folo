//! `conv2d_act_at` / `conv2d_act_at_tiles` on CPU: bit-exact dense parity, receptive-field isolation, and tile exclusivity.

use super::conv::{
    ConvGeom, ConvInput, ConvPart, transform_weights, transform_weights4, winograd_calls, winograd_forward,
    winograd_forward_at, winograd4_calls, winograd4_forward, winograd4_forward_at,
};
use crate::rng::Rng;
use crate::{Conv2dParams, Tensor, UnaryOp, no_grad};

const P3: Conv2dParams = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
const P1: Conv2dParams = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
}
fn at_tensor(at: &[u32]) -> Tensor {
    Tensor::from_vec(at.to_vec(), [at.len()]).unwrap()
}

fn sites(n: usize, oh: usize, ow: usize, extra: usize, rng: &mut Rng) -> Vec<u32> {
    let mut v = Vec::new();
    for img in 0..n {
        for (y, x) in
            [(0, 0), (0, ow - 1), (oh - 1, 0), (oh - 1, ow - 1), (oh / 2, 0), (0, ow / 2), (oh - 1, ow / 2)]
        {
            v.push((img * oh * ow + y * ow + x) as u32);
        }
    }
    v.extend(
        (0..extra).map(|_| (rng.uniform(0.0, (n * oh * ow) as f32) as usize).min(n * oh * ow - 1) as u32),
    );
    v
}

fn assert_sites_bits(got: &[u32], want: &[u32], o: usize, oh: usize, ow: usize, at: &[u32]) {
    for &s in at {
        let (img, pix) = (s as usize / (oh * ow), s as usize % (oh * ow));
        for oc in 0..o {
            assert_eq!(got[(img * o + oc) * oh * ow + pix], want[(img * o + oc) * oh * ow + pix]);
        }
    }
}

fn check_mode(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    at: &[u32],
    tiled: bool,
) -> usize {
    let _g = no_grad();
    let (dense_out, before, t) = (x.conv2d_act(w, b, p, act).unwrap(), winograd_calls()[1], at_tensor(at));
    let y = if tiled { x.conv2d_act_at_tiles(w, b, p, act, &t) } else { x.conv2d_act_at(w, b, p, act, &t) }
        .unwrap();
    let (ran, (_, o, oh, ow)) = (winograd_calls()[1] - before, y.dims4().unwrap());
    assert_eq!(y.dims(), dense_out.dims());
    assert_sites_bits(&bits(&y), &bits(&dense_out), o, oh, ow, at);
    ran
}

#[test]
fn sites_dense_parity_fallback_and_validation() {
    let mut rng = Rng::seed(3);
    for (n, c, o, h, w, expect_f4) in [
        (2, 64, 64, 13, 11, false),
        (1, 96, 64, 20, 20, false),
        (1, 128, 64, 20, 20, true),
        (2, 32, 32, 35, 37, false),
        (2, 64, 32, 35, 37, true),
        (1, 16, 32, 80, 44, true),
        (3, 64, 64, 1, 7, false),
        (1, 64, 72, 11, 11, false),
    ] {
        let (x, wt, b) = (
            Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng),
            Tensor::randn([o], 0.0, 0.1, &mut rng),
        );
        let (at, before4) = (sites(n, h, w, 9, &mut rng), winograd4_calls()[1]);
        assert_eq!(check_mode(&x, &wt, Some(&b), &P3, Some(UnaryOp::Silu), &at, true), 1);
        assert_eq!(winograd4_calls()[1] - before4, usize::from(expect_f4) * 2);
        let all: Vec<u32> = (0..(n * h * w) as u32).rev().collect();
        assert_eq!(
            (
                check_mode(&x, &wt, None, &P3, None, &all, true),
                check_mode(&x, &wt, Some(&b), &P3, None, &[], true)
            ),
            (1, 1)
        );
        if !expect_f4 {
            let b4 = winograd4_calls()[1];
            assert_eq!(
                (
                    check_mode(&x, &wt, Some(&b), &P3, Some(UnaryOp::Silu), &at, false),
                    winograd4_calls()[1] - b4
                ),
                (1, 0)
            );
        } else {
            let _g = no_grad();
            let dense =
                x.conv2d_act(&wt, Some(&b), &P3, Some(UnaryOp::Silu)).unwrap().to_vec::<f32>().unwrap();
            let (b2, b4) = (winograd_calls()[1], winograd4_calls()[1]);
            let y = x
                .conv2d_act_at(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_tensor(&at))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!((winograd_calls()[1] - b2, winograd4_calls()[1] - b4), (1, 0));
            for &s in &at {
                let (img, pix) = (s as usize / (h * w), s as usize % (h * w));
                for oc in 0..o {
                    let i = (img * o + oc) * h * w + pix;
                    assert!(y[i].is_finite() && (y[i] - dense[i]).abs() < 1e-4);
                }
            }
        }
    }
    for (n, c, o, h, w) in [(1, 64, 64, 20, 20), (2, 37, 13, 9, 7), (1, 300, 70, 5, 6)] {
        let (x, wt, b) = (
            Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c, 1, 1], 0.0, 0.1, &mut rng),
            Tensor::randn([o], 0.0, 0.1, &mut rng),
        );
        let at = sites(n, h, w, 11, &mut rng);
        for (bo, act) in [(Some(&b), None), (Some(&b), Some(UnaryOp::Silu)), (None, Some(UnaryOp::Relu))] {
            assert_eq!(check_mode(&x, &wt, bo, &P1, act, &at, false), 0);
        }
    }
    let (x, w, wd) = (
        Tensor::randn([2, 16, 10, 9], 0.0, 1.0, &mut rng),
        Tensor::randn([8, 16, 3, 3], 0.0, 0.1, &mut rng),
        Tensor::randn([16, 1, 3, 3], 0.0, 0.1, &mut rng),
    );
    for (wt, p, act, oh, ow) in [
        (&w, Conv2dParams { stride: [2, 2], ..P3 }, Some(UnaryOp::Silu), 5, 5),
        (&wd, Conv2dParams { groups: 16, ..P3 }, Some(UnaryOp::Silu), 10, 9),
        (&w, P3, None, 10, 9),
    ] {
        assert_eq!(check_mode(&x, wt, None, &p, act, &sites(2, oh, ow, 4, &mut rng), false), 0);
    }
    let _g = no_grad();
    let (xb, wb) = (Tensor::zeros([1, 64, 4, 4]), Tensor::zeros([64, 64, 3, 3]));
    assert!(
        xb.conv2d_act_at(&wb, None, &P3, None, &at_tensor(&[16])).is_err()
            && xb.conv2d_act_at(&wb, None, &P3, None, &Tensor::zeros([1])).is_err()
    );
}

#[test]
fn winograd_sites_isolation_and_tile_exclusivity() {
    let (mut rng, _g) = (Rng::seed(11), no_grad());
    // Strict 3x3 receptive-field isolation on F(4x4) shape (64->64 40x40).
    let (c, o, h, w) = (64usize, 64usize, 40usize, 40usize);
    let (mut x0, mut wt_vec) = (vec![0.0f32; c * h * w], vec![0.0f32; o * c * 9]);
    (x0[4 * w + 4], wt_vec[4], wt_vec[8]) = (1.0, 1.0 / 7.0, 0.3);
    let (wt, site) = (Tensor::from_vec(wt_vec, [o, c, 3, 3]).unwrap(), (4 * w + 4) as u32);
    let at_t = at_tensor(&[site]);
    let run_at = |x_vec: Vec<f32>| {
        let (x, b4) = (Tensor::from_vec(x_vec, [1, c, h, w]).unwrap(), winograd4_calls()[1]);
        let out = bits(&x.conv2d_act_at(&wt, None, &P3, None, &at_t).unwrap());
        assert_eq!(winograd4_calls()[1] - b4, 0);
        (0..o).map(|oc| out[oc * h * w + site as usize]).collect::<Vec<_>>()
    };
    let base = run_at(x0.clone());
    assert!((f32::from_bits(base[0]) - 1.0f32 / 7.0).abs() < 1e-6);
    for poison in [1e20_f32, f32::NAN] {
        let mut xp = x0.clone();
        xp[6 * w + 6] = poison;
        assert_eq!(run_at(xp), base);
    }

    // Full NaN-isolation outside 3x3 window (conv2d_act_at) and 6x6 patch (conv2d_act_at_tiles).
    for (c, o, h, w, tiled_f4) in
        [(64usize, 64usize, 20usize, 20usize, false), (64, 32, 35, 37, false), (64, 32, 35, 37, true)]
    {
        let x_vec = Tensor::randn([1, c, h, w], 0.0, 1.0, &mut rng).to_vec::<f32>().unwrap();
        let (wt, b) =
            (Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng), Tensor::randn([o], 0.0, 0.1, &mut rng));
        let chosen = [(0usize, 0usize), (4, 4), (5, 7), (h - 1, w - 1)];
        let at_vec: Vec<u32> = chosen.iter().map(|&(y, x)| (y * w + x) as u32).collect();
        let at_t = at_tensor(&at_vec);
        let run = |xi: &Tensor, dense: bool| {
            bits(
                &match (tiled_f4, dense) {
                    (true, true) => xi.conv2d_act(&wt, Some(&b), &P3, Some(UnaryOp::Silu)),
                    (true, false) => xi.conv2d_act_at_tiles(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_t),
                    (false, _) => xi.conv2d_act_at(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_t),
                }
                .unwrap(),
            )
        };
        let want = run(&Tensor::from_vec(x_vec.clone(), [1, c, h, w]).unwrap(), true);
        let mut keep = vec![false; h * w];
        for &(y0, x0) in &chosen {
            let (yl, yh, xl, xh) = if tiled_f4 {
                (
                    (4 * (y0 / 4)).saturating_sub(1),
                    (4 * (y0 / 4) + 5).min(h),
                    (4 * (x0 / 4)).saturating_sub(1),
                    (4 * (x0 / 4) + 5).min(w),
                )
            } else {
                (y0.saturating_sub(1), (y0 + 2).min(h), x0.saturating_sub(1), (x0 + 2).min(w))
            };
            (yl..yh).for_each(|y| keep[y * w + xl..y * w + xh].fill(true));
        }
        let x_nan = Tensor::from_vec(
            (0..c * h * w).map(|i| if keep[i % (h * w)] { x_vec[i] } else { f32::NAN }).collect(),
            [1, c, h, w],
        )
        .unwrap();
        let b4 = winograd4_calls()[1];
        let y = run(&x_nan, false);
        assert_eq!(winograd4_calls()[1] - b4, usize::from(tiled_f4));
        assert_sites_bits(&y, &want, o, h, w, &at_vec);
    }

    // Tile-list write exclusivity for Winograd F(2x2) and F(4x4).
    let check_tiles = |seed: u64,
                       (n, c, o, h, w): (usize, usize, usize, usize, usize),
                       tile: usize,
                       extra: (u32, u32),
                       f4: bool| {
        let mut rng = Rng::seed(seed);
        let (x, wt) = (
            Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng).to_vec::<f32>().unwrap(),
            Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng).to_vec::<f32>().unwrap(),
        );
        let (g, inp) = (
            ConvGeom { n, c, h, w, o, kh: 3, kw: 3, oh: h, ow: w, p: P3 },
            ConvInput { parts: &[ConvPart::contiguous(&x, c, h * w)] },
        );
        let (tw, all, mut dense) =
            (w.div_ceil(tile), h.div_ceil(tile) * w.div_ceil(tile), vec![0f32; n * o * h * w]);
        if f4 {
            winograd4_forward(inp, &wt, &transform_weights4(&wt, o, c), &mut dense, &g, None);
        } else {
            winograd_forward(inp, &transform_weights(&wt, o, c), &mut dense, &g, None);
        }
        let list = vec![
            0,
            1,
            2,
            extra.0,
            tw as u32 + extra.1,
            (2 * tw - 1) as u32,
            (all - 2) as u32,
            (all - 1) as u32,
        ];
        let lists = vec![list.clone(), Vec::new()];
        for threads in [1, 3, rayon::current_num_threads()] {
            let mut out = vec![f32::NAN; n * o * h * w];
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                if f4 {
                    winograd4_forward_at(
                        inp,
                        &wt,
                        &transform_weights4(&wt, o, c),
                        &mut out,
                        &g,
                        None,
                        &lists,
                    );
                } else {
                    winograd_forward_at(inp, &transform_weights(&wt, o, c), &mut out, &g, None, &lists);
                }
            });
            for (i, (&got, &want)) in out.iter().zip(&dense).enumerate() {
                let (img, pix) = (i / (o * h * w), i % (h * w));
                let t = ((pix / w) / tile * tw + (pix % w) / tile) as u32;
                if img == 0 && list.contains(&t) {
                    assert_eq!(got.to_bits(), want.to_bits());
                } else {
                    assert!(got.is_nan());
                }
            }
        }
    };
    check_tiles(6, (2, 64, 48, 15, 13), 2, (5, 3), false);
    check_tiles(7, (2, 32, 32, 29, 27), 4, (4, 2), true);
}
