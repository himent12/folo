//! `conv2d_act_at` / `conv2d_act_at_tiles` on CPU: bit-exact dense parity on Winograd, pointwise, and fallback
//! paths, receptive-field / tile-patch isolation, and tile-list write exclusivity.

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

fn at_tensor(at: &[u32]) -> Tensor {
    Tensor::from_vec(at.to_vec(), [at.len()]).unwrap()
}

fn assert_sites_bits(got: &[u32], want: &[u32], o: usize, oh: usize, ow: usize, at: &[u32], tag: &str) {
    for &s in at {
        let (img, pix) = (s as usize / (oh * ow), s as usize % (oh * ow));
        for oc in 0..o {
            let i = (img * o + oc) * oh * ow + pix;
            assert_eq!(got[i], want[i], "{tag}, site {s}, channel {oc}");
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
    let dense_out = x.conv2d_act(w, b, p, act).unwrap();
    let before = winograd_calls()[1];
    let t = at_tensor(at);
    let y = if tiled { x.conv2d_act_at_tiles(w, b, p, act, &t) } else { x.conv2d_act_at(w, b, p, act, &t) }
        .unwrap();
    let ran = winograd_calls()[1] - before;
    let (_, o, oh, ow) = y.dims4().unwrap();
    assert_eq!(y.dims(), dense_out.dims());
    assert_sites_bits(&bits(&y), &bits(&dense_out), o, oh, ow, at, &format!("tiled={tiled}"));
    ran
}

fn check(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    at: &[u32],
) -> usize {
    check_mode(x, w, b, p, act, at, false)
}

#[test]
fn winograd_sites_are_the_dense_values() {
    let mut rng = Rng::seed(3);
    for (n, c, o, h, w, expect_f4) in [
        (2, 64, 64, 13, 11, false),
        (1, 96, 64, 20, 20, false),
        (2, 32, 32, 35, 37, false),
        (2, 64, 32, 35, 37, true),
        (1, 16, 32, 80, 44, true),
        (3, 64, 64, 1, 7, false),
        (1, 64, 72, 11, 11, false),
    ] {
        let x = Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng);
        let wt = Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng);
        let b = Tensor::randn([o], 0.0, 0.1, &mut rng);
        let at = sites(n, h, w, 9, &mut rng);
        let before4 = winograd4_calls()[1];
        assert_eq!(check_mode(&x, &wt, Some(&b), &P3, Some(UnaryOp::Silu), &at, true), 1);
        assert_eq!(winograd4_calls()[1] - before4, usize::from(expect_f4) * 2);
        let all: Vec<u32> = (0..(n * h * w) as u32).rev().collect();
        assert_eq!(check_mode(&x, &wt, None, &P3, None, &all, true), 1);
        assert_eq!(check_mode(&x, &wt, Some(&b), &P3, None, &[], true), 1);

        if !expect_f4 {
            let before4 = winograd4_calls()[1];
            assert_eq!(check(&x, &wt, Some(&b), &P3, Some(UnaryOp::Silu), &at), 1);
            assert_eq!(winograd4_calls()[1] - before4, 0);
        } else {
            let _g = no_grad();
            let dense =
                x.conv2d_act(&wt, Some(&b), &P3, Some(UnaryOp::Silu)).unwrap().to_vec::<f32>().unwrap();
            let at_t = Tensor::from_vec(at.clone(), [at.len()]).unwrap();
            let (before, before4) = (winograd_calls()[1], winograd4_calls()[1]);
            let y = x
                .conv2d_act_at(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_t)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!((winograd_calls()[1] - before, winograd4_calls()[1] - before4), (1, 0));
            for &s in &at {
                let (img, pix) = (s as usize / (h * w), s as usize % (h * w));
                for oc in 0..o {
                    let i = (img * o + oc) * h * w + pix;
                    assert!(y[i].is_finite() && (y[i] - dense[i]).abs() < 1e-4);
                }
            }
        }
    }
}

#[test]
fn winograd_sites_isolate_outside_patch() {
    let mut rng = Rng::seed(11);
    let _g = no_grad();

    // Strict 3×3 receptive-field isolation of `conv2d_act_at` on an F(4x4) shape (`64->64 40x40`).
    {
        let (c, o, h, w) = (64usize, 64usize, 40usize, 40usize);
        let (mut x0, mut wt_vec) = (vec![0.0f32; c * h * w], vec![0.0f32; o * c * 9]);
        (x0[4 * w + 4], wt_vec[4], wt_vec[8]) = (1.0, 1.0 / 7.0, 0.3);
        let wt = Tensor::from_vec(wt_vec, [o, c, 3, 3]).unwrap();
        let site = (4 * w + 4) as u32;
        let at_t = Tensor::from_vec(vec![site], [1]).unwrap();
        let run_at = |x_vec: Vec<f32>| {
            let x = Tensor::from_vec(x_vec, [1, c, h, w]).unwrap();
            let before4 = winograd4_calls()[1];
            let out = bits(&x.conv2d_act_at(&wt, None, &P3, None, &at_t).unwrap());
            assert_eq!(winograd4_calls()[1] - before4, 0);
            (0..o).map(|oc| out[oc * h * w + site as usize]).collect::<Vec<_>>()
        };
        let base = run_at(x0.clone());
        assert!((f32::from_bits(base[0]) - 1.0f32 / 7.0).abs() < 1e-6);
        for poison in [1e20_f32, f32::NAN] {
            let mut xp = x0.clone();
            xp[6 * w + 6] = poison;
            assert_eq!(run_at(xp), base, "leaked input (6,6)={poison} into (4,4)");
        }
    }

    // Full NaN-isolation outside the 3×3 window (`conv2d_act_at`) and 6×6 patch (`conv2d_act_at_tiles`).
    for (c, o, h, w, tiled_f4) in
        [(64usize, 64usize, 20usize, 20usize, false), (64, 32, 35, 37, false), (64, 32, 35, 37, true)]
    {
        let x_vec = Tensor::randn([1, c, h, w], 0.0, 1.0, &mut rng).to_vec::<f32>().unwrap();
        let x_clean = Tensor::from_vec(x_vec.clone(), [1, c, h, w]).unwrap();
        let wt = Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng);
        let b = Tensor::randn([o], 0.0, 0.1, &mut rng);
        let chosen = [(0usize, 0usize), (4, 4), (5, 7), (h - 1, w - 1)];
        let at_vec: Vec<u32> = chosen.iter().map(|&(y, x)| (y * w + x) as u32).collect();
        let at_t = at_tensor(&at_vec);
        let run = |x_in: &Tensor, dense_ref: bool| {
            let t = match (tiled_f4, dense_ref) {
                (true, true) => x_in.conv2d_act(&wt, Some(&b), &P3, Some(UnaryOp::Silu)),
                (true, false) => x_in.conv2d_act_at_tiles(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_t),
                (false, _) => x_in.conv2d_act_at(&wt, Some(&b), &P3, Some(UnaryOp::Silu), &at_t),
            };
            bits(&t.unwrap())
        };
        let want = run(&x_clean, true);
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
        let poisoned: Vec<f32> =
            (0..c * h * w).map(|i| if keep[i % (h * w)] { x_vec[i] } else { f32::NAN }).collect();
        let x_nan = Tensor::from_vec(poisoned, [1, c, h, w]).unwrap();
        let before4 = winograd4_calls()[1];
        let y = run(&x_nan, false);
        assert_eq!(winograd4_calls()[1] - before4, usize::from(tiled_f4));
        assert_sites_bits(&y, &want, o, h, w, &at_vec, "isolate");
    }
}

#[test]
fn pointwise_sites_are_the_dense_values() {
    let mut rng = Rng::seed(4);
    for (n, c, o, h, w) in [(1, 64, 64, 20, 20), (2, 37, 13, 9, 7), (1, 300, 70, 5, 6)] {
        let (x, wt, b) = (
            Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c, 1, 1], 0.0, 0.1, &mut rng),
            Tensor::randn([o], 0.0, 0.1, &mut rng),
        );
        let at = sites(n, h, w, 11, &mut rng);
        for (bo, act) in [(Some(&b), None), (Some(&b), Some(UnaryOp::Silu)), (None, Some(UnaryOp::Relu))] {
            assert_eq!(check(&x, &wt, bo, &P1, act, &at), 0);
        }
    }
}

#[test]
fn other_convs_fall_back_to_dense() {
    let mut rng = Rng::seed(5);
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
        assert_eq!(check(&x, wt, None, &p, act, &sites(2, oh, ow, 4, &mut rng)), 0);
    }
}

#[test]
fn bad_sites_are_errors() {
    let _g = no_grad();
    let (x, w) = (Tensor::zeros([1, 64, 4, 4]), Tensor::zeros([64, 64, 3, 3]));
    assert!(x.conv2d_act_at(&w, None, &P3, None, &Tensor::from_vec(vec![16u32], [1]).unwrap()).is_err());
    assert!(x.conv2d_act_at(&w, None, &P3, None, &Tensor::zeros([1])).is_err());
}

fn check_tile_list_only(
    seed: u64,
    (n, c, o, h, w): (usize, usize, usize, usize, usize),
    tile: usize,
    extra: (u32, u32),
    run_dense: impl Fn(ConvInput<'_>, &[f32], &mut [f32], &ConvGeom),
    run_at: impl Fn(ConvInput<'_>, &[f32], &mut [f32], &ConvGeom, &[Vec<u32>]) + Sync,
) {
    let mut rng = Rng::seed(seed);
    let x = Tensor::randn([n, c, h, w], 0.0, 1.0, &mut rng).to_vec::<f32>().unwrap();
    let wt = Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng).to_vec::<f32>().unwrap();
    let g = ConvGeom { n, c, h, w, o, kh: 3, kw: 3, oh: h, ow: w, p: P3 };
    let part = [ConvPart::contiguous(&x, c, h * w)];
    let input = ConvInput { parts: &part };
    let (tw, all) = (w.div_ceil(tile), h.div_ceil(tile) * w.div_ceil(tile));
    let mut dense = vec![0f32; n * o * h * w];
    run_dense(input, &wt, &mut dense, &g);
    let list: Vec<u32> = vec![
        0,
        1,
        2,
        extra.0,
        (tw as u32 + extra.1),
        (2 * tw - 1) as u32,
        (all - 2) as u32,
        (all - 1) as u32,
    ];
    let lists = vec![list.clone(), Vec::new()];
    for threads in [1, 3, rayon::current_num_threads()] {
        let mut out = vec![f32::NAN; n * o * h * w];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| run_at(input, &wt, &mut out, &g, &lists));
        for (i, (&got, &want)) in out.iter().zip(&dense).enumerate() {
            let (img, pix) = (i / (o * h * w), i % (h * w));
            let t = ((pix / w) / tile * tw + (pix % w) / tile) as u32;
            if img == 0 && list.contains(&t) {
                assert_eq!(got.to_bits(), want.to_bits(), "{threads} threads: element {i}");
            } else {
                assert!(got.is_nan(), "{threads} threads: element {i} outside tile list was written");
            }
        }
    }
}

#[test]
fn tile_list_writes_its_tiles_only() {
    check_tile_list_only(
        6,
        (2, 64, 48, 15, 13),
        2,
        (5, 3),
        |input, wt, out, g| winograd_forward(input, &transform_weights(wt, g.o, g.c), out, g, None),
        |input, wt, out, g, lists| {
            winograd_forward_at(input, &transform_weights(wt, g.o, g.c), out, g, None, lists)
        },
    );
}

#[test]
fn tile_list4_writes_its_tiles_only() {
    check_tile_list_only(
        7,
        (2, 32, 32, 29, 27),
        4,
        (4, 2),
        |input, wt, out, g| winograd4_forward(input, wt, &transform_weights4(wt, g.o, g.c), out, g, None),
        |input, wt, out, g, lists| {
            winograd4_forward_at(input, wt, &transform_weights4(wt, g.o, g.c), out, g, None, lists)
        },
    );
}
