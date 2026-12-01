//! The fused Muon step's groups and declines (`kernels::muon`): split groups match one-group bit for bit.

use super::{Rng, gpu, tensor};
use crate::GpuContext as Ctx;
use crate::kernels::muon::{MAX_STEPS, MuonMatrix, MuonSettings, muon_step_within};

const SHAPES: [(usize, usize); 7] = [(16, 27), (130, 40), (1, 5), (260, 290), (70, 300), (96, 96), (5, 1)];
const LARGEST: u64 = 260 * 292 * 4;
type C3 = (f32, f32, f32);
type C5 = (f32, f32, f32, f32, f32);

fn mk_settings(steps: usize, cs9: bool, polar: &[C3], c9: &[C5]) -> MuonSettings {
    let (mut step_coeffs, mut cs9_coeffs) =
        ([(0.0, 0.0, 0.0); MAX_STEPS], [(0.0, 0.0, 0.0, 0.0, 0.0); MAX_STEPS]);
    step_coeffs[..polar.len()].copy_from_slice(polar);
    cs9_coeffs[..c9.len()].copy_from_slice(c9);
    MuonSettings {
        momentum: 0.9,
        nesterov: true,
        step_coeffs,
        cs9_coeffs,
        cs9,
        steps,
        schatten4: true,
        eps: 1e-7,
        lr: 0.5,
    }
}

fn run_with(
    ctx: &Ctx,
    max_bytes: u64,
    bindings: usize,
    s: &MuonSettings,
) -> (bool, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let rng = &mut Rng::new(29);
    let ts: Vec<_> = SHAPES
        .iter()
        .map(|&(r, c)| ([1.0, 1.0, 0.5].map(|a| tensor(ctx, &rng.vec(r * c, -a, a), &[r, c])), r, c))
        .collect();
    let before: Vec<Vec<f32>> = ts.iter().map(|t| t.0[0].to_vec().unwrap()).collect();
    let items: Vec<_> = ts
        .iter()
        .map(|([p, m, g], rows, cols)| MuonMatrix {
            p: p.raw(),
            m: m.raw(),
            g: g.raw(),
            rows: *rows,
            cols: *cols,
            scale: (*rows as f32 / *cols as f32).max(1.0).sqrt(),
            depthwise: false,
        })
        .collect();
    let ran = muon_step_within(ctx, &items, s, max_bytes, bindings).unwrap();
    (ran, before, ts.iter().map(|t| t.0[0].to_vec().unwrap()).collect())
}

#[track_caller]
fn assert_groups_match(ctx: &Ctx, s: &MuonSettings, tag: &str) {
    let (ran, before, whole) = run_with(ctx, 1 << 30, ctx.caps().max_storage_buffers as usize, s);
    assert!(ran && before.iter().zip(&whole).all(|(b, w)| b != w), "{tag}");
    let (ran, _, grouped) = run_with(ctx, LARGEST, 5, s);
    assert!(ran);
    for (i, (g, w)) in grouped.iter().zip(&whole).enumerate() {
        assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "{tag} matrix {i} {:?}", SHAPES[i]);
    }
}

#[test]
fn muon_polar_groups_match_one_group() {
    let coeffs = [
        (4.216_272_4, -12.289_586, 9.009_986),
        (4.152_54, -11.770_327, 8.558_353),
        (3.887_979, -9.771_957, 6.839_154_7),
        (3.287_126, -5.261_409, 3.046_717_4),
    ];
    assert_groups_match(&gpu!(), &mk_settings(4, false, &coeffs, &[]), "polar");
}

#[test]
fn muon_cs9_groups_match_one_group() {
    let ctx = gpu!();
    let coeffs = [
        (-1.149_836, 0.234_306_05, -0.042_710_006, 0.069_763_21, 135.661_48),
        (-1.158_462, 0.242_525_31, -0.298_174_05, 0.491_120_82, 113.502_03),
        (-1.261_140_8, 0.343_998, -1.070_805_2, 1.935_225_4, 29.709_389),
    ];
    assert_groups_match(&ctx, &mk_settings(3, true, &[], &coeffs), "cs9");
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn muon_groups_match_one_group() {
    let s = MuonSettings::uniform(0.9, true, (3.4445, -4.775, 2.0315), 5, 1e-7, 0.5);
    assert_groups_match(&gpu!(), &s, "uniform");
}

#[test]
fn muon_declines_without_writing() {
    let ctx = gpu!();
    let s = MuonSettings::uniform(0.9, true, (3.4445, -4.775, 2.0315), 5, 1e-7, 0.5);
    for (max_bytes, bindings, what) in [(1 << 30, 4, "four bindings"), (LARGEST - 4, 8, "past binding size")]
    {
        let (ran, before, after) = run_with(&ctx, max_bytes, bindings, &s);
        assert!(!ran && before == after, "{what}");
    }
}
