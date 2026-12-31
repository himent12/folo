//! Shared fixtures, model builders, and NaN-safe assertions for `folo-wasm` integration tests.

#![allow(dead_code, unused_macros)]

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::world::{ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::{FoloModel, ModelConfig};
use folo_world::{WorldVae, WorldVaeConfig, WorldVaeMeta, write_world_vae_to_bytes};
pub use pollster::block_on;
use serde::de::DeserializeOwned;

macro_rules! cached_bytes {
    ($vis:vis $name:ident, $init:expr) => {
        $vis fn $name() -> Vec<u8> {
            static BYTES: ::std::sync::OnceLock<Vec<u8>> = ::std::sync::OnceLock::new();
            BYTES.get_or_init(|| $init).clone()
        }
    };
}

pub fn save_to_bytes<F: FnOnce(&std::path::Path)>(tag: &str, name: &str, write: F) -> Vec<u8> {
    let dir = TestDir::new(tag);
    let path = dir.join(name);
    write(&path);
    std::fs::read(&path).unwrap()
}

pub fn has_gpu() -> bool {
    matches!(
        folo_gpu::GpuContext::shared(),
        Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok()
    )
}

pub fn fill_named(m: &impl Module, val: f32, pred: impl Fn(&str) -> bool) -> usize {
    let (_g, mut n) = (no_grad(), 0);
    for t in m.named_tensors() {
        if pred(&t.name) {
            t.tensor.copy_from(&Tensor::full(t.tensor.dims(), val)).unwrap();
            n += 1;
        }
    }
    n
}

pub fn perturb_named(m: &impl Module, seed: u64, std: f32, patterns: &[&str]) {
    let (mut rng, _g) = (Rng::seed(seed), no_grad());
    for (name, p) in m.named_parameters() {
        if patterns.iter().any(|&pat| name.contains(pat)) {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, &mut rng)).unwrap();
        }
    }
}

pub fn build_vae_bytes(cfg: WorldVaeConfig, seed: u64) -> Vec<u8> {
    let vae = WorldVae::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    write_world_vae_to_bytes(&vae, &WorldVaeMeta::new(cfg).unwrap(), None).unwrap()
}

/// Replaces the batch statistics and class outputs of a fresh model, so that boxes, classes, scores and what a task
/// branch predicts differ from place to place, as after training. A fresh model predicts nearly the same everywhere.
pub fn randomize(m: &dyn Module, seed: u64, v2: bool) {
    let (_g, mut rng) = (no_grad(), Rng::seed(seed));
    let var = if v2 { [0.1, 0.35] } else { [0.05, 0.25] };
    for t in m.named_tensors() {
        let class_output = (t.name.starts_with("head.cls.") && t.name.contains(".out."))
            || (t.name.starts_with("head.o2o.") && t.name.contains(".cls.out."));
        let [lo, hi] = match t.name.rsplit('.').next().unwrap() {
            "running_mean" => [-0.2, 0.2],
            "running_var" => var,
            "bias" if class_output => [-0.2, 0.2],
            "weight" if class_output => {
                t.tensor.mul_scalar_assign(0.03).unwrap();
                continue;
            }
            _ => continue,
        };
        t.tensor.copy_from(&Tensor::rand_uniform(t.tensor.dims(), lo, hi, &mut rng)).unwrap();
    }
}

pub fn zero_cls_biases(m: &impl Module) {
    fill_named(m, 0.0, |n| {
        ((n.starts_with("head.cls.") || n.starts_with("head.o2o.")) && n.ends_with(".out.bias"))
            || (n.starts_with("head.o2o.") && n.ends_with(".cls.bias"))
    });
}

pub fn fill_cls_biases(m: &impl Module, val: f32) {
    fill_named(m, val, |n| n.starts_with("head.cls.") && n.ends_with(".out.bias"));
}

pub fn sorted_json_keys(v: &impl serde::Serialize) -> Vec<String> {
    let mut keys: Vec<String> =
        serde_json::to_value(v).unwrap().as_object().unwrap().keys().cloned().collect();
    keys.sort_unstable();
    keys
}

pub fn rgba_gradient(w: u32, h: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [(x * 255 / w) as u8, (y * 255 / h) as u8, ((x + y) % 256) as u8, (x % 7) as u8]
            })
        })
        .collect()
}

pub fn pattern_rgba(w: u32, h: u32, offset: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    ((x * 7 + offset) % 256) as u8,
                    ((y * 11 + offset) % 256) as u8,
                    (((x + y) * 5 + offset) % 256) as u8,
                    ((x ^ y) % 251) as u8,
                ]
            })
        })
        .collect()
}

pub fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
}

cached_bytes!(pub detector_only_bytes, {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
    m.set_classes(vec!["a".into(), "b".into()]).unwrap();
    save_to_bytes("wasm-detect-reject", "det.folo", |p| m.save(p).unwrap())
});

pub fn env_space(env_id: &str, resolution: [u32; 2], continuous: bool) -> ActionSpace {
    create_env(env_id, EnvConfig { resolution, continuous: Some(continuous), ..Default::default() })
        .unwrap()
        .action_space()
}

#[track_caller]
pub fn assert_close_f32(got: f32, want: f32, tol: f32, label: &str) {
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() <= tol,
        "{label}: got {got}, want {want} (tol {tol})"
    );
}

#[track_caller]
pub fn assert_opt_f32_close(got: Option<f32>, want: Option<f32>, tol: f32, label: &str) {
    match (got, want) {
        (Some(g), Some(w)) => assert!((g - w).abs() < tol, "{label}: got {g}, want {w} (tol {tol})"),
        _ => panic!("{label}: expected Some/Some, got {got:?} vs {want:?}"),
    }
}

#[track_caller]
pub fn assert_rgba_close(got: &[u8], want: &[u8], max_diff: u8, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: RGBA length mismatch");
    let diff = got.iter().zip(want).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(diff <= max_diff, "{label}: RGBA max diff {diff} > {max_diff}");
}

pub fn box_is_finite(b: &ScoredBox) -> bool {
    [b.score, b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite)
}

#[track_caller]
pub fn assert_boxes_valid_in_bounds(boxes: &[ScoredBox], w: u32, h: u32) {
    let (wf, hf) = (w as f32, h as f32);
    for b in boxes {
        assert!(
            box_is_finite(b)
                && b.x1 >= 0.0
                && b.y1 >= 0.0
                && b.x2 <= wf
                && b.y2 <= hf
                && b.x1 <= b.x2
                && b.y1 <= b.y2,
            "invalid/out-of-bounds box in [0..{w}, 0..{h}]: {b:?}"
        );
    }
}

#[inline]
fn box_within_tol(b: &ScoredBox, w: &ScoredBox, score_tol: f32, coord_tol: f32) -> bool {
    b.class == w.class
        && box_is_finite(b)
        && box_is_finite(w)
        && (b.score - w.score).abs() < score_tol
        && [b.x1 - w.x1, b.y1 - w.y1, b.x2 - w.x2, b.y2 - w.y2].iter().all(|d| d.abs() < coord_tol)
}

#[track_caller]
pub fn assert_boxes_close_unordered(
    got: &[ScoredBox],
    want: &[ScoredBox],
    score_tol: f32,
    coord_tol: f32,
    exact_len: bool,
    label: &str,
) {
    assert!(!want.is_empty(), "{label}: needs reference boxes");
    if exact_len {
        assert_eq!(got.len(), want.len(), "{label}: count mismatch");
    }
    for w in want {
        assert!(
            got.iter().any(|b| box_within_tol(b, w, score_tol, coord_tol)),
            "{label}: no box matches {w:?}"
        );
    }
}

#[track_caller]
pub fn assert_boxes_close_ordered(
    got: &[ScoredBox],
    want: &[ScoredBox],
    score_tol: f32,
    coord_tol: f32,
    label: &str,
) {
    assert_eq!(got.len(), want.len(), "{label}: box count mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(box_within_tol(g, w, score_tol, coord_tol), "{label}[{i}]: got {g:?}, want {w:?}");
    }
}

#[track_caller]
pub fn from_json<T: DeserializeOwned>(json: &str) -> T {
    serde_json::from_str(json).unwrap_or_else(|e| panic!("invalid test JSON `{json}`: {e}"))
}

#[track_caller]
pub fn assert_json_err_all<T: DeserializeOwned>(cases: &[&str]) {
    for &json in cases {
        assert!(serde_json::from_str::<T>(json).is_err(), "expected JSON error for `{json}`");
    }
}
