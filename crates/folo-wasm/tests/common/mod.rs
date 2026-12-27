//! Shared fixtures, model builders, and NaN-safe assertions for `folo-wasm` integration tests.

#![allow(dead_code, unused_macros)]

use std::sync::OnceLock;

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::world::{ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::{FoloModel, ModelConfig};
use serde::de::DeserializeOwned;

/// Define a `OnceLock`-cached `fn() -> Vec<u8>` fixture builder.
macro_rules! cached_bytes {
    ($vis:vis $name:ident, $init:expr) => {
        $vis fn $name() -> Vec<u8> {
            static BYTES: ::std::sync::OnceLock<Vec<u8>> = ::std::sync::OnceLock::new();
            BYTES.get_or_init(|| $init).clone()
        }
    };
}

/// Save a `.folo` model into a temporary [`TestDir`] and return its raw bytes.
pub fn save_to_bytes<F: FnOnce(&std::path::Path)>(tag: &str, name: &str, write: F) -> Vec<u8> {
    let dir = TestDir::new(tag);
    let path = dir.join(name);
    write(&path);
    std::fs::read(&path).unwrap()
}

/// Whether a usable GPU adapter is available (or software GPU tests are explicitly enabled).
pub fn has_gpu() -> bool {
    matches!(
        folo_gpu::GpuContext::shared(),
        Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok()
    )
}

/// Zero out all detection classification output biases (`head.cls.*.out.bias` and `head.o2o.*`).
pub fn zero_cls_biases(m: &impl Module) {
    let _g = no_grad();
    for t in m.named_tensors() {
        if ((t.name.starts_with("head.cls.") || t.name.starts_with("head.o2o."))
            && t.name.ends_with(".out.bias"))
            || (t.name.starts_with("head.o2o.") && t.name.ends_with(".cls.bias"))
        {
            t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
        }
    }
}

/// Fill all `head.cls.*.out.bias` tensors with a constant value.
pub fn fill_cls_biases(m: &impl Module, val: f32) {
    let _g = no_grad();
    for t in m.named_tensors() {
        if t.name.starts_with("head.cls.") && t.name.ends_with(".out.bias") {
            let filled = Tensor::from_vec(vec![val; t.tensor.numel()], t.tensor.dims()).unwrap();
            t.tensor.copy_from(&filled).unwrap();
        }
    }
}

/// Deterministic gradient RGBA test image (`width * height * 4` bytes).
pub fn rgba_gradient(w: u32, h: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [(x * 255 / w) as u8, (y * 255 / h) as u8, ((x + y) % 256) as u8, (x % 7) as u8]
            })
        })
        .collect()
}

/// Deterministic textured RGBA test image (`width * height * 4` bytes) parameterized by `offset`.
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

/// Pack tight RGB bytes (`[R, G, B]`) into tight RGBA bytes (`[R, G, B, 255]`).
pub fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
}

/// Minimal valid detector-only `.folo` file bytes (for rejecting non-world / non-omni checkpoints).
pub fn detector_only_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
            m.set_classes(vec!["a".into(), "b".into()]).unwrap();
            save_to_bytes("wasm-detect-reject", "det.folo", |p| m.save(p).unwrap())
        })
        .clone()
}

/// Action space of a built-in environment at the given resolution and action mode.
pub fn env_space(env_id: &str, resolution: [u32; 2], continuous: bool) -> ActionSpace {
    create_env(env_id, EnvConfig { resolution, continuous: Some(continuous), ..Default::default() })
        .unwrap()
        .action_space()
}

/// NaN-safe absolute tolerance assertion on finite `f32` values.
#[track_caller]
pub fn assert_close_f32(got: f32, want: f32, tol: f32, label: &str) {
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() <= tol,
        "{label}: got {got}, want {want} (tol {tol})"
    );
}

/// NaN-safe absolute tolerance assertion on `Option<f32>` (both must be `Some` and finite).
#[track_caller]
pub fn assert_opt_f32_close(got: Option<f32>, want: Option<f32>, tol: f32, label: &str) {
    match (got, want) {
        (Some(g), Some(w)) => assert!((g - w).abs() < tol, "{label}: got {g}, want {w} (tol {tol})"),
        _ => panic!("{label}: expected Some/Some, got {got:?} vs {want:?}"),
    }
}

/// Assert two RGBA buffers have equal length and max per-byte difference `<= max_diff`.
#[track_caller]
pub fn assert_rgba_close(got: &[u8], want: &[u8], max_diff: u8, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: RGBA length mismatch");
    let diff = got.iter().zip(want).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(diff <= max_diff, "{label}: RGBA max diff {diff} > {max_diff}");
}

/// Raw predictions may extend past an edge, but every coordinate and score must be finite.
pub fn box_is_finite(b: &ScoredBox) -> bool {
    [b.score, b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite)
}

/// Assert every box has finite score and coordinates within `[0..w, 0..h]`.
#[track_caller]
pub fn assert_boxes_valid_in_bounds(boxes: &[ScoredBox], w: u32, h: u32) {
    let (wf, hf) = (w as f32, h as f32);
    for b in boxes {
        assert!(box_is_finite(b), "non-finite box emitted: {b:?}");
        assert!(
            b.x1 >= 0.0 && b.y1 >= 0.0 && b.x2 <= wf && b.y2 <= hf && b.x1 <= b.x2 && b.y1 <= b.y2,
            "box out of [0..{w}, 0..{h}] bounds: {b:?}"
        );
    }
}

#[inline]
fn box_within_tol(b: &ScoredBox, w: &ScoredBox, score_tol: f32, coord_tol: f32) -> bool {
    b.class == w.class
        && b.score.is_finite()
        && w.score.is_finite()
        && (b.score - w.score).abs() < score_tol
        && [b.x1, b.y1, b.x2, b.y2, w.x1, w.y1, w.x2, w.y2].iter().all(|v| v.is_finite())
        && [b.x1 - w.x1, b.y1 - w.y1, b.x2 - w.x2, b.y2 - w.y2].iter().all(|d| d.abs() < coord_tol)
}

/// NaN-safe unordered box matching assertion (used for GPU vs CPU detector parity).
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

/// NaN-safe ordered zip box matching assertion (used for Omni CPU vs GPU parity).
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
        assert!(
            box_within_tol(g, w, score_tol, coord_tol),
            "{label}[{i}]: box mismatch got {g:?}, want {w:?} (score_tol={score_tol}, coord_tol={coord_tol})"
        );
    }
}

/// Deserialize a JSON snippet into `T`, panicking with context on error.
#[track_caller]
pub fn from_json<T: DeserializeOwned>(json: &str) -> T {
    serde_json::from_str(json).unwrap_or_else(|e| panic!("invalid test JSON `{json}`: {e}"))
}

/// Assert every JSON snippet fails to deserialize into `T`.
#[track_caller]
pub fn assert_json_err_all<T: DeserializeOwned>(cases: &[&str]) {
    for &json in cases {
        assert!(serde_json::from_str::<T>(json).is_err(), "expected JSON error for `{json}`");
    }
}
