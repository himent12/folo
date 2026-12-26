//! Shared tensor, detection, gradient, parameter-snapshot, and serde assertions for `folo-omni` tests.

use std::collections::BTreeMap;

use folo_core::{DType, Device, Grads, Tensor, no_grad};
use folo_nn::{Module, NamedTensor};
use folo_omni::{FoloOmniModel, FuturePyramid, TemporalDetectOutput};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use serde::Serialize;
use serde::de::DeserializeOwned;

pub fn to_cpu_f32(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

fn max_or_nan(acc: f32, d: f32) -> f32 {
    if d.is_nan() || acc.is_nan() { f32::NAN } else { acc.max(d) }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, max_or_nan)
}

pub fn max_and_mean_abs_diff(got: &Tensor, want: &Tensor) -> (f32, f32) {
    assert_eq!(got.dims(), want.dims(), "shape mismatch: {:?} vs {:?}", got.dims(), want.dims());
    let (g, w) = (to_cpu_f32(got), to_cpu_f32(want));
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    for (&a, &b) in g.iter().zip(&w) {
        let d = (a - b).abs();
        max_d = max_or_nan(max_d, d);
        sum_d += d as f64;
    }
    (max_d, (sum_d / g.len().max(1) as f64) as f32)
}

pub fn tensor_max_abs(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "shape mismatch: {:?} vs {:?}", a.dims(), b.dims());
    max_abs_diff(&to_cpu_f32(a), &to_cpu_f32(b))
}

pub fn fp_max_diff(a: &FuturePyramid, b: &FuturePyramid) -> f32 {
    [(&a.f3, &b.f3), (&a.f4, &b.f4), (&a.f5, &b.f5)]
        .into_iter()
        .map(|(x, y)| tensor_max_abs(x, y))
        .fold(0.0, max_or_nan)
}

#[track_caller]
pub fn assert_all_finite(t: &Tensor, label: &str) {
    let vals = to_cpu_f32(t);
    assert!(!vals.is_empty() && vals.iter().all(|v| v.is_finite()), "{label}: empty or non-finite");
}

#[track_caller]
pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (to_cpu_f32(got), to_cpu_f32(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

#[track_caller]
pub fn assert_max_abs(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let (diff, _) = max_and_mean_abs_diff(got, want);
    assert!(diff < tol, "{label}: max_abs_diff {diff:.6e} >= {tol:.6e}");
}

#[track_caller]
pub fn assert_bits_eq(a: &Tensor, b: &Tensor, label: &str) {
    assert_eq!(a.dims(), b.dims(), "{label}: shape mismatch");
    for (i, (x, y)) in to_cpu_f32(a).iter().zip(&to_cpu_f32(b)).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: {x} != {y} (not bit-identical)");
    }
}

#[track_caller]
pub fn assert_pairs_close(pairs: &[(&Tensor, &Tensor, &str)], atol: f32, rtol: f32) {
    pairs.iter().for_each(|&(g, w, l)| assert_close(g, w, atol, rtol, l));
}

#[track_caller]
pub fn assert_pairs_bits_eq(pairs: &[(&Tensor, &Tensor, &str)]) {
    pairs.iter().for_each(|&(a, b, l)| assert_bits_eq(a, b, l));
}

#[track_caller]
pub fn assert_fp_bits_eq(a: &FuturePyramid, b: &FuturePyramid, label: &str) {
    for (ta, tb, lvl) in [(&a.f3, &b.f3, "f3"), (&a.f4, &b.f4, "f4"), (&a.f5, &b.f5, "f5")] {
        assert_bits_eq(ta, tb, &format!("{label}.{lvl}"));
    }
}

#[track_caller]
pub fn assert_fp_close(a: &FuturePyramid, b: &FuturePyramid, atol: f32, rtol: f32, label: &str) {
    for (ta, tb, lvl) in [(&a.f3, &b.f3, "f3"), (&a.f4, &b.f4, "f4"), (&a.f5, &b.f5, "f5")] {
        assert_close(ta, tb, atol, rtol, &format!("{label}.{lvl}"));
    }
}

#[track_caller]
pub fn assert_named_tensors_close(a: &[NamedTensor], b: &[NamedTensor], atol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: tensor count mismatch");
    for (ta, tb) in a.iter().zip(b) {
        assert_eq!(ta.name, tb.name, "{label}: tensor name mismatch");
        assert_eq!(ta.tensor.dims(), tb.tensor.dims(), "{label} `{}` shape mismatch", ta.name);
        let diff = max_abs_diff(&to_cpu_f32(&ta.tensor), &to_cpu_f32(&tb.tensor));
        assert!(diff < atol, "{label} `{}` drifted by {diff} (atol={atol})", ta.name);
    }
}

#[track_caller]
pub fn assert_grads_close(
    m_a: &dyn Module,
    g_a: &Grads,
    m_b: &dyn Module,
    g_b: &Grads,
    atol: f32,
    rtol: f32,
    label: &str,
) {
    let (pa_list, pb_list) = (m_a.named_parameters(), m_b.named_parameters());
    assert_eq!(pa_list.len(), pb_list.len(), "{label}: param count mismatch");
    for ((name_a, pa), (name_b, pb)) in pa_list.into_iter().zip(pb_list) {
        assert_eq!(name_a, name_b, "{label}: param name mismatch");
        match (g_a.get(&pa), g_b.get(&pb)) {
            (Some(ga), Some(gb)) => assert_close(ga, gb, atol, rtol, &format!("{label} grad `{name_a}`")),
            (None, None) => {}
            (a, b) => {
                panic!("{label}: grad presence mismatch on `{name_a}`: a={}, b={}", a.is_some(), b.is_some())
            }
        }
    }
}

#[track_caller]
pub fn assert_grad_nonzero(grads: &Grads, p: &Tensor, min_abs: f32, label: &str) {
    let g = to_cpu_f32(grads.get(p).unwrap_or_else(|| panic!("missing grad on {label}")));
    assert!(g.iter().all(|v| v.is_finite()), "non-finite grad on {label}");
    assert!(g.iter().any(|v| v.abs() > min_abs), "zero grad on {label}");
}

#[track_caller]
pub fn assert_all_grads_finite(model: &dyn Module, loss: &Tensor, label: &str) -> Grads {
    let grads = loss.backward().unwrap();
    for (name, p) in model.named_parameters() {
        if let Some(g) = grads.get(&p) {
            assert!(to_cpu_f32(g).iter().all(|v| v.is_finite()), "{label}: non-finite grad on `{name}`");
        }
    }
    grads
}

#[track_caller]
pub fn assert_grad_prefixes_nonzero(model: &dyn Module, grads: &Grads, prefixes: &[&str], label: &str) {
    let named = model.named_parameters();
    for &prefix in prefixes {
        let mut hit = 0usize;
        for (name, p) in &named {
            if name.starts_with(prefix)
                && let Some(g) = grads.get(p)
            {
                let vals = to_cpu_f32(g);
                assert!(vals.iter().all(|v| v.is_finite()), "{label}: non-finite grad on `{name}`");
                if vals.iter().any(|&v| v.abs() > 0.0) {
                    hit += 1;
                }
            }
        }
        assert!(hit > 0, "{label}: expected non-zero gradients under prefix `{prefix}`");
    }
}

#[track_caller]
pub fn assert_param_grads_nonzero(model: &dyn Module, grads: &Grads, names: &[&str], min_abs: f32) {
    let named = model.named_parameters();
    for &key in names {
        let (_, p) = named.iter().find(|(n, _)| n == key).unwrap_or_else(|| panic!("missing param `{key}`"));
        assert_grad_nonzero(grads, p, min_abs, key);
    }
}

pub fn clip_and_sort_dets(dets: Vec<Detection>, w: f32, h: f32, max_det: Option<usize>) -> Vec<Detection> {
    let mut out: Vec<Detection> = dets
        .into_iter()
        .filter_map(|d| {
            let c = d.bbox.clip(w, h);
            (c.x2 > c.x1 && c.y2 > c.y1).then_some(Detection { bbox: c, ..d })
        })
        .collect();
    out.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
            .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
            .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
    });
    if let Some(m) = max_det {
        out.truncate(m);
    }
    out
}

#[track_caller]
pub fn assert_only_matching_params_changed(
    before: &[(String, Vec<u32>)],
    after: &[(String, Vec<u32>)],
    allowed: impl Fn(&str) -> bool,
    label: &str,
) -> usize {
    assert_eq!(before.len(), after.len(), "{label}: param count mismatch");
    let mut changed = 0usize;
    for ((nb, bb), (na, ba)) in before.iter().zip(after) {
        assert_eq!(nb, na, "{label}: param name mismatch");
        if allowed(nb) {
            if bb != ba {
                changed += 1;
            }
        } else {
            assert_eq!(bb, ba, "{label}: non-target param `{nb}` changed");
        }
    }
    changed
}

pub fn sq_mean_sum(tensors: &[&Tensor]) -> Tensor {
    tensors
        .iter()
        .map(|t| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
        .reduce(|acc, x| acc.add(&x).unwrap())
        .expect("non-empty tensor slice")
}

/// Compare every detection in order, including the exact score and coordinate bits.
#[track_caller]
pub fn assert_detections_bits_eq(a: &[Detection], b: &[Detection], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: detection count mismatch ({} vs {})", a.len(), b.len());
    for (i, (da, db)) in a.iter().zip(b).enumerate() {
        assert_eq!(da.class, db.class, "{label}[{i}]: class mismatch");
        assert_eq!(da.score.to_bits(), db.score.to_bits(), "{label}[{i}]: score mismatch");
        assert_eq!(da.bbox.x1.to_bits(), db.bbox.x1.to_bits(), "{label}[{i}]: x1 mismatch");
        assert_eq!(da.bbox.y1.to_bits(), db.bbox.y1.to_bits(), "{label}[{i}]: y1 mismatch");
        assert_eq!(da.bbox.x2.to_bits(), db.bbox.x2.to_bits(), "{label}[{i}]: x2 mismatch");
        assert_eq!(da.bbox.y2.to_bits(), db.bbox.y2.to_bits(), "{label}[{i}]: y2 mismatch");
    }
}

#[track_caller]
pub fn assert_box_close(got: Xyxy, want: Xyxy, eps: f32, label: &str) {
    assert!(
        (got.x1 - want.x1).abs() <= eps
            && (got.y1 - want.y1).abs() <= eps
            && (got.x2 - want.x2).abs() <= eps
            && (got.y2 - want.y2).abs() <= eps,
        "{label}: got {got:?}, want {want:?} (eps={eps})"
    );
}

#[track_caller]
pub fn assert_dets_close(got: &[Detection], want: &[Detection], score_tol: f32, box_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: count mismatch ({} vs {})", got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.class, b.class, "{label}[{i}]: class mismatch");
        assert!((a.score - b.score).abs() <= score_tol, "{label}[{i}]: score {} vs {}", a.score, b.score);
        assert_box_close(a.bbox, b.bbox, box_tol, &format!("{label}[{i}]"));
    }
}

/// Compare both current detections and the anticipated next frame at the same tolerances.
#[track_caller]
pub fn assert_temporal_dets(
    got: &TemporalDetectOutput,
    want: &TemporalDetectOutput,
    score_tol: f32,
    box_tol: f32,
    label: &str,
) {
    assert_dets_close(&got.detections, &want.detections, score_tol, box_tol, label);
    assert_dets_close(
        &got.anticipated_detections,
        &want.anticipated_detections,
        score_tol,
        box_tol,
        &format!("{label} anticipated"),
    );
}

#[track_caller]
pub fn assert_dets_in_bounds(dets: &[Detection], img_w: u32, img_h: u32, label: &str) {
    let (fw, fh) = (img_w as f32, img_h as f32);
    for (i, d) in dets.iter().enumerate() {
        assert!(d.score.is_finite() && (0.0..=1.0).contains(&d.score), "{label}[{i}]: bad score {}", d.score);
        let b = d.bbox;
        assert!(
            b.x1.is_finite()
                && b.y1.is_finite()
                && b.x2.is_finite()
                && b.y2.is_finite()
                && b.x1 >= 0.0
                && b.y1 >= 0.0
                && b.x2 <= fw
                && b.y2 <= fh
                && b.x2 > b.x1
                && b.y2 > b.y1,
            "{label}[{i}]: out-of-bounds/degenerate bbox {b:?} for {img_w}x{img_h}"
        );
    }
}

pub fn snapshot_param_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    let _ng = no_grad();
    m.named_parameters()
        .into_iter()
        .map(|(n, p)| (n, to_cpu_f32(&p).into_iter().map(f32::to_bits).collect()))
        .collect()
}

pub fn snapshot_tensor_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    let _ng = no_grad();
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, to_cpu_f32(&nt.tensor).into_iter().map(f32::to_bits).collect()))
        .collect()
}

#[track_caller]
pub fn assert_named_bits_eq(a: &[(String, Vec<u32>)], b: &[(String, Vec<u32>)], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: tensor count mismatch");
    for ((na, va), (nb, vb)) in a.iter().zip(b) {
        assert_eq!(na, nb, "{label}: tensor name mismatch");
        assert_eq!(va, vb, "{label}: tensor `{na}` is not bit-identical");
    }
}

#[track_caller]
pub fn max_param_diff_prefix(
    before: &[(String, Vec<u32>)],
    after: &[(String, Vec<u32>)],
    prefix: &str,
) -> f32 {
    assert_eq!(before.len(), after.len(), "param count mismatch for prefix `{prefix}`");
    let mut max_d = 0.0f32;
    let mut matched = 0usize;
    for ((na, va), (nb, vb)) in before.iter().zip(after) {
        assert_eq!(na, nb);
        if na.starts_with(prefix) {
            assert_eq!(va.len(), vb.len(), "param `{na}` len mismatch");
            matched += 1;
            for (&ba, &bb) in va.iter().zip(vb) {
                max_d = max_or_nan(max_d, (f32::from_bits(ba) - f32::from_bits(bb)).abs());
            }
        }
    }
    assert!(matched > 0, "expected at least one tensor with prefix `{prefix}`");
    max_d
}

pub fn tensor_bits_map(m: &dyn Module) -> BTreeMap<String, Vec<u32>> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, to_cpu_f32(&nt.tensor).into_iter().map(f32::to_bits).collect()))
        .collect()
}

pub fn tensor_f32(m: &dyn Module, name: &str) -> Vec<f32> {
    to_cpu_f32(
        &m.named_tensors()
            .into_iter()
            .find(|nt| nt.name == name)
            .unwrap_or_else(|| panic!("missing tensor `{name}`"))
            .tensor,
    )
}

pub fn find_param(m: &dyn Module, name: &str) -> Tensor {
    m.named_parameters()
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("missing param `{name}`"))
        .1
}

#[track_caller]
pub fn assert_models_bit_identical(a: &FoloOmniModel, b: &FoloOmniModel, label: &str) {
    let (ta, tb) = (a.named_tensors(), b.named_tensors());
    assert_eq!(ta.len(), tb.len(), "{label}: tensor count mismatch");
    for (na, nb) in ta.iter().zip(&tb) {
        assert_eq!(na.name, nb.name, "{label}: tensor name mismatch");
        assert_bits_eq(&na.tensor, &nb.tensor, &format!("{label}/{}", na.name));
    }
}

#[track_caller]
pub fn models_differ(a: &FoloOmniModel, b: &FoloOmniModel) -> bool {
    let (ta, tb) = (a.named_tensors(), b.named_tensors());
    assert_eq!(ta.len(), tb.len(), "models_differ: tensor count mismatch");
    for (na, nb) in ta.iter().zip(&tb) {
        assert_eq!(na.name, nb.name, "models_differ: tensor name mismatch");
        assert_eq!(na.tensor.dims(), nb.tensor.dims(), "models_differ: `{}` shape mismatch", na.name);
    }
    ta.iter().zip(&tb).any(|(na, nb)| {
        to_cpu_f32(&na.tensor).iter().zip(to_cpu_f32(&nb.tensor)).any(|(x, y)| x.to_bits() != y.to_bits())
    })
}

/// Assert default-serialized JSON omits `omitted_keys` and round-trips to `val`.
#[track_caller]
pub fn assert_json_omits_and_roundtrips<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(
    val: &T,
    omitted_keys: &[&str],
) -> String {
    let json = serde_json::to_string(val).unwrap();
    for &key in omitted_keys {
        assert!(!json.contains(key), "default JSON must omit `{key}`: {json}");
    }
    let parsed: T = serde_json::from_str(&json).unwrap();
    assert_eq!(&parsed, val);
    json
}

/// Central finite-difference check on sampled elements of each tensor in `params`.
#[track_caller]
pub fn check_param_grads(params: &[Tensor], loss_fn: impl Fn() -> Tensor, eps: f32, atol: f32, rtol: f32) {
    let grads = loss_fn().backward().unwrap();
    for (p_idx, p) in params.iter().enumerate() {
        let g = grads.get(p).expect("param grad").to_vec::<f32>().unwrap();
        let orig = p.to_vec::<f32>().unwrap();
        for elem in (0..orig.len()).step_by((orig.len() / 4).max(1)) {
            let eval = |delta: f32| {
                let mut v = orig.clone();
                v[elem] += delta;
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(v, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
            {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(orig.clone(), p.dims()).unwrap()).unwrap();
            }
            assert!(
                (g[elem] - num).abs() <= atol + rtol * g[elem].abs().max(num.abs()),
                "param[{p_idx}][{elem}]: ana={} num={num}",
                g[elem]
            );
        }
    }
}
