//! Opt-in semantic class-name partial row transfer for cross-dataset `--weights` fine-tuning.
//!
//! When transferring a detector trained on one class list (e.g. Objects365's 365 classes) onto
//! another class list (e.g. COCO's 80 classes or a custom subset), standard partial loading skips
//! the final classification output tensors because their class dimension or class list differs.
//! This module matches destination class names against source class names using deterministic
//! normalization plus a small curated table of exact 1-to-1 spelling/synonym variants, then
//! copies only the matched rows into recognized classification output tensors while leaving
//! unmatched rows at their fresh initialization (including focal/BCE bias priors).

use std::collections::{HashMap, HashSet};

use folo_core::{CpuStorage, DType, Tensor, no_grad};
use folo_nn::Result;
use folo_nn::io::safetensors::FileDType;
use folo_nn::io::{LoadReport, ModelFile, SkipReason, Skipped, Source, is_class_output};

/// Summary of semantic class-name partial row transfer on classification output tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassTransferReport {
    /// Number of destination classes matched by name against the source checkpoint.
    pub matched_classes: usize,
    /// Total number of classes in the destination model.
    pub target_classes: usize,
    /// Number of classification output tensors that had matched rows copied.
    pub tensors_sliced: usize,
    /// Number of tensors of the source that those rows came from. It is smaller than `tensors_sliced` when an O2O head
    /// takes the rows of the O2M head too.
    pub sources_sliced: usize,
    /// Number of classification output tensors that are in both models but stayed fresh although classes matched:
    /// their rows have another width or type in the source, or the weight a bias belongs to was not copied from the
    /// same head.
    pub tensors_incompatible: usize,
}

/// Normalize a class name for matching: lowercase, trim, and collapse any run of whitespace,
/// underscores (`_`), or hyphens (`-`) into a single ASCII space.
pub fn normalize_class_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut pending_space = false;
    for ch in name.trim().chars() {
        if ch.is_whitespace() || ch == '_' || ch == '-' {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Map a normalized class name (output of [`normalize_class_name`]) to its canonical synonym key.
///
/// Only unambiguous 1-to-1 spelling and synonym variants (Objects365 v2 ↔ COCO-80 / VOC) are
/// mapped; lossy category merges are never performed.
pub fn canonical_class_name(normalized: &str) -> &str {
    match normalized {
        "dinning table" | "diningtable" => "dining table",
        "moniter/tv" | "monitor/tv" | "television" | "tvmonitor" => "tv",
        "hair dryer" => "hair drier",
        "sofa" => "couch",
        "pottedplant" => "potted plant",
        "aeroplane" => "airplane",
        "motorbike" => "motorcycle",
        "cellphone" | "mobile phone" => "cell phone",
        "wineglass" => "wine glass",
        "hand bag" | "handbag/satchel" => "handbag",
        "back pack" => "backpack",
        "hotdog" => "hot dog",
        "doughnut" => "donut",
        "fridge" => "refrigerator",
        "ski" | "skiboard" => "skis",
        "bowl/basin" => "bowl",
        "orange/tangerine" => "orange",
        other => other,
    }
}

/// Match destination class indices against source class indices by class name.
///
/// Returns deterministic `(dst_idx, src_idx)` pairs in ascending `dst_idx` order:
/// 1. Exact normalized match (`normalize_class_name(src) == normalize_class_name(dst)`).
/// 2. Only when no exact normalized match exists for `dst_idx`, canonical alias match
///    (`canonical_class_name(norm(src)) == canonical_class_name(norm(dst))`).
/// 3. If multiple source entries share the same key, the lowest source index wins.
///
/// Empty normalized names never match.
pub fn match_class_indices(src_classes: &[String], dst_classes: &[String]) -> Vec<(usize, usize)> {
    let mut exact_src: HashMap<String, usize> = HashMap::with_capacity(src_classes.len());
    let mut canon_src: HashMap<String, usize> = HashMap::with_capacity(src_classes.len());
    for (src_idx, name) in src_classes.iter().enumerate() {
        let norm = normalize_class_name(name);
        if norm.is_empty() {
            continue;
        }
        let canon = canonical_class_name(&norm).to_string();
        exact_src.entry(norm).or_insert(src_idx);
        canon_src.entry(canon).or_insert(src_idx);
    }

    let mut pairs = Vec::new();
    for (dst_idx, name) in dst_classes.iter().enumerate() {
        let norm = normalize_class_name(name);
        if norm.is_empty() {
            continue;
        }
        if let Some(&src_idx) = exact_src.get(&norm) {
            pairs.push((dst_idx, src_idx));
        } else if let Some(&src_idx) = canon_src.get(canonical_class_name(&norm)) {
            pairs.push((dst_idx, src_idx));
        }
    }
    pairs
}

/// True when `dims` is a recognized class-output tensor shape (`[nc]`, `[nc, C]`, or `[nc, C, 1, 1]`).
fn is_valid_class_output_shape(dims: &[usize], nc: usize) -> bool {
    matches!(dims, [n] | [n, _] | [n, _, 1, 1] if *n == nc)
}

/// Map an `o2o` class-output destination tensor name back to its `o2m` source counterpart when
/// transferring an `o2m` checkpoint into an `o2o` model.
fn o2o_fallback_o2m_name(dst_name: &str) -> Option<String> {
    if let Some(rest) = dst_name.strip_prefix("head.o2o.cls.") {
        return Some(format!("head.cls.{rest}"));
    }
    if let Some(rest) = dst_name.strip_prefix("head.o2o.")
        && let Some((level, tail)) = rest.split_once(".cls.")
    {
        return Some(format!("head.cls.{level}.{tail}"));
    }
    None
}

/// The weight a class-output bias belongs to. Each class is one row of both, so neither is useful without the other.
/// `None` for tensors that stand alone, such as `head.o2o.*.suppress.alpha_raw`.
fn weight_of_bias(name: &str) -> Option<String> {
    Some(format!("{}.weight", name.strip_suffix(".bias")?))
}

/// Snapshot the fresh host buffers of every recognized class-output tensor in `state`.
///
/// Used before partial loading when `src_classes.len() == dst_classes.len()`, so that unmatched destination rows and
/// biases without their weight can go back to their fresh initialization.
pub(crate) fn snapshot_class_outputs(state: &[(String, Tensor)]) -> Result<HashMap<String, CpuStorage>> {
    let mut snap = HashMap::new();
    for (name, tensor) in state {
        if is_class_output(name) {
            snap.insert(name.clone(), tensor.to_cpu_storage()?);
        }
    }
    Ok(snap)
}

fn restore_one(dst: &Tensor, buf: CpuStorage) -> Result<()> {
    let restored = cpu_storage_to_tensor(buf, dst.shape())?.to_device(dst.device())?;
    dst.copy_from(&restored)?;
    Ok(())
}

/// Restore a saved fresh snapshot back onto `state` (used when `dst_nc == src_nc` with differing
/// class lists and zero matched classes).
pub(crate) fn restore_class_outputs(
    state: &[(String, Tensor)],
    fresh: &HashMap<String, CpuStorage>,
) -> Result<()> {
    let _g = no_grad();
    for (name, dst) in state {
        if let Some(buf) = fresh.get(name) {
            restore_one(dst, buf.clone())?;
        }
    }
    Ok(())
}

/// Copy matched class rows from `file` (from the namespace in `report`) into recognized classification output
/// tensors of `state`, preserving fresh initialization on all unmatched destination rows.
///
/// `o2o_from_o2m` says that the O2O head started from the O2M head of the file, which then has its class rows too.
///
/// A bias is copied only together with its weight, from the same head of the file: where that weight has another width or
/// is not in the file, both stay fresh. Class outputs that stand alone are copied on their own.
///
/// When `src_classes == dst_classes`, partial loading already copied every tensor that fits. Only a bias without its
/// weight goes back to `fresh_snapshot`, and `report` lists it as skipped.
pub(crate) fn apply_class_row_transfer(
    state: &[(String, Tensor)],
    dst_classes: &[String],
    o2o_from_o2m: bool,
    file: &ModelFile,
    report: &mut LoadReport,
    fresh_snapshot: Option<&HashMap<String, CpuStorage>>,
) -> Result<ClassTransferReport> {
    let (source, src_classes) = (report.source, &file.metadata().classes);
    let (src_nc, dst_nc) = (src_classes.len(), dst_classes.len());
    let mut done = ClassTransferReport { target_classes: dst_nc, ..Default::default() };
    if src_nc == 0 || dst_nc == 0 {
        return Ok(done);
    }
    // The file's tensor for a tensor of the model.
    let file_key = |model_name: &str| -> Option<String> {
        let key = |name: &str| {
            let key = match source {
                Source::Ema => format!("ema.{name}"),
                Source::Model => name.to_string(),
            };
            file.info(&key).is_some().then_some(key)
        };
        key(model_name).or_else(|| key(&o2o_fallback_o2m_name(model_name).filter(|_| o2o_from_o2m)?))
    };
    let weight_of = |name: &str| {
        let weight = weight_of_bias(name)?;
        state.iter().find(|(n, _)| *n == weight)
    };

    let _g = no_grad();
    if src_classes == dst_classes {
        done.matched_classes = dst_nc;
        let loaded: HashSet<&str> = report.loaded.iter().map(String::as_str).collect();
        let is_loaded = |name: &str| loaded.contains(name);
        let mut alone = HashSet::new();
        for (name, dst) in state.iter().filter(|(n, _)| is_class_output(n)) {
            if is_loaded(name)
                && weight_of(name).is_some_and(|(weight, _)| !is_loaded(weight))
                && let Some(buf) = fresh_snapshot.and_then(|s| s.get(name))
            {
                restore_one(dst, buf.clone())?;
                alone.insert(name.as_str());
            }
            let copied = is_loaded(name) && !alone.contains(name.as_str());
            done.tensors_incompatible += usize::from(!copied && file_key(name).is_some());
        }
        if !alone.is_empty() {
            report.loaded.retain(|n| !alone.contains(n.as_str()));
            let loaded: HashSet<&str> = report.loaded.iter().map(String::as_str).collect();
            let missing = state.iter().map(|(n, _)| n).filter(|n| !loaded.contains(n.as_str()));
            report.missing = missing.cloned().collect();
            // A bias that came from the O2M head is no tensor of the file under its own name, or one that was skipped.
            let was_loaded = |name: &str| {
                file_key(name).is_some_and(|key| key.ends_with(name))
                    && report.skipped.iter().all(|s| s.name != name)
            };
            let skip = |name: &str| Skipped { name: name.into(), reason: SkipReason::BiasWithoutWeight };
            let skipped: Vec<_> = alone.into_iter().filter(|n| was_loaded(n)).map(skip).collect();
            report.skipped.extend(skipped);
            report.skipped.sort_by(|a, b| a.name.cmp(&b.name));
        }
        return Ok(done);
    }

    let pairs = match_class_indices(src_classes, dst_classes);
    done.matched_classes = pairs.len();
    if pairs.is_empty() {
        if let Some(fresh) = fresh_snapshot {
            restore_class_outputs(state, fresh)?;
        }
        return Ok(done);
    }
    // Whether rows of the file's tensor `key` can be copied into `dst`.
    let rows_fit = |key: &str, dst: &Tensor| {
        file.info(key).is_some_and(|src| {
            (src.dtype.to_core() == Some(dst.dtype())
                || (src.dtype == FileDType::F16 && dst.dtype() == DType::F32))
                && is_valid_class_output_shape(&src.shape, src_nc)
                && src.shape[1..] == dst.dims()[1..]
        })
    };
    let mut used = HashSet::new();
    for (name, dst) in state {
        let (dst_dims, dst_dtype) = (dst.dims(), dst.dtype());
        if !is_class_output(name)
            || !is_valid_class_output_shape(dst_dims, dst_nc)
            || !matches!(dst_dtype, DType::F32 | DType::F16)
        {
            continue;
        }
        let fresh = fresh_snapshot.and_then(|s| s.get(name));
        // The weight says which head of the file a bias comes from.
        let src_key = match weight_of(name) {
            Some((n, weight)) => file_key(n)
                .filter(|key| rows_fit(key, weight))
                .and_then(|key| key.strip_suffix(".weight").map(|stem| format!("{stem}.bias"))),
            None => file_key(name),
        };
        let Some(src_key) = src_key.filter(|key| rows_fit(key, dst)) else {
            if let Some(buf) = fresh {
                restore_one(dst, buf.clone())?;
            }
            done.tensors_incompatible += usize::from(file_key(name).is_some());
            continue;
        };
        let src_tensor = file.tensor(&src_key)?;
        let src_buf =
            (if src_tensor.dtype() == dst_dtype { src_tensor } else { src_tensor.to_dtype(dst_dtype)? })
                .to_cpu_storage()?;
        let mut dst_buf = match fresh {
            Some(buf) => buf.clone(),
            None => dst.to_cpu_storage()?,
        };
        copy_matched_rows(&mut dst_buf, &src_buf, dst_dims[1..].iter().product(), &pairs);
        restore_one(dst, dst_buf)?;
        done.tensors_sliced += 1;
        used.insert(src_key);
    }
    done.sources_sliced = used.len();
    Ok(done)
}

fn copy_rows<T: Copy>(d: &mut [T], s: &[T], row_len: usize, pairs: &[(usize, usize)]) {
    for &(di, si) in pairs {
        d[di * row_len..(di + 1) * row_len].copy_from_slice(&s[si * row_len..(si + 1) * row_len]);
    }
}

fn copy_matched_rows(dst: &mut CpuStorage, src: &CpuStorage, row_len: usize, pairs: &[(usize, usize)]) {
    match (dst, src) {
        (CpuStorage::F32(d), CpuStorage::F32(s)) => copy_rows(d, s, row_len, pairs),
        (CpuStorage::F16(d), CpuStorage::F16(s)) => copy_rows(d, s, row_len, pairs),
        _ => unreachable!("apply_class_row_transfer checked F32/F16 dtype match"),
    }
}

fn cpu_storage_to_tensor(buf: CpuStorage, shape: &folo_core::Shape) -> Result<Tensor> {
    Ok(match buf {
        CpuStorage::F32(v) => Tensor::from_vec(v, shape.clone())?,
        CpuStorage::F16(v) => Tensor::from_vec(v, shape.clone())?,
        CpuStorage::U8(v) => Tensor::from_vec(v, shape.clone())?,
        CpuStorage::U32(v) => Tensor::from_vec(v, shape.clone())?,
        CpuStorage::I64(v) => Tensor::from_vec(v, shape.clone())?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FoloModel;
    use folo_nn::io::ModelConfig;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&x| x.to_string()).collect()
    }

    #[test]
    fn normalize_collapses_case_spaces_underscores_and_hyphens() {
        for (raw, want) in [
            ("Hot_Dog", "hot dog"),
            ("hot-dog", "hot dog"),
            ("  Hot  __--  Dog  ", "hot dog"),
            ("_Potted_Plant-", "potted plant"),
            ("Moniter/TV", "moniter/tv"),
            ("   ---___  ", ""),
        ] {
            assert_eq!(normalize_class_name(raw), want, "{raw}");
        }
    }

    #[test]
    fn canonical_synonyms_cover_objects365_and_voc_without_lossy_merges() {
        let canon = |name: &str| canonical_class_name(&normalize_class_name(name)).to_string();
        for (a, b) in [
            ("Dinning Table", "dining table"),
            ("diningtable", "dining table"),
            ("Moniter/TV", "tv"),
            ("Monitor/TV", "tv"),
            ("Television", "tv"),
            ("tvmonitor", "tv"),
            ("Hair Dryer", "hair drier"),
            ("Sofa", "couch"),
            ("pottedplant", "potted plant"),
            ("Aeroplane", "airplane"),
            ("Motorbike", "motorcycle"),
            ("Cellphone", "cell phone"),
            ("Mobile_Phone", "cell phone"),
            ("Wineglass", "wine glass"),
            ("Hand Bag", "handbag"),
            ("Handbag/Satchel", "handbag"),
            ("Back_Pack", "backpack"),
            ("Hotdog", "hot dog"),
            ("Doughnut", "donut"),
            ("Fridge", "refrigerator"),
            ("Ski", "skis"),
            ("Skiboard", "skis"),
            ("Bowl/Basin", "bowl"),
            ("Orange/Tangerine", "orange"),
        ] {
            assert_eq!(canon(a), canon(b), "`{a}` <-> `{b}`");
        }
        for (a, b) in [
            ("sports ball", "baseball"),
            ("sports ball", "basketball"),
            ("truck", "pickup truck"),
            ("cup", "mug"),
            ("chair", "stool"),
            ("person", "man"),
            ("bird", "pigeon"),
        ] {
            assert_ne!(canon(a), canon(b), "must NOT merge `{a}` with `{b}`");
        }
    }

    #[test]
    fn match_precedence_duplicates_and_empty_names() {
        let src = s(&["Sofa", "Couch", "Dinning Table", "Moniter/TV", "Hair Dryer", "baseball"]);
        let dst = s(&["couch", "dining table", "tv", "hair drier", "sports ball", "sofa"]);
        assert_eq!(match_class_indices(&src, &dst), vec![(0, 1), (1, 2), (2, 3), (3, 4), (5, 0)]);
        let dup_src = s(&["Hot_Dog", "hot-dog", "Monitor/TV", "Television"]);
        let dup_dst = s(&["Hot Dog", "TV", "  ", "---"]);
        assert_eq!(match_class_indices(&dup_src, &dup_dst), vec![(0, 0), (1, 2)]);
        assert!(match_class_indices(&s(&["", "  "]), &s(&["", "_"])).is_empty());
    }

    #[test]
    fn a_class_output_without_a_weight_is_copied_on_its_own() -> Result<()> {
        let dir = folo_test_support::TestDir::new("standalone-class-output");
        let mut src = FoloModel::new(ModelConfig::new("n", 3)?)?;
        src.set_classes(s(&["cat", "dog", "bird"]))?;
        let bias = "head.cls.p3.out.bias";
        let of_src = src.state().into_iter().find(|(n, _)| n == bias).unwrap().1;
        folo_nn::init::copy_(&of_src, &Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3])?)?;
        let path = dir.join("src.folo");
        src.save(&path)?;
        let (file, classes) = (ModelFile::open(&path)?, s(&["bird", "new"]));
        // The same bias next to a weight that does not fit, and alone.
        let weight = ("head.cls.p3.out.weight".to_string(), Tensor::zeros([2, 48, 1, 1]));
        for (rest, want, counts) in [(vec![weight], [0.0f32, 0.0], [0, 2]), (vec![], [3.0, 0.0], [1, 0])] {
            let mut state = vec![(bias.to_string(), Tensor::zeros([2]))];
            state.extend(rest);
            let mut report =
                LoadReport { source: Source::Model, loaded: vec![], skipped: vec![], missing: vec![] };
            let done = apply_class_row_transfer(&state, &classes, false, &file, &mut report, None)?;
            assert_eq!(state[0].1.to_vec::<f32>()?, want);
            assert_eq!([done.matched_classes, done.target_classes], [1, 2]);
            assert_eq!([done.tensors_sliced, done.tensors_incompatible], counts);
        }
        Ok(())
    }

    #[test]
    fn o2o_fallback_mapping_matches_v1_and_v2_only() {
        for (name, want) in [
            ("head.o2o.cls.p3.out.weight", Some("head.cls.p3.out.weight")),
            ("head.o2o.cls.p5.out.bias", Some("head.cls.p5.out.bias")),
            ("head.o2o.p4.cls.out.weight", Some("head.cls.p4.out.weight")),
            ("head.o2o.p3.cls.out.bias", Some("head.cls.p3.out.bias")),
            ("head.o2o.p3.suppress.alpha_raw", None),
            ("head.cls.p3.out.weight", None),
            ("head.fdr.cls_delta.weight", None),
        ] {
            assert_eq!(o2o_fallback_o2m_name(name).as_deref(), want, "{name}");
        }
    }
}
