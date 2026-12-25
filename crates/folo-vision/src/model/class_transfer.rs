//! Opt-in semantic class-name partial row transfer for cross-dataset `--weights` fine-tuning.
//!
//! When transferring a detector trained on one class list (e.g. Objects365's 365 classes) onto
//! another class list (e.g. COCO's 80 classes or a custom subset), standard partial loading skips
//! the final classification output tensors because their class dimension or class list differs.
//! This module matches destination class names against source class names using deterministic
//! normalization plus a small curated table of exact 1-to-1 spelling/synonym variants, then
//! copies only the matched rows into recognized classification output tensors while leaving
//! unmatched rows at their fresh initialization (including focal/BCE bias priors).

use std::collections::HashMap;

use folo_core::{CpuStorage, DType, Tensor, no_grad};
use folo_nn::Result;
use folo_nn::io::safetensors::FileDType;
use folo_nn::io::{ModelFile, Namespace, Source, is_class_output};

/// Summary of semantic class-name partial row transfer on classification output tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassTransferReport {
    /// Number of destination classes matched by name against the source checkpoint.
    pub matched_classes: usize,
    /// Total number of classes in the destination model.
    pub target_classes: usize,
    /// Number of classification output tensors that had matched rows copied.
    pub tensors_sliced: usize,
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

/// True when `dims` is a recognized class-output tensor shape (`[nc]` or `[nc, C, 1, 1]`).
fn is_valid_class_output_shape(dims: &[usize], nc: usize) -> bool {
    matches!(dims, [n] | [n, _, 1, 1] if *n == nc)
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

/// Snapshot the fresh host buffers of every recognized class-output tensor in `state`.
///
/// Used before partial loading when `src_classes.len() == dst_classes.len()` with differing class
/// names/order so unmatched destination rows are guaranteed to keep their fresh initialization.
pub(crate) fn snapshot_class_outputs(state: &[(String, Tensor)]) -> Result<HashMap<String, CpuStorage>> {
    let mut snap = HashMap::new();
    for (name, tensor) in state {
        if is_class_output(name) {
            snap.insert(name.clone(), tensor.to_cpu_storage()?);
        }
    }
    Ok(snap)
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
            let restored = cpu_storage_to_tensor(buf.clone(), dst.shape())?.to_device(dst.device())?;
            dst.copy_from(&restored)?;
        }
    }
    Ok(())
}

/// Copy matched class rows from `file` (from `source`: `Source::Ema` or `Source::Model`) into
/// recognized classification output tensors of `state`, preserving fresh initialization on all
/// unmatched destination rows.
///
/// When `src_classes == dst_classes`, returns immediately without re-copying because standard
/// partial loading already transferred the full class output tensors.
pub(crate) fn apply_class_row_transfer(
    state: &[(String, Tensor)],
    dst_classes: &[String],
    has_o2o: bool,
    file: &ModelFile,
    source: Source,
    fresh_snapshot: Option<&HashMap<String, CpuStorage>>,
) -> Result<ClassTransferReport> {
    let src_classes = &file.metadata().classes;
    let (src_nc, dst_nc) = (src_classes.len(), dst_classes.len());
    if src_nc == 0 || dst_nc == 0 {
        return Ok(ClassTransferReport { matched_classes: 0, target_classes: dst_nc, tensors_sliced: 0 });
    }
    if src_classes == dst_classes {
        return Ok(ClassTransferReport {
            matched_classes: dst_nc,
            target_classes: dst_nc,
            tensors_sliced: 0,
        });
    }

    let pairs = match_class_indices(src_classes, dst_classes);
    if pairs.is_empty() {
        if let Some(fresh) = fresh_snapshot {
            restore_class_outputs(state, fresh)?;
        }
        return Ok(ClassTransferReport { matched_classes: 0, target_classes: dst_nc, tensors_sliced: 0 });
    }

    let file_has_o2o = match source {
        Source::Ema => file.names(Namespace::Ema).iter().any(|n| n.starts_with("ema.head.o2o.")),
        Source::Model => file.names(Namespace::Model).iter().any(|n| n.starts_with("head.o2o.")),
    };
    let resolve_file_key = |model_name: &str| -> Option<String> {
        let with_ns = |n: &str| match source {
            Source::Ema => format!("ema.{n}"),
            Source::Model => n.to_string(),
        };
        let direct = with_ns(model_name);
        if file.info(&direct).is_some() {
            return Some(direct);
        }
        if has_o2o && !file_has_o2o {
            let fallback = o2o_fallback_o2m_name(model_name)?;
            let key = with_ns(&fallback);
            if file.info(&key).is_some() {
                return Some(key);
            }
        }
        None
    };

    let _g = no_grad();
    let mut tensors_sliced = 0usize;
    for (name, dst) in state {
        if !is_class_output(name) {
            continue;
        }
        let dst_dims = dst.dims();
        if !is_valid_class_output_shape(dst_dims, dst_nc) {
            continue;
        }
        let dst_dtype = dst.dtype();
        if !matches!(dst_dtype, DType::F32 | DType::F16) {
            continue;
        }
        let Some(src_key) = resolve_file_key(name) else {
            if let Some(buf) = fresh_snapshot.and_then(|s| s.get(name)) {
                let restored = cpu_storage_to_tensor(buf.clone(), dst.shape())?.to_device(dst.device())?;
                dst.copy_from(&restored)?;
            }
            continue;
        };
        let Some(src_info) = file.info(&src_key) else { continue };
        let dtype_ok = src_info.dtype.to_core() == Some(dst_dtype)
            || (src_info.dtype == FileDType::F16 && dst_dtype == DType::F32);
        if !dtype_ok
            || !is_valid_class_output_shape(&src_info.shape, src_nc)
            || src_info.shape[1..] != dst_dims[1..]
        {
            if let Some(buf) = fresh_snapshot.and_then(|s| s.get(name)) {
                let restored = cpu_storage_to_tensor(buf.clone(), dst.shape())?.to_device(dst.device())?;
                dst.copy_from(&restored)?;
            }
            continue;
        }

        let src_tensor = file.tensor(&src_key)?;
        let src_cast =
            if src_tensor.dtype() == dst_dtype { src_tensor } else { src_tensor.to_dtype(dst_dtype)? };
        let src_buf = src_cast.to_cpu_storage()?;
        let mut dst_buf = match fresh_snapshot.and_then(|s| s.get(name)) {
            Some(buf) => buf.clone(),
            None => dst.to_cpu_storage()?,
        };
        let row_len: usize = dst_dims[1..].iter().product();
        copy_matched_rows(&mut dst_buf, &src_buf, row_len, &pairs);
        let merged = cpu_storage_to_tensor(dst_buf, dst.shape())?.to_device(dst.device())?;
        dst.copy_from(&merged)?;
        tensors_sliced += 1;
    }

    Ok(ClassTransferReport { matched_classes: pairs.len(), target_classes: dst_nc, tensors_sliced })
}

fn copy_matched_rows(dst: &mut CpuStorage, src: &CpuStorage, row_len: usize, pairs: &[(usize, usize)]) {
    match (dst, src) {
        (CpuStorage::F32(d), CpuStorage::F32(s)) => {
            for &(di, si) in pairs {
                d[di * row_len..(di + 1) * row_len].copy_from_slice(&s[si * row_len..(si + 1) * row_len]);
            }
        }
        (CpuStorage::F16(d), CpuStorage::F16(s)) => {
            for &(di, si) in pairs {
                d[di * row_len..(di + 1) * row_len].copy_from_slice(&s[si * row_len..(si + 1) * row_len]);
            }
        }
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

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&x| x.to_string()).collect()
    }

    #[test]
    fn normalize_collapses_case_spaces_underscores_and_hyphens() {
        assert_eq!(normalize_class_name("Hot_Dog"), "hot dog");
        assert_eq!(normalize_class_name("hot-dog"), "hot dog");
        assert_eq!(normalize_class_name("  Hot  __--  Dog  "), "hot dog");
        assert_eq!(normalize_class_name("_Potted_Plant-"), "potted plant");
        assert_eq!(normalize_class_name("Moniter/TV"), "moniter/tv");
        assert_eq!(normalize_class_name("   ---___  "), "");
    }

    #[test]
    fn canonical_synonyms_cover_objects365_and_voc_without_lossy_merges() {
        let cases = [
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
        ];
        for (a, b) in cases {
            assert_eq!(
                canonical_class_name(&normalize_class_name(a)),
                canonical_class_name(&normalize_class_name(b)),
                "expected `{a}` <-> `{b}` to share canonical name"
            );
        }
        // Lossy / non-equivalent names must NEVER collide.
        for (a, b) in [
            ("sports ball", "baseball"),
            ("sports ball", "basketball"),
            ("truck", "pickup truck"),
            ("cup", "mug"),
            ("chair", "stool"),
            ("person", "man"),
            ("bird", "pigeon"),
        ] {
            assert_ne!(
                canonical_class_name(&normalize_class_name(a)),
                canonical_class_name(&normalize_class_name(b)),
                "must NOT merge `{a}` with `{b}`"
            );
        }
    }

    #[test]
    fn match_precedence_duplicates_and_empty_names() {
        // Exact normalized match wins over earlier alias in source.
        let src = s(&["Sofa", "Couch", "Dinning Table", "Moniter/TV", "Hair Dryer", "baseball"]);
        let dst = s(&["couch", "dining table", "tv", "hair drier", "sports ball", "sofa"]);
        assert_eq!(match_class_indices(&src, &dst), vec![(0, 1), (1, 2), (2, 3), (3, 4), (5, 0)]);

        // Duplicate source entries tie-break deterministically to the lowest source index.
        let dup_src = s(&["Hot_Dog", "hot-dog", "Monitor/TV", "Television"]);
        let dup_dst = s(&["Hot Dog", "TV", "  ", "---"]);
        assert_eq!(match_class_indices(&dup_src, &dup_dst), vec![(0, 0), (1, 2)]);

        // Empty source names never match empty destination names.
        assert!(match_class_indices(&s(&["", "  "]), &s(&["", "_"])).is_empty());
    }

    #[test]
    fn o2o_fallback_mapping_matches_v1_and_v2_only() {
        assert_eq!(
            o2o_fallback_o2m_name("head.o2o.cls.p3.out.weight").as_deref(),
            Some("head.cls.p3.out.weight")
        );
        assert_eq!(
            o2o_fallback_o2m_name("head.o2o.cls.p5.out.bias").as_deref(),
            Some("head.cls.p5.out.bias")
        );
        assert_eq!(
            o2o_fallback_o2m_name("head.o2o.p4.cls.out.weight").as_deref(),
            Some("head.cls.p4.out.weight")
        );
        assert_eq!(
            o2o_fallback_o2m_name("head.o2o.p3.cls.out.bias").as_deref(),
            Some("head.cls.p3.out.bias")
        );
        assert_eq!(o2o_fallback_o2m_name("head.o2o.p3.suppress.alpha_raw"), None);
        assert_eq!(o2o_fallback_o2m_name("head.cls.p3.out.weight"), None);
        assert_eq!(o2o_fallback_o2m_name("head.fdr.cls_delta.weight"), None);
    }
}
