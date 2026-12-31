//! What a prediction request may ask for besides thresholds: classes, how many of them, and the form of masks.

use folo_api::{ClassRef, MaskFormat};

use super::PredictTask;
use crate::error::{Error, Result};
use crate::store::{InferenceSpec, NmsKind, PredictInput};

/// Default of [`OutputOptions::top_k`].
pub const DEFAULT_TOP_K: u32 = 5;
/// Default of [`OutputOptions::mask_size`].
pub const DEFAULT_MASK_SIZE: u32 = 2048;
/// Smallest [`OutputOptions::mask_size`].
pub const MIN_MASK_SIZE: u32 = 32;
/// Largest [`OutputOptions::mask_size`].
pub const MAX_MASK_SIZE: u32 = 8192;

/// Classes named in an error message.
const SHOWN_CLASSES: usize = 20;

/// What `POST /api/predict` keeps and returns of what the model finds. `None` stands for the default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputOptions {
    /// Keep only these classes. Others are dropped before NMS and before `max_det` counts.
    pub classes: Option<Vec<ClassRef>>,
    /// Let boxes of different classes suppress each other (default `false`).
    pub agnostic_nms: Option<bool>,
    /// Classification: classes returned, at least 1 (default [`DEFAULT_TOP_K`]).
    pub top_k: Option<u32>,
    /// Segmentation: how masks are returned (default [`MaskFormat::Rle`]).
    pub mask_format: Option<MaskFormat>,
    /// Segmentation: longest side of the grid that masks are drawn on, [`MIN_MASK_SIZE`] to [`MAX_MASK_SIZE`] (default
    /// [`DEFAULT_MASK_SIZE`]). Images up to that size get masks with one cell per pixel, larger ones coarser masks.
    pub mask_size: Option<u32>,
    /// Segmentation: a pixel belongs to the object when its probability is above this, in `0..=1` (default 0.5).
    pub mask_threshold: Option<f32>,
}

impl OutputOptions {
    /// Whether nothing is asked for that a server without [`FEATURE_TASK_PREDICT`](crate::store::FEATURE_TASK_PREDICT)
    /// would ignore.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Checks everything that does not depend on the model.
    pub fn check(&self) -> Result<()> {
        if self.classes.as_ref().is_some_and(Vec::is_empty) {
            return Err(bad("classes", "must name at least one class (leave it out to keep every class)"));
        }
        if self.top_k == Some(0) {
            return Err(bad("top_k", "must be at least 1"));
        }
        if let Some(size) = self.mask_size.filter(|s| !(MIN_MASK_SIZE..=MAX_MASK_SIZE).contains(s)) {
            return Err(bad(
                "mask_size",
                format!("must be in {MIN_MASK_SIZE}..={MAX_MASK_SIZE}, got {size}"),
            ));
        }
        if let Some(t) = self.mask_threshold.filter(|t| !(0.0..=1.0).contains(t)) {
            return Err(bad("mask_threshold", format!("must be in 0..=1, got {t}")));
        }
        Ok(())
    }

    /// The ids of [`OutputOptions::classes`] in a model with the classes `names`, sorted.
    pub(crate) fn class_ids(&self, names: &[String]) -> Result<Option<Vec<u32>>> {
        let Some(wanted) = &self.classes else { return Ok(None) };
        let mut ids = wanted.iter().map(|c| class_id(c, names)).collect::<Result<Vec<_>>>()?;
        ids.sort_unstable();
        ids.dedup();
        Ok(Some(ids))
    }
}

fn bad(field: &str, why: impl std::fmt::Display) -> Error {
    Error::invalid_body(format!("field `{field}`: {why}"))
}

/// Reads the `classes` of a form field: a JSON array, or names and ids separated by commas.
pub fn parse_classes(text: &str) -> Result<Vec<ClassRef>> {
    let text = text.trim();
    if text.starts_with('[') {
        return serde_json::from_str(text).map_err(|e| bad("classes", e));
    }
    Ok(text.split(',').map(|c| ClassRef::Name(c.trim().to_string())).collect())
}

/// The id of a class. A text that names no class can be an id too, as in `folo predict --classes`.
fn class_id(class: &ClassRef, names: &[String]) -> Result<u32> {
    let known = |id: u32| ((id as usize) < names.len()).then_some(id);
    let (name, id) = match class {
        ClassRef::Id(id) => (None, known(*id)),
        ClassRef::Name(text) => {
            let exact = names.iter().position(|n| n == text);
            let name = exact.or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(text)));
            (name.map(|i| i as u32), text.parse().ok().and_then(known))
        }
    };
    let shown = || match class {
        ClassRef::Id(id) => id.to_string(),
        ClassRef::Name(text) => format!("`{text}`"),
    };
    match (name, id) {
        (Some(name), Some(id)) if name != id => Err(bad(
            "classes",
            format!("{} is both the id of `{}` and the name of class {name}", shown(), names[id as usize]),
        )
        .hint(format!("send the id as a number in a JSON array: [{id}] or [{name}]"))),
        (Some(class), _) | (None, Some(class)) => Ok(class),
        (None, None) => {
            let more = if names.len() > SHOWN_CLASSES { ", …" } else { "" };
            let some: Vec<_> =
                names.iter().take(SHOWN_CLASSES).enumerate().map(|(i, n)| format!("{i} {n}")).collect();
            Err(bad("classes", format!("{} is not a class of this model", shown()))
                .hint(format!("its classes: {}{more}", some.join(", "))))
        }
    }
}

/// Refuses options that say nothing to a model of `task` (`None`: a detector), rather than ignoring them.
pub(super) fn check_for_task(
    task: Option<PredictTask>,
    input: &PredictInput,
    spec: &InferenceSpec,
) -> Result<()> {
    let detect = task.is_none();
    let boxes = task != Some(PredictTask::Classify);
    let segment = task == Some(PredictTask::Segment);
    let nms = match spec.nms_kind {
        None | Some(NmsKind::Standard) => boxes,
        Some(NmsKind::Diou) => boxes && task != Some(PredictTask::Obb),
        Some(_) => detect,
    };
    let out = &input.output;
    let given = [
        ("top_k", out.top_k.is_some(), !boxes),
        ("mask_format", out.mask_format.is_some(), segment),
        ("mask_size", out.mask_size.is_some(), segment),
        ("mask_threshold", out.mask_threshold.is_some(), segment),
        ("classes", out.classes.is_some(), boxes),
        ("agnostic_nms", out.agnostic_nms.is_some(), boxes),
        ("conf", spec.conf.is_some(), boxes),
        ("iou", spec.iou.is_some(), boxes),
        ("max_det", spec.max_det.is_some(), boxes),
        ("rect", spec.rect.is_some(), boxes),
        ("per_class_conf", input.per_class_conf.as_ref().is_some_and(|m| !m.is_empty()), boxes),
        ("conf_inclusive", input.conf_inclusive, boxes),
        ("nms_kind", spec.nms_kind.is_some(), nms),
        ("preset", spec.preset.is_some(), detect),
        ("tile", input.options.tile.is_some(), detect),
        ("tta", input.options.tta.is_some(), detect),
        ("fusion", spec.fusion.is_some(), detect),
        ("fusion_iou", spec.fusion_iou.is_some(), detect),
        ("score", spec.score.is_some(), detect),
        ("iou_alpha", spec.iou_alpha.is_some(), detect),
        ("refine_edges", spec.refine_edges.is_some(), detect),
    ];
    let Some((name, ..)) = given.into_iter().find(|(_, given, applies)| *given && !applies) else {
        return Ok(());
    };
    let kind = task.map_or("detection", PredictTask::as_str);
    let what = if name == "nms_kind" && boxes { "this rule does" } else { "does" };
    Err(bad(name, format!("{what} not apply to a {kind} model")).hint(format!("leave `{name}` out")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{PredictOptions, PredictSource, TtaConfig};

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|n| n.to_string()).collect()
    }

    fn ids(classes: Vec<ClassRef>, model: &[&str]) -> Result<Option<Vec<u32>>> {
        OutputOptions { classes: Some(classes), ..Default::default() }.class_ids(&names(model))
    }

    #[test]
    fn classes_are_found_by_id_and_name() {
        let model = ["person", "Car", "car", "traffic light"];
        let get = |text: &str| ids(parse_classes(text).unwrap(), &model);
        assert_eq!(get("car").unwrap(), Some(vec![2]), "the exact name wins");
        assert_eq!(get("CAR").unwrap(), Some(vec![1]));
        assert_eq!(get("traffic light, 0,person").unwrap(), Some(vec![0, 3]), "sorted, each once");
        assert_eq!(get(r#"[3, "person", "2"]"#).unwrap(), Some(vec![0, 2, 3]));
        assert_eq!(get(" [3, 0]\n").unwrap(), Some(vec![0, 3]), "space around it does not matter");
        assert_eq!(OutputOptions::default().class_ids(&names(&model)).unwrap(), None);

        for (text, class) in [("dog", "`dog`"), ("4", "`4`"), ("[4]", "4 is"), ("car,,person", "``")] {
            let e = get(text).unwrap_err();
            assert_eq!((e.status.as_u16(), e.body.code.as_str()), (400, "invalid_body"), "{text}");
            assert!(e.body.message.contains(class), "{}", e.body.message);
            assert_eq!(
                e.body.hint.as_deref(),
                Some("its classes: 0 person, 1 Car, 2 car, 3 traffic light"),
                "{text}"
            );
        }
        for text in ["[-1]", "[1.5]", "[true]", "[1"] {
            assert_eq!(parse_classes(text).unwrap_err().body.code, "invalid_body", "{text}");
        }
    }

    #[test]
    fn a_number_that_is_an_id_and_another_class_is_refused_as_text() {
        let digits = ["one", "0", "2"];
        let e = ids(parse_classes("0").unwrap(), &digits).unwrap_err();
        assert!(
            e.body.message.contains("both the id of `one` and the name of class 1"),
            "{}",
            e.body.message
        );
        assert_eq!(e.body.hint.as_deref(), Some("send the id as a number in a JSON array: [0] or [1]"));
        assert_eq!(ids(parse_classes("[0]").unwrap(), &digits).unwrap(), Some(vec![0]));
        assert_eq!(
            ids(parse_classes("2").unwrap(), &digits).unwrap(),
            Some(vec![2]),
            "both mean the same class"
        );
    }

    #[test]
    fn values_out_of_range_are_refused() {
        let ok = OutputOptions {
            classes: Some(vec![ClassRef::Id(0)]),
            agnostic_nms: Some(false),
            top_k: Some(1),
            mask_format: Some(MaskFormat::Polygons),
            mask_size: Some(MAX_MASK_SIZE),
            mask_threshold: Some(0.0),
        };
        ok.check().unwrap();
        assert!(!ok.is_default());
        OutputOptions { mask_size: Some(MIN_MASK_SIZE), mask_threshold: Some(1.0), ..ok.clone() }
            .check()
            .unwrap();
        for (field, bad) in [
            ("classes", OutputOptions { classes: Some(vec![]), ..ok.clone() }),
            ("top_k", OutputOptions { top_k: Some(0), ..ok.clone() }),
            ("mask_size", OutputOptions { mask_size: Some(MIN_MASK_SIZE - 1), ..ok.clone() }),
            ("mask_size", OutputOptions { mask_size: Some(MAX_MASK_SIZE + 1), ..ok.clone() }),
            ("mask_threshold", OutputOptions { mask_threshold: Some(1.1), ..ok.clone() }),
            ("mask_threshold", OutputOptions { mask_threshold: Some(f32::NAN), ..ok.clone() }),
        ] {
            let e = bad.check().unwrap_err();
            assert!(e.body.message.starts_with(&format!("field `{field}`:")), "{}", e.body.message);
        }
    }

    /// The name of the option that keeps a request from a model of `task`.
    fn refused(
        task: Option<PredictTask>,
        change: impl FnOnce(&mut PredictInput, &mut InferenceSpec),
    ) -> Option<String> {
        let mut input = PredictInput {
            model_id: "m".into(),
            source: PredictSource::Upload(vec![1]),
            conf: 0.25,
            iou: 0.7,
            max_det: 300,
            options: PredictOptions::default(),
            per_class_conf: None,
            conf_inclusive: false,
            output: OutputOptions::default(),
        };
        let mut spec = InferenceSpec::default();
        change(&mut input, &mut spec);
        let e = check_for_task(task, &input, &spec).err()?;
        assert_eq!(e.status.as_u16(), 400);
        Some(e.body.message.split('`').nth(1).unwrap().to_string())
    }

    #[test]
    fn options_of_other_tasks_are_refused_by_name() {
        use PredictTask::{Classify, Obb, Pose, Segment};
        let tasks = [None, Some(Segment), Some(Pose), Some(Obb), Some(Classify)];
        for task in tasks {
            let at = |change: fn(&mut PredictInput, &mut InferenceSpec)| refused(task, change);
            let (detect, boxes) = (task.is_none(), task != Some(Classify));
            let only = |allowed: bool, name: &str| (!allowed).then(|| name.to_string());
            assert_eq!(at(|_, _| ()), None, "{task:?}");
            assert_eq!(
                at(|i, _| i.per_class_conf = Some(Default::default())),
                None,
                "an empty map says nothing"
            );
            assert_eq!(at(|i, _| i.output.top_k = Some(2)), only(!boxes, "top_k"), "{task:?}");
            assert_eq!(
                at(|i, _| i.output.mask_size = Some(64)),
                only(task == Some(Segment), "mask_size"),
                "{task:?}"
            );
            assert_eq!(at(|_, s| s.conf = Some(0.5)), only(boxes, "conf"), "{task:?}");
            assert_eq!(
                at(|i, _| i.output.agnostic_nms = Some(true)),
                only(boxes, "agnostic_nms"),
                "{task:?}"
            );
            assert_eq!(
                at(|i, _| i.options.tta = Some(TtaConfig::default())),
                only(detect, "tta"),
                "{task:?}"
            );
            assert_eq!(at(|_, s| s.refine_edges = Some(false)), only(detect, "refine_edges"), "{task:?}");
            assert_eq!(at(|_, s| s.nms_kind = Some(NmsKind::Standard)), only(boxes, "nms_kind"), "{task:?}");
            assert_eq!(
                at(|_, s| s.nms_kind = Some(NmsKind::Diou)),
                only(boxes && task != Some(Obb), "nms_kind"),
                "{task:?}"
            );
            assert_eq!(
                at(|_, s| s.nms_kind = Some(NmsKind::SoftLinear)),
                only(detect, "nms_kind"),
                "{task:?}"
            );
        }
    }
}
