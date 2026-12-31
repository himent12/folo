//! Thresholds, class filter and NMS scope that every prediction call takes, resolved against the loaded model.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use folo_vision::eval::validate_per_class_conf;
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use serde::Deserialize;

use super::{err, validate_detect_params};

/// One entry of the `classes` option: a class id or a class name.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum ClassRef {
    /// Class id, a number in JS.
    Id(u32),
    /// Class name, a string in JS. An exact match wins over one in another letter case.
    Name(String),
}

impl From<u32> for ClassRef {
    fn from(id: u32) -> Self {
        Self::Id(id)
    }
}

impl From<&str> for ClassRef {
    fn from(name: &str) -> Self {
        Self::Name(name.into())
    }
}

/// The sorted ids behind a `classes` option. An empty list keeps nothing, and a class that the model does not have is
/// an error, so that a typo cannot pass for "none found".
pub(crate) fn resolve_classes(
    classes: Option<&[ClassRef]>,
    names: &[String],
) -> Result<Option<Vec<u32>>, String> {
    let resolve = |class: &ClassRef| match class {
        ClassRef::Id(id) if (*id as usize) < names.len() => Ok(*id),
        ClassRef::Id(id) => {
            Err(format!("classes: the model has no class {id}, its ids are below {}", names.len()))
        }
        ClassRef::Name(name) => {
            let exact = names.iter().position(|n| n == name);
            exact
                .or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name)))
                .map(|id| id as u32)
                .ok_or_else(|| format!("classes: the model has no class named {name:?}"))
        }
    };
    let ids = classes.map(|list| list.iter().map(resolve).collect::<Result<BTreeSet<_>, _>>()).transpose()?;
    Ok(ids.map(|ids| ids.into_iter().collect()))
}

/// The settings to pick the boxes of one image with, so that `classes` applies before `max_det` with every head. The
/// top-k of an `o2o` head counts boxes of all classes, so with `classes` it must return them all, best first, and the
/// caller then cuts them to the `max_det` of `nms`.
pub(crate) fn picking(nms: &NmsConfig, head: HeadMode) -> Cow<'_, NmsConfig> {
    if head == HeadMode::O2o && nms.classes.is_some() {
        Cow::Owned(NmsConfig { max_det: usize::MAX, ..nms.clone() })
    } else {
        Cow::Borrowed(nms)
    }
}

/// The per-class thresholds of a call, checked. An empty map counts as none.
pub(crate) fn checked_per_class_conf(
    map: Option<BTreeMap<u32, f32>>,
) -> Result<Option<BTreeMap<u32, f32>>, String> {
    let Some(map) = map else { return Ok(None) };
    validate_per_class_conf(&map).map_err(err)?;
    Ok((!map.is_empty()).then_some(map))
}

/// The options of a call that runs plain NMS without a preset.
pub(crate) struct PlainNms<'a> {
    pub(crate) conf: f32,
    pub(crate) iou: f32,
    pub(crate) max_det: usize,
    pub(crate) per_class_conf: Option<&'a BTreeMap<u32, f32>>,
    pub(crate) conf_inclusive: bool,
    pub(crate) classes: Option<&'a [ClassRef]>,
    pub(crate) agnostic: bool,
}

impl PlainNms<'_> {
    /// Checks the options for a model with the classes `names`.
    pub(crate) fn config(self, names: &[String]) -> Result<NmsConfig, String> {
        validate_detect_params(self.conf, self.iou, self.max_det)?;
        Ok(NmsConfig {
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            per_class_conf: checked_per_class_conf(self.per_class_conf.cloned())?,
            conf_inclusive: self.conf_inclusive,
            classes: resolve_classes(self.classes, names)?,
            agnostic: self.agnostic,
            ..NmsConfig::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_ids_or_names_of_the_model() {
        let names: Vec<String> = ["person", "Car", "car", "7"].map(String::from).to_vec();
        let of = |json: &str| {
            let list: Vec<ClassRef> = serde_json::from_str(json).unwrap();
            resolve_classes(Some(&list), &names)
        };
        assert_eq!(resolve_classes(None, &names), Ok(None));
        for (json, want) in [
            ("[]", vec![]),
            ("[2, 0, 2]", vec![0, 2]),
            (r#"["PERSON", "car", 1]"#, vec![0, 1, 2]),
            // A name in digits is a name, not an id.
            (r#"["7"]"#, vec![3]),
        ] {
            assert_eq!(of(json), Ok(Some(want)), "{json}");
        }
        assert_eq!(of("[1, 4]").unwrap_err(), "classes: the model has no class 4, its ids are below 4");
        assert_eq!(of(r#"["dog"]"#).unwrap_err(), "classes: the model has no class named \"dog\"");
    }
}
