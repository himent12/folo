//! Classifiers: the probability of every class for a whole image, and the most likely classes by name.

use std::ffi::CString;

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Result;
use folo_vision::classify::{ClassificationResult, FoloClassifier};
use serde_json::json;

use super::{About, RESULT_BYTES, Source, TaskHandle, TaskNet};
use crate::error::{FfiError, FfiResult, ensure_ffi, make_cstring};
use crate::options::ClassifyOptions;
use crate::results::{Json, write_class};
use crate::types::{FoloClassifyModel, FoloClassifyResult, HandleTable, alloc_classify_result};

/// Bytes reserved for the JSON of one class.
const CLASS_BYTES: usize = 64;

pub(crate) type ClassifyHandle = TaskHandle<FoloClassifier>;
pub(crate) static CLASSIFY_MODELS: HandleTable<ClassifyHandle, FoloClassifyModel> =
    HandleTable::new("classification model");

/// The probability of each class, and the ids of the most likely ones, best first.
pub(crate) struct Scores {
    all: Vec<f32>,
    top: Vec<u32>,
}

impl TaskNet for FoloClassifier {
    const TASK: &'static str = "classify";
    const CENTRAL_SQUARE: bool = true;
    type Output = Vec<ClassificationResult>;
    type Found = Scores;
    /// How many classes `top` lists.
    type Settings = usize;

    fn read(file: &FoloFile) -> Result<Self> {
        Ok(Self::from_file(file, Purpose::Inference)?)
    }

    fn about(&self) -> Result<About> {
        Ok(About {
            arch: self.arch(),
            classes: self.classes().to_vec(),
            imgsz: self.imgsz(),
            in_channels: self.config().in_channels,
        })
    }

    fn is_fused(&self) -> bool {
        FoloClassifier::is_fused(self)
    }

    fn fuse(&mut self) -> Result<()> {
        Ok(FoloClassifier::fuse(self)?)
    }

    fn forward(&self, input: &Tensor) -> Result<Self::Output> {
        Ok(self.classify(input)?)
    }

    fn finish(&self, out: Self::Output, _: Letterbox, top_k: &usize) -> Result<Vec<Vec<Scores>>> {
        let ranked = |r: ClassificationResult| Scores { top: best_classes(&r.probs, *top_k), all: r.probs };
        Ok(out.into_iter().map(|r| vec![ranked(r)]).collect())
    }
}

/// The `k` classes with the highest scores, best first, in the order of [`ClassificationResult::top5`]: equal scores by
/// id, NaN last.
fn best_classes(scores: &[f32], k: usize) -> Vec<u32> {
    let rank = |id: &u32| {
        let score = scores[*id as usize];
        if score.is_nan() { f32::NEG_INFINITY } else { score }
    };
    let order = |a: &u32, b: &u32| rank(b).total_cmp(&rank(a)).then(a.cmp(b));
    let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k, order);
        ids.truncate(k);
    }
    ids.sort_unstable_by(order);
    ids
}

/// A class name for C. A file may hold any string, but a NUL would end this one early.
fn c_name(name: &str) -> FfiResult<CString> {
    make_cstring(name.replace('\0', "\u{fffd}"))
}

pub(crate) fn classify_info_json(handle: &ClassifyHandle) -> FfiResult<String> {
    handle.info_json(|m| json!({ "embed": m.head_config().embed }))
}

/// Classifies one image. The result JSON lists the most likely classes.
pub(crate) fn predict_classify(
    handle: &ClassifyHandle,
    source: Source<'_>,
    opts: &ClassifyOptions,
) -> FfiResult<*mut FoloClassifyResult> {
    let classes = &handle.about.classes;
    let top_k = opts.top_k(classes.len())?;
    handle.predict(source, opts.call(), &top_k, |_, mut found| {
        let [width, height] = found.size;
        let Scores { all, top } = found.objects.pop().expect("one result per image");
        ensure_ffi!(
            all.iter().all(|p| p.is_finite()),
            FfiError::internal(format!(
                "the scores of the model are not finite numbers: its weights are damaged, or too large for {}",
                handle.dtype
            ))
        );
        let mut out = Json::with_capacity(RESULT_BYTES + top.len() * CLASS_BYTES);
        out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
        out.text(",\"top\":[");
        out.list(&top, |out, &id| {
            write_class(out, id, all[id as usize], classes)?;
            out.text("}");
            Ok(())
        })?;
        out.text("]");
        let settings = json!({ "imgsz": found.imgsz, "top_k": top_k });
        let json = handle.close(out, &found.timing, &settings)?;
        let named = |id: u32| Ok((id, all[id as usize], c_name(&classes[id as usize])?));
        let top = top.into_iter().map(named).collect::<FfiResult<_>>()?;
        Ok(alloc_classify_result(found.size, top, all, found.timing, json))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_classes_are_in_the_order_of_the_engine() {
        let scores = [0.1, f32::NAN, 0.3, 0.1, 0.3, 0.2, 0.0];
        let names: Vec<String> = (0..scores.len()).map(|i| i.to_string()).collect();
        let engine = ClassificationResult::new(scores.to_vec(), names.into());
        assert_eq!(best_classes(&scores, 5), engine.top5);
        assert_eq!(best_classes(&scores, 7), [2, 4, 5, 0, 3, 6, 1]);
        assert_eq!(best_classes(&scores, 1), [2]);
    }

    #[test]
    fn a_name_with_a_nul_stays_whole() {
        assert_eq!(c_name("a\0b é").unwrap().to_str().unwrap(), "a\u{fffd}b é");
    }
}
