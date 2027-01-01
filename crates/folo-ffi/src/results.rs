//! Result JSON, written field by field into one pre-sized buffer.
//!
//! Callers parse these documents, so their bytes are part of the ABI. The tests compare them with the `serde_json`
//! values and derived structs they are defined by.

use std::ffi::CString;
use std::ops::Range;

use folo_api::{EffectiveInference, ImageSize};
use folo_vision::{Detection, Prediction, TrackedDetection};
use serde::Serialize;

use crate::error::{FfiResult, json_error, make_cstring};

/// Bytes reserved for one box and for one track. A longer record only makes the buffer grow.
pub(crate) const BOX_BYTES: usize = 112;
const TRACK_BYTES: usize = 196;
/// Bytes reserved for the fields around them.
pub(crate) const ENVELOPE_BYTES: usize = 256;

pub(crate) struct Json(Vec<u8>);

impl Json {
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self(Vec::with_capacity(bytes))
    }

    pub(crate) fn finish(self) -> FfiResult<CString> {
        make_cstring(self.0)
    }

    pub(crate) fn text(&mut self, text: &str) {
        self.0.extend_from_slice(text.as_bytes());
    }

    /// Appends `key` (with its quotes, colon and any punctuation before it), then `value` as `serde_json` writes it.
    #[inline]
    pub(crate) fn field(&mut self, key: &str, value: &(impl Serialize + ?Sized)) -> FfiResult<()> {
        self.text(key);
        serde_json::to_writer(&mut self.0, value).map_err(json_error)
    }

    /// Appends `items`, separated by commas.
    pub(crate) fn list<T>(
        &mut self,
        items: impl IntoIterator<Item = T>,
        mut write: impl FnMut(&mut Self, T) -> FfiResult<()>,
    ) -> FfiResult<()> {
        for (i, item) in items.into_iter().enumerate() {
            if i > 0 {
                self.text(",");
            }
            write(self, item)?;
        }
        Ok(())
    }
}

/// The settings every result of one call reports.
#[derive(Serialize)]
pub(crate) struct Metadata {
    pub(crate) device: String,
    pub(crate) precision: &'static str,
    pub(crate) effective: EffectiveInference,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) iou_rank_blend: Option<f32>,
}

/// The members of a [`Metadata`] object without its braces, encoded once and copied into each result.
pub(crate) struct MetadataJson(String);

impl MetadataJson {
    pub(crate) fn new(metadata: &Metadata) -> FfiResult<Self> {
        let mut json = crate::error::to_json(metadata)?;
        json.pop();
        json.remove(0);
        Ok(Self(json))
    }

    fn prediction_bytes(&self, pred: &Prediction) -> usize {
        ENVELOPE_BYTES + self.0.len() + pred.detections.len() * BOX_BYTES
    }
}

/// Opens an object with a class, its name and its score.
pub(crate) fn write_class(out: &mut Json, class: u32, score: f32, classes: &[String]) -> FfiResult<()> {
    out.field("{\"class\":", &class)?;
    match classes.get(class as usize) {
        Some(name) => out.field(",\"name\":", name)?,
        None => out.field(",\"name\":", &format_args!("class{class}"))?,
    }
    out.field(",\"score\":", &score)
}

/// Appends the fields of a box, up to but without the closing brace.
pub(crate) fn write_box(out: &mut Json, d: &Detection, classes: &[String]) -> FfiResult<()> {
    write_class(out, d.class, d.score, classes)?;
    out.field(",\"x1\":", &d.bbox.x1)?;
    out.field(",\"y1\":", &d.bbox.y1)?;
    out.field(",\"x2\":", &d.bbox.x2)?;
    out.field(",\"y2\":", &d.bbox.y2)
}

fn write_prediction(
    out: &mut Json,
    pred: &Prediction,
    classes: &[String],
    metadata: &MetadataJson,
) -> FfiResult<()> {
    out.field("{\"image\":", &ImageSize { width: pred.width, height: pred.height })?;
    out.text(",\"boxes\":[");
    out.list(&pred.detections, |out, d| {
        write_box(out, d, classes)?;
        out.text("}");
        Ok(())
    })?;
    out.field("],\"timing\":", &pred.timing.to_api())?;
    out.text(",");
    out.text(&metadata.0);
    out.text("}");
    Ok(())
}

/// The JSON of one prediction.
pub(crate) fn prediction_json(
    pred: &Prediction,
    classes: &[String],
    metadata: &MetadataJson,
) -> FfiResult<CString> {
    let mut out = Json::with_capacity(metadata.prediction_bytes(pred));
    write_prediction(&mut out, pred, classes, metadata)?;
    out.finish()
}

/// The JSON of a batch, and of each prediction in it.
///
/// Each prediction appears in both, so it is encoded into the batch and copied out of it.
pub(crate) fn batch_json(
    preds: &[Prediction],
    classes: &[String],
    metadata: &MetadataJson,
) -> FfiResult<(CString, Vec<CString>)> {
    let bytes = preds.iter().map(|p| metadata.prediction_bytes(p)).sum::<usize>();
    let mut out = Json::with_capacity(ENVELOPE_BYTES + metadata.0.len() + bytes);
    out.field("{\"count\":", &preds.len())?;
    out.text(",");
    out.text(&metadata.0);
    out.text(",\"results\":[");
    let mut spans: Vec<Range<usize>> = Vec::with_capacity(preds.len());
    out.list(preds, |out, pred| {
        let start = out.0.len();
        write_prediction(out, pred, classes, metadata)?;
        spans.push(start..out.0.len());
        Ok(())
    })?;
    out.text("]}");
    let items = spans.into_iter().map(|span| make_cstring(&out.0[span])).collect::<FfiResult<_>>()?;
    Ok((make_cstring(out.0)?, items))
}

/// The JSON of one tracker update. Its coordinates and scores are `f32` values printed as `f64`.
///
/// `sources` has the index of each track's detection in the caller's input. It comes last: the Python SDK reads the counts
/// before `tracks` for every frame, and the sources only when it needs them.
pub(crate) fn tracks_json(
    tracks: &[TrackedDetection],
    sources: &[usize],
    frame_id: u64,
    active_count: usize,
    lost_count: usize,
) -> FfiResult<CString> {
    let mut out = Json::with_capacity(ENVELOPE_BYTES + tracks.len() * TRACK_BYTES);
    out.field("{\"frame_id\":", &frame_id)?;
    out.field(",\"active_count\":", &active_count)?;
    out.field(",\"lost_count\":", &lost_count)?;
    out.text(",\"tracks\":[");
    out.list(tracks, |out, t| {
        out.field("{\"track_id\":", &t.track_id)?;
        out.field(",\"age\":", &t.age)?;
        out.field(",\"hits\":", &t.hits)?;
        out.field(",\"class\":", &t.class_id)?;
        out.field(",\"score\":", &f64::from(t.score))?;
        out.field(",\"x1\":", &f64::from(t.bbox.x1))?;
        out.field(",\"y1\":", &f64::from(t.bbox.y1))?;
        out.field(",\"x2\":", &f64::from(t.bbox.x2))?;
        out.field(",\"y2\":", &f64::from(t.bbox.y2))?;
        out.text("}");
        Ok(())
    })?;
    out.field("],\"sources\":", sources)?;
    out.text("}");
    out.finish()
}

#[cfg(test)]
mod tests {
    use folo_api::ScoredBox;
    use folo_vision::{Detection, Timing, Xyxy};
    use serde_json::json;

    use super::*;

    /// Values whose shortest decimal differs between `f32` and `f64`, or that JSON cannot hold.
    const NUMBERS: [f32; 16] = [
        0.0,
        -0.0,
        0.1,
        0.95,
        1.0,
        61.7,
        -3.5,
        1919.9999,
        1e-7,
        1e16,
        f32::MIN_POSITIVE,
        1e-45,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    fn number(i: usize) -> f32 {
        NUMBERS[i % NUMBERS.len()]
    }

    fn bbox(i: usize) -> Xyxy {
        Xyxy { x1: number(i), y1: number(i + 1), x2: number(i + 2), y2: number(i + 3) }
    }

    fn metadata(notes: &[&str], iou_rank_blend: Option<f32>) -> Metadata {
        let effective = serde_json::from_value(json!({
            "preset": "balanced", "imgsz": 640, "rect": true, "conf": 0.25, "iou": 0.7, "max_det": 300,
            "head": "o2m", "fusion": "sebf", "score": "dfl-rank", "nms_sigma": 0.5, "notes": notes,
        }))
        .unwrap();
        Metadata { device: "gpu:0".into(), precision: "f16", effective, iou_rank_blend }
    }

    fn predictions(classes: usize) -> Vec<Prediction> {
        [0, 1, NUMBERS.len() * 3]
            .into_iter()
            .map(|n| Prediction {
                width: 1920,
                height: n as u32 + 1,
                // One class past the end of the names.
                detections: (0..n)
                    .map(|i| Detection {
                        bbox: bbox(i),
                        score: number(i + 4),
                        class: (i % (classes + 1)) as u32,
                    })
                    .collect(),
                timing: Timing::new(0.123_456_789, n as f64, 1e-9),
            })
            .collect()
    }

    /// The structs that define the format.
    #[derive(Serialize)]
    struct PredictionJson<'a> {
        image: ImageSize,
        boxes: Vec<ScoredBox>,
        timing: folo_api::Timing,
        #[serde(flatten)]
        metadata: &'a Metadata,
    }

    #[derive(Serialize)]
    struct BatchJson<'a> {
        count: usize,
        #[serde(flatten)]
        metadata: &'a Metadata,
        results: Vec<PredictionJson<'a>>,
    }

    #[test]
    fn predictions_and_batches_match_the_structs_that_define_them() {
        let classes = ["person", "say \"hi\"\\\n\u{1}", "żółw 🐢", ""].map(String::from);
        for meta in [metadata(&[], None), metadata(&["a \"note\"", "}{"], Some(0.3))] {
            let encoded = MetadataJson::new(&meta).unwrap();
            let define = |p: &Prediction| PredictionJson {
                image: ImageSize { width: p.width, height: p.height },
                boxes: p.scored_boxes(&classes),
                timing: p.timing.to_api(),
                metadata: &meta,
            };
            let preds = predictions(classes.len());
            for preds in [&preds[..], &[]] {
                let (batch, items) = batch_json(preds, &classes, &encoded).unwrap();
                let want = BatchJson {
                    count: preds.len(),
                    metadata: &meta,
                    results: preds.iter().map(define).collect(),
                };
                assert_eq!(batch.to_str().unwrap(), serde_json::to_string(&want).unwrap());
                assert_eq!(items.len(), preds.len());
                for (p, item) in preds.iter().zip(&items) {
                    assert_eq!(item.to_str().unwrap(), serde_json::to_string(&define(p)).unwrap());
                    assert_eq!(item, &prediction_json(p, &classes, &encoded).unwrap());
                }
            }
        }
    }

    #[test]
    fn track_lists_match_the_value_that_defines_them() {
        for n in [0, 1, NUMBERS.len() * 2] {
            let tracks: Vec<_> = (0..n)
                .map(|i| TrackedDetection {
                    track_id: if i == 0 { u64::MAX } else { i as u64 },
                    age: u32::MAX - i as u32,
                    hits: i as u32,
                    class_id: i as u32 % 3,
                    score: number(i + 4),
                    bbox: bbox(i),
                })
                .collect();
            let list: Vec<_> = tracks
                .iter()
                .map(|t| json!({ "track_id": t.track_id, "age": t.age, "hits": t.hits, "class": t.class_id, "score": t.score, "x1": t.bbox.x1, "y1": t.bbox.y1, "x2": t.bbox.x2, "y2": t.bbox.y2 }))
                .collect();
            let sources: Vec<usize> = (0..n).map(|i| (n - i) * 7).collect();
            let want = json!({ "frame_id": 9, "active_count": n, "lost_count": 2, "tracks": list, "sources": sources });
            assert_eq!(tracks_json(&tracks, &sources, 9, n, 2).unwrap().to_str().unwrap(), want.to_string());
        }
    }
}
