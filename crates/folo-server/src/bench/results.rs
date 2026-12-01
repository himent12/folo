//! Grading a benchmark entry from its detections via [`folo_bench::score`] so all contestants share one scorer.

use folo_api::{BenchEntry, BenchScore};
use folo_bench::Condition;
use folo_bench::score::{self, Sample};

use super::state::{BenchFile, ImageOutcome, ResultParts};

/// What grading an entry produces.
pub struct Graded {
    pub parts: ResultParts,
    pub images: Vec<ImageOutcome>,
    pub score: BenchScore,
    pub map50_95: f32,
    pub scored: bool,
}

impl Graded {
    /// Writes the graded summary fields onto `entry`.
    pub fn apply_to(&self, entry: &mut BenchEntry) {
        entry.score = Some(self.score.clone());
        entry.map50_95 = Some(self.map50_95);
        entry.ci95 = Some(self.parts.accuracy.ci95);
        entry.conditions_run = self.parts.robustness.as_ref().map_or(0, |r| r.conditions.len() as u32);
    }
}

/// Grades `clean` + pre-reduced variant `runs` against `file`'s first `images` records.
pub fn grade_file(
    file: &BenchFile,
    images: usize,
    scored: bool,
    complete: bool,
    clean: &[Sample],
    runs: &[(Condition, u8, score::Map)],
) -> Graded {
    let classes = file.classes.len();
    let eval = score::evaluate(clean, classes, scored, file.seed);
    let robustness = score::robustness(eval.accuracy.map50_95, &file.plan, runs);
    let score = score::score(&eval, robustness.as_ref(), complete);
    let conf = if eval.accuracy.f1 > 0.0 { eval.accuracy.best_conf } else { 0.0 };
    let images = clean
        .iter()
        .zip(&file.images[..images])
        .map(|(s, im)| {
            let o = score::outcome(s, classes, scored, conf);
            ImageOutcome { image: im.id.clone(), detections: o.detections, missed: o.missed, wrong: o.wrong }
        })
        .collect();
    Graded {
        map50_95: eval.accuracy.map50_95,
        score,
        scored,
        images,
        parts: ResultParts {
            accuracy: eval.accuracy,
            robustness,
            calibration: eval.calibration,
            localization: eval.localization,
            self_labeling: eval.self_labeling,
            images_conf: Some(conf),
        },
    }
}

#[cfg(test)]
mod tests {
    use folo_api::{BBox, BenchDetection};
    use folo_bench::plan::default_plan;

    use super::super::state::test_util::{bench_file, image_rec};
    use super::*;

    fn det(score: f32, x1: f32) -> BenchDetection {
        BenchDetection { class: 0, score, x1, y1: 0.0, x2: x1 + 10.0, y2: 10.0 }
    }

    fn graded(samples: &[Sample]) -> Graded {
        let imgs = (0..samples.len()).map(|i| image_rec(&i.to_string(), 100, vec![])).collect();
        let file = BenchFile { plan: default_plan(), ..bench_file("bn_1", &["c"], imgs) };
        grade_file(&file, samples.len(), true, true, samples, &[])
    }

    #[test]
    fn images_hold_every_detection_without_a_best_f1_and_keep_where_they_were_taken() {
        let truths = vec![BBox { class: 0, x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0 }; 2];
        let out = |g: &Graded| (g.images[0].detections.len(), g.images[0].missed, g.images[0].wrong);

        let g = graded(&[Sample {
            truths: truths.clone(),
            detections: vec![det(0.3, 50.0), det(0.2, 70.0), det(0.1, 90.0)],
        }]);
        assert_eq!((g.parts.accuracy.f1, g.parts.accuracy.best_conf), (0.0, 1.0));
        assert_eq!((out(&g), g.parts.images_conf), ((3, 2, 3), Some(0.0)));

        let mut dets = vec![det(0.9, 50.0); 100];
        dets.push(det(0.3, 0.0));
        let g = graded(&[Sample { truths: truths[..1].to_vec(), detections: dets }]);
        assert_eq!((g.parts.accuracy.f1, out(&g), g.parts.images_conf), (0.0, (101, 0, 100), Some(0.0)));

        let g = graded(&[Sample {
            truths: truths[..1].to_vec(),
            detections: vec![det(0.6, 0.0), det(0.3, 50.0)],
        }]);
        assert_eq!((out(&g), g.parts.images_conf), ((1, 0, 0), Some(g.parts.accuracy.best_conf)));
        assert!(g.parts.accuracy.best_conf > 0.0);
    }

    #[test]
    fn an_entry_graded_before_images_conf_reads_as_taken_at_best_conf() {
        let g = graded(&[Sample { truths: Vec::new(), detections: vec![det(0.3, 0.0)] }]);
        let mut json = serde_json::to_value(&g.parts).unwrap();
        assert_eq!(json["images_conf"], serde_json::json!(0.0));
        json.as_object_mut().unwrap().remove("images_conf");
        json["accuracy"]["best_conf"] = serde_json::json!(1.0);
        let old: ResultParts = serde_json::from_value(json).unwrap();
        assert_eq!((old.images_conf, old.images_conf()), (None, 1.0));
    }
}
