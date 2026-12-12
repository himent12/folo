//! Benchmarks as text: axis names and scores, contestants, sources, status tones, ranks and names.

use crate::api::{
    Bench, BenchAccuracy, BenchAxis, BenchContestant, BenchEntry, BenchEntryImagePage, BenchEntryStatus,
    BenchLoop, BenchPlan, BenchSource, Label, LabelAgentId,
};
use crate::app::FoloApp;
use crate::ui::*;
use folo_bench::score::CALIBRATION_FLOOR;

fn axis_labels(a: BenchAxis) -> (&'static str, &'static str, &'static str) {
    match a {
        BenchAxis::Accuracy => ("Accuracy", "Acc.", "Accuracy"),
        BenchAxis::Robustness => ("Robust.", "Rob.", "Robustness"),
        BenchAxis::SelfLabeling => ("Self-label", "Self", "Self-labeling"),
        BenchAxis::Calibration => ("Calib.", "Cal.", "Calibration"),
        BenchAxis::Localization => ("Local.", "Loc.", "Localization"),
    }
}

/// An axis's short name, as the leaderboard heads its column.
pub fn axis_short(a: BenchAxis) -> &'static str {
    axis_labels(a).0
}
/// An axis's compact label for narrow leaderboard widths so all five axes and actions stay visible.
pub fn axis_compact(a: BenchAxis) -> &'static str {
    axis_labels(a).1
}
/// An axis's full name.
pub fn axis_name(a: BenchAxis) -> &'static str {
    axis_labels(a).2
}
/// A score axis on Studio’s 0–1 scale, or “–” if it was not measured.
pub fn axis_text(v: Option<f32>) -> String {
    v.filter(|v| v.is_finite()).map_or_else(|| "–".into(), |v| format!("{:.2}", v.clamp(0., 1.)))
}
/// A score on its 0–100 scale as the leaderboard shows it: 53.4.
pub fn score_text(total: f32) -> String {
    format!("{total:.1}")
}
/// A share as a percentage: 0.834 → "83%".
pub fn pct(v: f32) -> String {
    format!("{:.0}%", (v * 100.).clamp(0., 100.))
}

/// Who an entry is, in a few words: "folo-n · 640 px", "Claude Code · sonnet", "External model".
pub fn contestant_line(e: &BenchEntry) -> String {
    match &e.contestant {
        BenchContestant::Model { arch, imgsz, .. } => format!("{arch} · {imgsz} px"),
        BenchContestant::Agent { agent, model, effort } => format!(
            "{} · {} · {} effort",
            agent_name(*agent),
            model.as_deref().unwrap_or("default model"),
            effort.label().to_lowercase()
        ),
        BenchContestant::External => "External model".into(),
    }
}

/// A coding agent's product name.
pub fn agent_name(a: LabelAgentId) -> &'static str {
    match a {
        LabelAgentId::Claude => "Claude Code",
        LabelAgentId::Codex => "Codex",
        LabelAgentId::Antigravity => "Antigravity",
    }
}

/// True when `b` was created from a server-side generated synthetic scene source.
pub fn is_generated_bench(b: &Bench) -> bool {
    crate::bench::is_generated_source(&b.source)
}

/// Where a benchmark's images came from: "shapes-1k · val", "rejects · labeling job", or generated.
pub fn source_line(b: &Bench) -> String {
    if is_generated_bench(b) {
        return if b.source_name.trim().is_empty() { "generated".into() } else { b.source_name.clone() };
    }
    match &b.source {
        BenchSource::Dataset { split, .. } => {
            format!("{} · {}", b.source_name, split.map_or("val", |s| s.as_str()))
        }
        BenchSource::LabelJob { .. } => format!("{} · labeling job", b.source_name),
    }
}

/// How far a running entry is, 0..=1.
pub fn entry_frac(e: &BenchEntry) -> f32 {
    if e.progress.total == 0 { 0. } else { (e.progress.done as f32 / e.progress.total as f32).clamp(0., 1.) }
}

/// A loop's accuracy from its teacher to its latest graded student.
pub fn loop_trend(l: &BenchLoop) -> String {
    let first = l.generations.first().and_then(|g| g.map50_95);
    let last = l.generations.iter().rev().filter(|g| g.generation > 0).find_map(|g| g.map50_95);
    match (first, last) {
        (Some(a), Some(z)) => format!("mAP50-95 {} → {}", f3(a), f3(z)),
        (Some(a), None) => format!("teacher mAP50-95 {}", f3(a)),
        _ => "–".into(),
    }
}

/// The leaderboard's ranks: finished entries with the benchmark's fingerprint; ties share a rank (1, 1, 3).
pub fn ranks(b: &Bench, entries: &[BenchEntry]) -> Vec<Option<usize>> {
    let (mut n, mut prev) = (0, None::<((String, bool), usize)>);
    entries
        .iter()
        .map(|e| {
            (e.status == BenchEntryStatus::Done && e.fingerprint == b.fingerprint).then(|| {
                n += 1;
                let shown = e.score.as_ref().map(|s| (score_text(s.total), s.partial));
                let rank = match (&prev, &shown) {
                    (Some((p, r)), Some(s)) if p == s => *r,
                    _ => n,
                };
                prev = shown.map(|s| (s, rank));
                rank
            })
        })
        .collect()
}

impl FoloApp {
    /// A condition's display name from the catalog ("Low contrast"), its id until the catalog is in.
    pub fn bench_condition_name(&self, id: &str) -> String {
        self.bench
            .catalog
            .ready()
            .and_then(|c| c.conditions.iter().find(|x| x.id == id))
            .map_or_else(|| id.into(), |c| c.name.clone())
    }
    /// The display name of a benchmark (its id until the list is in).
    pub fn bench_name(&self, id: &str) -> String {
        self.bench_ready(id).map_or_else(|| id.into(), |b| b.name.clone())
    }
    /// The display name of an entry (its id until the leaderboard is in).
    pub fn bench_entry_name(&self, bench: &str, entry: &str) -> String {
        self.bench
            .entries
            .get(bench)
            .and_then(|l| l.ready())
            .and_then(|l| l.iter().find(|e| e.id == entry))
            .map_or_else(|| entry.into(), |e| e.name.clone())
    }
}

/// Where a plan nobody designed comes from: the default plan, empty, or written by hand.
pub fn plan_origin(plan: &BenchPlan, default_len: Option<usize>) -> Option<&'static str> {
    if plan.conditions.is_empty() {
        Some("No conditions: entries run the unchanged images only, and the score has no robustness axis.")
    } else if !plan.conditions.iter().all(|c| c.weight == 1. && c.severities == [1, 3, 5]) {
        Some("Written by hand.")
    } else {
        default_len.map(|n| {
            if n == plan.conditions.len() {
                "The default plan: every condition at severities 1, 3 and 5, each counting the same."
            } else {
                "Written by hand."
            }
        })
    }
}

const SAME_WAY: &str = "Each condition changes every image the same way for every contestant.";

/// The Plan tab's first line: who designed the plan, else where it comes from ([`plan_origin`]).
pub fn plan_intro(designed_by: Option<&str>, plan: &BenchPlan, default_len: Option<usize>) -> String {
    match (designed_by, plan_origin(plan, default_len)) {
        (Some(who), _) => format!("{who}. {SAME_WAY}"),
        (None, Some(origin)) if plan.conditions.is_empty() => origin.into(),
        (None, Some(origin)) => format!("{origin} {SAME_WAY}"),
        (None, None) => SAME_WAY.into(),
    }
}

/// An entry's best-F1 confidence, `None` when its F1 is 0 at every confidence.
pub fn best_f1_conf(a: &BenchAccuracy) -> Option<f32> {
    (a.f1 > 0.).then_some(a.best_conf)
}

/// The label of an entry's precision, recall and F1: where they were read.
pub fn prf_label(a: &BenchAccuracy) -> String {
    match best_f1_conf(a) {
        Some(c) => format!("P · R · F1 at {}", fmt_conf(c)),
        None => "P · R · F1 (F1 is 0 at every confidence)".into(),
    }
}

/// Why an entry is partial, one reason each, matching Studio's `partialWhy`.
pub fn partial_reasons(e: &BenchEntry, b: &Bench) -> Vec<String> {
    let unmeasured = |a: BenchAxis| {
        e.score.as_ref().and_then(|s| s.axes.iter().find(|x| x.axis == a)).is_some_and(|x| x.value.is_none())
    };
    let mut out = Vec::new();
    if e.images < b.images {
        out.push(format!("{} of {} images", int(e.images), int(b.images)));
    }
    let planned = b.plan.conditions.len();
    let receiving =
        e.status == BenchEntryStatus::Running && matches!(e.contestant, BenchContestant::External);
    if planned > 0 && !e.conditions && !receiving {
        out.push("unchanged only".into());
    } else if planned > 0 && e.status == BenchEntryStatus::Done && (e.conditions_run as usize) < planned {
        out.push(format!("{} of {planned} conditions", e.conditions_run));
    }
    if !e.scored {
        out.push(calibration_none(e));
    }
    if e.scored && e.score.is_some() && unmeasured(BenchAxis::Calibration) {
        out.push(format!("calibration not measured (no detection on the unchanged images reached confidence {CALIBRATION_FLOOR})"));
    }
    if planned > 0 && e.conditions && e.score.is_some() && unmeasured(BenchAxis::Robustness) {
        out.push("no condition answered whole".into());
    }
    if out.is_empty() && e.score.as_ref().is_some_and(|s| s.partial) {
        out.push("some conditions left out".into());
    }
    out
}

/// Why an entry is partial, in a sentence (the "partial" badge's tooltip).
pub fn partial_why(e: &BenchEntry, b: &Bench) -> String {
    format!("Partial: {}. It compares only loosely with complete entries.", partial_reasons(e, b).join(", "))
}

/// Why an entry has no calibration, in a few words (the Calibration tile and panel header).
pub fn calibration_none(e: &BenchEntry) -> String {
    match (&e.contestant, e.scored) {
        (_, true) => format!("none reached {CALIBRATION_FLOOR}"),
        (BenchContestant::Agent { .. }, false) => "no confidences".into(),
        (_, false) => "confidences not used".into(),
    }
}

/// The same in a sentence, in Studio's words (`axisWhyNot`).
pub fn calibration_why_not(e: &BenchEntry) -> String {
    match (&e.contestant, e.scored) {
        (_, true) => format!("No detection on the unchanged images reached confidence {CALIBRATION_FLOOR}."),
        (BenchContestant::Agent { .. }, false) => {
            "This agent entry did not report confidences on its detections, so there is nothing to calibrate."
                .into()
        }
        (_, false) => {
            "It was added as giving no confidences, so any scores in its predictions were not used.".into()
        }
    }
}

/// What the images panel shows of a scored entry's detections, from the confidence its images were taken at.
pub fn images_shown(page: &BenchEntryImagePage, a: &BenchAccuracy) -> String {
    let (at, best) = (page.conf.unwrap_or(a.best_conf), best_f1_conf(a));
    if best == Some(at) || best.is_some() && at > 0. {
        format!(" at confidence {} and up", fmt_conf(at))
    } else if at <= 0. {
        if page.images.len() as u64 >= page.total && page.images.iter().all(|im| im.detections.is_empty()) {
            ": it made none".into()
        } else {
            " at every confidence (there is no best-F1 confidence)".into()
        }
    } else {
        format!(
            " at confidence {} and up (an older FOLO graded it: running the benchmark again shows every one)",
            fmt_conf(at)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BBox, Backend, BenchDetection, BenchEntryImage, BenchImage, mock::MockBackend};

    fn accuracy(f1: f32, best_conf: f32) -> BenchAccuracy {
        BenchAccuracy {
            map50_95: 0.,
            ci95: [0., 0.],
            map50: 0.,
            map75: 0.,
            precision: if f1 > 0. { 0.8 } else { 0. },
            recall: if f1 > 0. { 0.5 } else { 0. },
            f1,
            best_conf,
            map_small: Some(0.),
            map_medium: None,
            map_large: None,
            per_class: Vec::new(),
        }
    }

    fn page(conf: Option<f32>, images: usize, total: u64, dets: usize) -> BenchEntryImagePage {
        let b = BBox { class: 0, x1: 10., y1: 10., x2: 20., y2: 20. };
        BenchEntryImagePage {
            total,
            conf,
            images: (0..images)
                .map(|i| BenchEntryImage {
                    image: BenchImage {
                        id: i.to_string(),
                        file: format!("{i}.jpg"),
                        width: 64,
                        height: 64,
                        boxes: vec![b],
                    },
                    detections: (0..dets)
                        .map(|k| BenchDetection {
                            class: 0,
                            score: 0.9 - k as f32 * 0.001,
                            x1: 10.,
                            y1: 10.,
                            x2: 20.,
                            y2: 20.,
                        })
                        .collect(),
                    missed: u32::from(dets == 0),
                    wrong: dets.saturating_sub(1) as u32,
                })
                .collect(),
        }
    }

    fn demo_board() -> (Bench, Vec<BenchEntry>) {
        let api = MockBackend::new(4200, true);
        let fin = |b: &Bench| {
            api.bench_entries(&b.id)
                .unwrap()
                .into_iter()
                .filter(|e| e.status == BenchEntryStatus::Done && e.fingerprint == b.fingerprint)
                .collect::<Vec<_>>()
        };
        let b = api.benches().unwrap().into_iter().max_by_key(|b| fin(b).len()).unwrap();
        let done = fin(&b);
        assert!(done.len() >= 2);
        (b, done)
    }

    #[test]
    fn an_entry_with_no_best_f1_says_so_and_what_its_images_hold() {
        let (none, some) = (accuracy(0., 1.), accuracy(0.62, 0.31));
        assert_eq!(
            (best_f1_conf(&none), best_f1_conf(&accuracy(0., 0.)), best_f1_conf(&some)),
            (None, None, Some(0.31))
        );
        assert_eq!(
            (prf_label(&none), prf_label(&some)),
            ("P · R · F1 (F1 is 0 at every confidence)".into(), "P · R · F1 at 0.31".into())
        );
        let every = " at every confidence (there is no best-F1 confidence)";
        for (p, acc, want) in [
            (page(Some(0.), 1, 1, 101), &none, every),
            (page(Some(0.), 1, 1, 101), &accuracy(0., 0.), every),
            (page(Some(0.), 2, 2, 0), &none, ": it made none"),
            (page(Some(0.), 24, 27, 0), &none, every),
            (
                page(None, 2, 2, 0),
                &none,
                " at confidence 1.00 and up (an older FOLO graded it: running the benchmark again shows every one)",
            ),
            (page(Some(0.31), 1, 1, 2), &some, " at confidence 0.31 and up"),
            (page(None, 1, 1, 2), &some, " at confidence 0.31 and up"),
        ] {
            assert_eq!(images_shown(&p, acc), want);
        }
    }

    #[test]
    fn calibration_says_why_it_was_not_measured() {
        let mut e = demo_board().1.remove(0);
        let agent = |agent, model, effort| BenchContestant::Agent { agent, model, effort };
        let floor_pair = (
            "none reached 0.1".into(),
            "No detection on the unchanged images reached confidence 0.1.".into(),
        );
        for (scored, contestant, want) in [
            (true, e.contestant.clone(), floor_pair.clone()),
            (false, BenchContestant::External, ("confidences not used".into(), "It was added as giving no confidences, so any scores in its predictions were not used.".into())),
            (false, agent(LabelAgentId::Claude, None, crate::api::LabelEffort::Medium), ("no confidences".into(), "This agent entry did not report confidences on its detections, so there is nothing to calibrate.".into())),
            (true, agent(LabelAgentId::Claude, None, crate::api::LabelEffort::Medium), floor_pair),
        ] {
            (e.scored, e.contestant) = (scored, contestant);
            assert_eq!((calibration_none(&e), calibration_why_not(&e)), want);
        }
        assert_eq!(agent_name(LabelAgentId::Antigravity), "Antigravity");
        e.contestant =
            agent(LabelAgentId::Antigravity, Some("gemini-4-neon".into()), crate::api::LabelEffort::Low);
        assert_eq!(contestant_line(&e), "Antigravity · gemini-4-neon · low effort");
    }

    #[test]
    fn a_partial_entry_says_why() {
        let (b, entries) = demo_board();
        let mut e = entries[0].clone();
        e.score.as_mut().unwrap().partial = true;
        (e.images, e.conditions, e.scored, e.contestant) =
            (b.images / 2, false, false, BenchContestant::External);
        assert_eq!(
            partial_why(&e, &b),
            format!(
                "Partial: {} of {} images, unchanged only, confidences not used. It compares only loosely with complete entries.",
                int(e.images),
                int(b.images)
            )
        );

        let mut e = entries[0].clone();
        (e.images, e.conditions, e.conditions_run, e.scored) =
            (b.images, true, b.plan.conditions.len() as u32, true);
        for x in &mut e.score.as_mut().unwrap().axes {
            if matches!(x.axis, BenchAxis::Calibration | BenchAxis::Robustness) {
                x.value = None;
            }
        }
        assert_eq!(
            partial_reasons(&e, &b),
            [
                "calibration not measured (no detection on the unchanged images reached confidence 0.1)",
                "no condition answered whole"
            ]
        );
        e.score.as_mut().unwrap().axes.iter_mut().for_each(|x| x.value = Some(0.5));
        e.score.as_mut().unwrap().partial = true;
        assert_eq!(partial_reasons(&e, &b), ["some conditions left out"]);
    }

    #[test]
    fn only_the_default_plan_is_called_the_default_one() {
        use crate::api::BenchPlanCondition;
        let c = |id: &str, sev: &[u8], weight: f32| BenchPlanCondition {
            condition: id.into(),
            severities: sev.to_vec(),
            weight,
            why: None,
        };
        let plan = |conditions| BenchPlan { conditions, ..Default::default() };
        let says = |p: &BenchPlan, cat: Option<usize>| plan_intro(None, p, cat);
        let full = plan(vec![c("haze", &[1, 3, 5], 1.), c("jpeg", &[1, 3, 5], 1.)]);
        let own = plan(vec![c("haze", &[1, 5], 1.), c("sensor_noise", &[3], 1.)]);
        let haze = plan(vec![c("haze", &[1, 3, 5], 1.)]);
        assert!(says(&full, Some(2)).starts_with("The default plan"));
        for (p, cat) in [
            (&own, Some(12)),
            (&own, None),
            (&plan(vec![c("haze", &[1, 3, 5], 2.)]), None),
            (&full, Some(12)),
            (&haze, Some(12)),
        ] {
            assert!(says(p, cat).starts_with("Written by hand."));
        }
        assert_eq!((says(&haze, None), says(&full, None)), (SAME_WAY.into(), SAME_WAY.into()));
        assert!(
            says(&plan(vec![]), Some(12)).starts_with("No conditions")
                && says(&plan(vec![]), None).starts_with("No conditions")
        );
        assert!(plan_intro(Some("Designed by Claude"), &own, None).starts_with("Designed by Claude. Each"));
        let cat = MockBackend::new(4200, true).bench_catalog().unwrap();
        assert!(says(&cat.default_plan, Some(cat.default_plan.conditions.len())).starts_with("The default"));
    }

    #[test]
    fn score_axes_match_studio_while_the_total_stays_out_of_100() {
        assert_eq!(
            (axis_text(Some(0.834)), axis_text(None), axis_text(Some(1.2)), pct(0.5)),
            ("0.83".into(), "–".into(), "1.00".into(), "50%".into())
        );
        assert_eq!(axis_text(Some(f32::NAN)), "–");
        assert_eq!(score_text(83.4), "83.4");
    }

    #[test]
    fn equal_scores_share_a_rank_as_in_studio() {
        let (b, mut list) = demo_board();
        let mut twin = list[0].clone();
        twin.id = "be_twin".into();
        list.insert(1, twin);
        let r = ranks(&b, &list);
        assert_eq!((r[0], r[1], r[2]), (Some(1), Some(1), Some(3)));
        let mut part = list[0].clone();
        (part.id, part.score.as_mut().unwrap().partial) = ("be_part".into(), true);
        list.insert(1, part);
        assert_eq!(ranks(&b, &list)[1], Some(2));
        let shown: Vec<_> = [53.35, 53.30, 53.26, 53.2]
            .into_iter()
            .map(|t| {
                let mut e = list[0].clone();
                e.score.as_mut().unwrap().total = t;
                e
            })
            .collect();
        assert_eq!(
            shown.iter().map(|e| score_text(e.score.as_ref().unwrap().total)).collect::<Vec<_>>(),
            ["53.3", "53.3", "53.3", "53.2"]
        );
        assert_eq!(ranks(&b, &shown), [Some(1), Some(1), Some(1), Some(4)]);
    }

    #[test]
    fn a_loop_reads_from_its_teacher_to_its_last_graded_student() {
        let api = MockBackend::new(4200, true);
        let mut l = api
            .benches()
            .unwrap()
            .iter()
            .flat_map(|b| api.bench_loops(&b.id).unwrap())
            .find(|l| l.generations.first().is_some_and(|g| g.map50_95.is_some()))
            .unwrap();
        let teacher = l.generations[0].clone();
        let mut student = teacher.clone();
        (student.generation, student.map50_95) = (1, Some(0.));
        let never = crate::api::BenchGeneration { generation: 2, map50_95: None, ..student.clone() };
        l.generations = vec![teacher.clone(), student, never];
        let t = teacher.map50_95.unwrap();
        assert_eq!(loop_trend(&l), format!("mAP50-95 {} → 0.000", f3(t)));
        l.generations.truncate(1);
        assert_eq!(loop_trend(&l), format!("teacher mAP50-95 {}", f3(t)));
    }
}
