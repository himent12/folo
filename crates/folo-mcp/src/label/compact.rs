//! Compact labeling result projections and image-to-view pixel box conversions ([`PxBox`]).

use folo_api::{
    BBox, LabelAgent, LabelImage, LabelImagesAdded, LabelJob, LogLevel, LogLine, label_box_revision,
};

use crate::tools::short;
use crate::types::label::*;

const SUMMARY_CLASSES: usize = 100;
const SKIPPED_FIRST: usize = 5;
const SHORT_CLASS: usize = 12;
/// Most boxes a view (or a saved edit) lists; the image draws them all.
pub const VIEW_BOXES: usize = 300;

/// `[width, height]` of a view whose long side is at most `size` (never upscaled).
pub fn frame(width: u32, height: u32, size: u32) -> [u32; 2] {
    let (width, height) = (width.max(1), height.max(1));
    let long = width.max(height);
    if long <= size {
        return [width, height];
    }
    let side = |v: u32| ((v as f64 * size as f64 / long as f64).round() as u32).clamp(1, size);
    if width >= height { [size, side(height)] } else { [side(width), size] }
}

/// Unrounded box corners in pixels of `frame` (for drawing).
pub fn view_corners(b: &BBox, (width, height): (u32, u32), frame: [u32; 2]) -> [f32; 4] {
    let (sx, sy) = (frame[0] as f32 / width.max(1) as f32, frame[1] as f32 / height.max(1) as f32);
    [b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy]
}

/// Stored box as a rounded [`PxBox`] clamped inside `frame`.
pub fn to_view(b: &BBox, size: (u32, u32), frame: [u32; 2]) -> PxBox {
    let [x1, y1, x2, y2] = view_corners(b, size, frame);
    let px = |v: f32, side: u32| v.round().clamp(0.0, side as f32) as u32;
    [b.class, px(x1, frame[0]), px(y1, frame[1]), px(x2, frame[0]), px(y2, frame[1])]
}

/// [`PxBox`] of `frame` converted back to stored pixels of a `width` × `height` image.
pub fn from_view(p: &PxBox, (width, height): (u32, u32), frame: [u32; 2]) -> BBox {
    let (sx, sy) = (width as f64 / frame[0].max(1) as f64, height as f64 / frame[1].max(1) as f64);
    BBox {
        class: p[0],
        x1: (p[1] as f64 * sx) as f32,
        y1: (p[2] as f64 * sy) as f32,
        x2: (p[3] as f64 * sx) as f32,
        y2: (p[4] as f64 * sy) as f32,
    }
}

pub(crate) fn agent(a: LabelAgent) -> LabelAgentSummary {
    LabelAgentSummary {
        id: a.id,
        available: a.available,
        version: a.version,
        models: a.models.into_iter().map(|m| m.id).collect(),
        default_model: a.default_model,
        default_effort: a.default_effort,
        hint: a.hint,
    }
}

pub(crate) fn job(j: LabelJob) -> LabelJobSummary {
    LabelJobSummary {
        id: j.id,
        name: short(&j.name, 128),
        status: j.status,
        classes: j.classes.iter().take(SUMMARY_CLASSES).map(|c| short(c, 64)).collect(),
        counts: j.counts,
        dataset_id: j.dataset_id,
    }
}

pub(crate) fn added(job_id: &str, adds: &[LabelImagesAdded], images: u64) -> LabelImagesAddedResult {
    let skipped = adds.iter().flat_map(|a| &a.skipped);
    LabelImagesAddedResult {
        job_id: job_id.to_string(),
        images,
        added: adds.iter().map(|a| a.added.len() as u64).sum(),
        skipped: skipped.clone().count() as u64,
        skipped_first: skipped
            .take(SKIPPED_FIRST)
            .map(|s| folo_api::SkippedImage { file: short(&s.file, 200), reason: short(&s.reason, 200) })
            .collect(),
    }
}

pub(crate) fn image_summary(i: &LabelImage, boxes: bool) -> LabelImageSummary {
    let f = frame(i.width, i.height, DEFAULT_VIEW_SIZE);
    LabelImageSummary {
        id: i.id.clone(),
        file: short(&i.file, 128),
        status: i.status,
        num_boxes: i.boxes.len() as u32,
        source: i.source,
        reviewed: i.reviewed,
        error: i.error.as_deref().map(|e| short(e, 300)),
        size: boxes.then_some(f),
        revision: boxes.then(|| label_box_revision(&i.boxes)),
        boxes: boxes.then(|| i.boxes.iter().map(|b| to_view(b, (i.width, i.height), f)).collect()),
    }
}

pub(crate) fn image_view(i: &LabelImage, frame: [u32; 2], from: u32) -> LabelImageView {
    let from = from.max(1);
    let boxes = i
        .boxes
        .iter()
        .skip(from as usize - 1)
        .take(VIEW_BOXES)
        .map(|b| to_view(b, (i.width, i.height), frame))
        .collect();
    LabelImageView {
        id: i.id.clone(),
        file: short(&i.file, 128),
        size: frame,
        status: i.status,
        source: i.source,
        reviewed: i.reviewed,
        error: i.error.as_deref().map(|e| short(e, 300)),
        revision: label_box_revision(&i.boxes),
        num_boxes: i.boxes.len() as u32,
        from,
        boxes,
    }
}

pub(crate) fn log_line(l: &LogLine) -> String {
    let message = short(&l.message, 300);
    match l.level {
        LogLevel::Warn => format!("warn: {message}"),
        LogLevel::Error => format!("error: {message}"),
        _ => message,
    }
}

/// Companion text beside a view, fitting within `budget` bytes (truncates boxes, never paging or classes).
pub fn view_text(
    job_id: &str,
    v: &LabelImageView,
    classes: &[String],
    to_review: u64,
    budget: usize,
) -> String {
    let source = match v.source {
        Some(folo_api::LabelSource::Agent) => " by an agent",
        Some(folo_api::LabelSource::Manual) => " by hand",
        None => "",
    };
    let review = if v.reviewed { "reviewed" } else { "not reviewed" };
    let [w, h] = v.size;
    let mut text = format!(
        "{job_id} image {} ({}): {}{source}, {review}; {to_review} left to review.\nView {w}x{h} px, ticks every \
         {} px; boxes are [class, x1, y1, x2, y2] in these pixels; revision {}.",
        v.id,
        v.file,
        v.status.as_str(),
        super::view::tick_step(w.max(h)),
        v.revision
    );
    if let Some(e) = &v.error {
        text.push_str(&format!("\nLast agent call failed: {e}."));
    }
    let classes_line = class_line(classes, budget / 4);
    let numeric_collision =
        classes.iter().enumerate().any(|(i, c)| c.trim().parse::<u32>().is_ok_and(|n| n as usize != i));
    let by_name = !numeric_collision && classes.iter().all(|c| c.len() <= SHORT_CLASS);
    let (mut lines, mut listed) = (String::new(), 0u64);
    if v.num_boxes == 0 && v.from <= 1 {
        lines.push_str("\nNo boxes.");
    } else if v.boxes.is_empty() {
        lines.push_str(&format!(
            "\nNo boxes from number {}: the image has {} now (revision {}). If you were paging another revision, \
             its boxes changed; view again with from: 1.",
            v.from, v.num_boxes, v.revision
        ));
    } else {
        let room = budget.saturating_sub(text.len() + classes_line.len() + 120);
        lines.push_str(if by_name {
            "\nBoxes (n class x1,y1,x2,y2):"
        } else {
            "\nBoxes (n class-index x1,y1,x2,y2):"
        });
        for (i, b) in v.boxes.iter().enumerate() {
            let class = match classes.get(b[0] as usize) {
                Some(name) if by_name => name.as_str(),
                _ => "",
            };
            let line = if class.is_empty() {
                format!("\n{} {} {},{},{},{}", v.from as usize + i, b[0], b[1], b[2], b[3], b[4])
            } else {
                format!("\n{} {class} {},{},{},{}", v.from as usize + i, b[1], b[2], b[3], b[4])
            };
            if lines.len() + line.len() > room {
                break;
            }
            lines.push_str(&line);
            listed += 1;
        }
    }
    text.push_str(&lines);
    if listed > 0 {
        let last = v.from as u64 + listed - 1;
        if v.from > 1 || last < v.num_boxes as u64 {
            text.push_str(&format!("\n(boxes {}-{last} of {}", v.from, v.num_boxes));
            if last < v.num_boxes as u64 {
                text.push_str(&format!("; view again with from: {} for the next", last + 1));
            }
            text.push(')');
        }
    }
    text.push_str(&classes_line);
    text
}

fn class_line(classes: &[String], budget: usize) -> String {
    let mut line = String::from("\nClasses:");
    for (i, c) in classes.iter().enumerate() {
        let entry = format!("{} {i} {}", if i == 0 { "" } else { "," }, short(c, 64));
        if line.len() + entry.len() + 60 > budget {
            line.push_str(&format!(" ... and {} more (the `classes` of the result)", classes.len() - i));
            break;
        }
        line.push_str(&entry);
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_scale_the_long_side_and_never_upscale() {
        assert_eq!(frame(1920, 1080, 1024), [1024, 576]);
        assert_eq!(frame(1080, 1920, 1024), [576, 1024]);
        assert_eq!(frame(640, 480, 1024), [640, 480]);
        assert_eq!(frame(5000, 3, 1024), [1024, 1]);
    }

    #[test]
    fn boxes_round_trip_through_view_pixels() {
        let (size, f) = ((1920, 1080), frame(1920, 1080, 1024));
        let p = to_view(&BBox { class: 2, x1: 192.0, y1: 54.0, x2: 1919.4, y2: 1080.0 }, size, f);
        assert_eq!(p, [2, 102, 29, 1024, 576]);
        let back = from_view(&p, size, f);
        assert_eq!((back.class, back.x1, back.y1, back.x2, back.y2), (2, 191.25, 54.375, 1920.0, 1080.0));
        let out = to_view(&BBox { class: 0, x1: -5.0, y1: 0.0, x2: 5000.0, y2: 1.0 }, (100, 100), [100, 100]);
        assert_eq!(out, [0, 0, 0, 100, 1]);
    }

    fn view(num_boxes: u32, from: u32) -> LabelImageView {
        LabelImageView {
            id: "7".into(),
            file: "a.jpg".into(),
            size: [1024, 1024],
            status: folo_api::LabelImageStatus::Labeled,
            source: None,
            reviewed: false,
            error: None,
            revision: "n-x".into(),
            num_boxes,
            from,
            boxes: (from..=num_boxes).take(VIEW_BOXES).map(|k| [0, k, k, k + 10, k + 10]).collect(),
        }
    }

    #[test]
    fn view_text_keeps_the_paging_line_and_the_classes_within_its_budget() {
        let classes: Vec<String> = (0..500).map(|i| format!("a-rather-long-class-name-{i}")).collect();
        let t = view_text("lj_1", &view(1000, 1), &classes, 3, 4000);
        assert!(
            t.len() <= 4000 && t.contains("; view again with from: ") && t.contains("\n1 0 1,1,11,11\n"),
            "{t}"
        );
        assert!(
            t.contains("\nClasses: 0 a-rather-long-class-name-0,") && t.contains("more (the `classes`"),
            "{t}"
        );
        let next: u32 = t.split("from: ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        assert!(t.contains(&format!("\n{} 0 ", next - 1)) && !t.contains(&format!("\n{next} 0 ")), "{t}");
        assert!(
            view_text("lj_1", &view(2, 1), &["car".into()], 0, 4000)
                .ends_with("\n2 car 2,2,12,12\nClasses: 0 car")
        );
    }

    #[test]
    fn a_view_past_the_last_box_says_to_start_again() {
        let t = view_text("lj_1", &view(5, 9), &["car".into()], 0, 16_000);
        assert!(
            t.contains("No boxes from number 9: the image has 5 now (revision n-x)")
                && t.contains("view again with from: 1.")
                && !t.contains("(boxes"),
            "{t}"
        );
        assert!(
            view_text("lj_1", &view(0, 301), &["car".into()], 0, 16_000)
                .contains("No boxes from number 301: the image has 0 now")
        );
    }

    #[test]
    fn view_text_uses_class_indices_when_a_numeric_class_name_collides() {
        let mut v = view(1, 1);
        v.boxes = vec![[1, 2, 2, 20, 20]];
        assert!(
            view_text("lj_1", &v, &["circle".into(), "0".into()], 1, 4000)
                .contains("\nBoxes (n class-index x1,y1,x2,y2):\n1 1 2,2,20,20\n")
        );
        assert!(
            view_text("lj_1", &v, &["0".into(), "1".into()], 1, 4000)
                .contains("\nBoxes (n class x1,y1,x2,y2):\n1 1 2,2,20,20\n")
        );
    }
}
