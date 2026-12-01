//! Sequence accelerators for Agent Labeling:
//! - Jump to Next Unlabeled (`U`)
//! - Duplicate Selected Box (`Ctrl+D`, avoiding conflict with `D` Draw-mode toggle)
//! - Copy Previous Frame Boxes (`P`, with proportional cross-resolution scaling and deduplication)

use folo_ui::Context;

use super::editor::{MIN_BOX_PX, PendingImageSwitch, clamp_box_coords};
use super::state::LabelImageFilter;
use crate::api::{BBox, LabelImage, LabelImageStatus};
use crate::app::FoloApp;
use crate::ui::{Tone, counted};

const DUP_TOLERANCE_PX: f32 = 0.15;

/// True when `im` still needs labels (`Pending` or `Failed`), matching `unlabeled_count`.
pub fn is_unlabeled_image(im: &LabelImage) -> bool {
    matches!(im.status, LabelImageStatus::Pending | LabelImageStatus::Failed)
}

/// Finds the next unlabeled image after `current_id` in the job sequence (wrapping around).
pub fn next_unlabeled_image_id(images: &[LabelImage], current_id: Option<&str>) -> Option<String> {
    if images.is_empty() {
        return None;
    }
    match current_id.and_then(|cid| images.iter().position(|im| im.id == cid)) {
        Some(cur) => (1..images.len())
            .map(|off| &images[(cur + off) % images.len()])
            .find(|im| is_unlabeled_image(im))
            .map(|im| im.id.clone()),
        None => images.iter().find(|im| is_unlabeled_image(im)).map(|im| im.id.clone()),
    }
}

/// Finds the nearest preceding labeled image with at least one box before `current_id`.
pub fn previous_labeled_frame<'a>(images: &'a [LabelImage], current_id: &str) -> Option<&'a LabelImage> {
    let cur = images.iter().position(|im| im.id == current_id)?;
    images[..cur].iter().rev().find(|im| im.status == LabelImageStatus::Labeled && !im.boxes.is_empty())
}

/// Computes a smart edge-aware offset duplicate of `orig` clamped inside `[0, img_w] × [0, img_h]`.
pub fn duplicate_box_coords(orig: BBox, img_w: f32, img_h: f32) -> Option<BBox> {
    if ![orig.x1, orig.y1, orig.x2, orig.y2, img_w, img_h].iter().all(|v| v.is_finite())
        || img_w < MIN_BOX_PX
        || img_h < MIN_BOX_PX
    {
        return None;
    }
    let (x1, x2) = (orig.x1.min(orig.x2).clamp(0.0, img_w), orig.x1.max(orig.x2).clamp(0.0, img_w));
    let (y1, y2) = (orig.y1.min(orig.y2).clamp(0.0, img_h), orig.y1.max(orig.y2).clamp(0.0, img_h));
    if (x2 - x1) < MIN_BOX_PX || (y2 - y1) < MIN_BOX_PX {
        return None;
    }
    let delta = (img_w.min(img_h) * 0.025).clamp(8.0, 24.0);
    let shift_axis = |lo: f32, hi: f32, limit: f32| {
        if hi + delta <= limit {
            (lo + delta, hi + delta)
        } else if lo - delta >= 0.0 {
            (lo - delta, hi - delta)
        } else if limit - hi >= 1.0 {
            (lo + (limit - hi), limit)
        } else if lo >= 1.0 {
            (0.0, hi - lo)
        } else {
            (lo, hi)
        }
    };
    let (nx1, nx2) = shift_axis(x1, x2, img_w);
    let (ny1, ny2) = shift_axis(y1, y2, img_h);
    let (cx1, cy1, cx2, cy2) = clamp_box_coords((nx1, ny1), (nx2, ny2), img_w, img_h)?;
    Some(BBox { class: orig.class, x1: cx1, y1: cy1, x2: cx2, y2: cy2 })
}

fn boxes_near_duplicate(a: BBox, b: BBox) -> bool {
    a.class == b.class
        && (a.x1 - b.x1).abs() <= DUP_TOLERANCE_PX
        && (a.y1 - b.y1).abs() <= DUP_TOLERANCE_PX
        && (a.x2 - b.x2).abs() <= DUP_TOLERANCE_PX
        && (a.y2 - b.y2).abs() <= DUP_TOLERANCE_PX
}

/// Scales `src_boxes` from `src_dims` to `dst_dims`, clamps them to image bounds, drops boxes
/// smaller than `MIN_BOX_PX` or with out-of-range classes, and skips exact duplicates.
pub fn copy_scaled_boxes(
    src_boxes: &[BBox],
    src_dims: (u32, u32),
    dst_dims: (u32, u32),
    existing: &[BBox],
    num_classes: usize,
) -> Vec<BBox> {
    let (dw, dh) = (dst_dims.0.max(1) as f32, dst_dims.1.max(1) as f32);
    let sx = if src_dims.0 == dst_dims.0 { 1.0 } else { dw / src_dims.0.max(1) as f32 };
    let sy = if src_dims.1 == dst_dims.1 { 1.0 } else { dh / src_dims.1.max(1) as f32 };
    let mut added: Vec<BBox> = Vec::new();
    for &b in src_boxes {
        if num_classes > 0 && (b.class as usize) >= num_classes {
            continue;
        }
        let Some((x1, y1, x2, y2)) = clamp_box_coords((b.x1 * sx, b.y1 * sy), (b.x2 * sx, b.y2 * sy), dw, dh)
        else {
            continue;
        };
        let cand = BBox { class: b.class, x1, y1, x2, y2 };
        if !existing.iter().chain(&added).any(|&e| boxes_near_duplicate(e, cand)) {
            added.push(cand);
        }
    }
    added
}

impl FoloApp {
    /// Jumps to the next unlabeled (`Pending` or `Failed`) image in `job_id`'s sequence (`U`).
    pub fn request_jump_next_unlabeled(&mut self, job_id: &str, cx: &mut Context<Self>) {
        if self.label.mutating {
            return;
        }
        let Some(all) = self.label.images.get(job_id).and_then(|l| l.ready()).cloned() else { return };
        if all.is_empty() {
            return;
        }
        let active_id = self.active_label_image_id(job_id);
        if let Some(target_id) = next_unlabeled_image_id(&all, active_id.as_deref()) {
            let clear_filters =
                !self.current_filtered_label_images(job_id).iter().any(|im| im.id == target_id);
            if !self.guard_dirty_switch(
                PendingImageSwitch::JumpToImage { image_id: target_id.clone(), clear_filters },
                cx,
            ) {
                self.jump_to_label_image(job_id, target_id, clear_filters, cx);
            }
            return;
        }
        if let Some(cur_im) = active_id.as_deref().and_then(|cid| all.iter().find(|im| im.id == cid))
            && is_unlabeled_image(cur_im)
        {
            self.toast(
                Tone::Info,
                "Already on the only unlabeled image",
                Some(format!("{} is the last remaining unlabeled image.", cur_im.file).into()),
                cx,
            );
        } else if all.iter().any(|im| im.status == LabelImageStatus::Labeling) {
            self.toast(
                Tone::Info,
                "No pending images",
                Some("Remaining images are currently being labeled by the agent.".into()),
                cx,
            );
        } else {
            self.toast(
                Tone::Success,
                "All images are labeled",
                Some(
                    format!("All {} in this job have labels.", counted(all.len() as u64, "image", "images"))
                        .into(),
                ),
                cx,
            );
        }
    }

    pub(super) fn jump_to_label_image(
        &mut self,
        job_id: &str,
        image_id: String,
        clear_filters: bool,
        cx: &mut Context<Self>,
    ) {
        if clear_filters {
            self.label.img_filter = LabelImageFilter::All;
            self.label.class_filter = None;
        }
        let target_file = self.label_image_by_id(job_id, &image_id).map(|im| im.file.clone());
        self.select_label_image(image_id, cx);
        if clear_filters && let Some(file) = target_file {
            self.toast(
                Tone::Info,
                "Switched filter to All",
                Some(format!("Jumped to unlabeled image {file}.").into()),
                cx,
            );
        }
    }

    /// Duplicates the currently selected box on `image_id` with smart edge-aware offset (`Ctrl+D`).
    pub fn duplicate_selected_label_box(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some((sel, im)) = self.prepare_selected_box(job_id, image_id, "duplicating", cx) else { return };
        let (w, h) = (im.width.max(1) as f32, im.height.max(1) as f32);
        if let Some(new_idx) = self.label.editor.duplicate_box(sel.index, w, h) {
            self.select_draft_box(image_id, new_idx, cx);
        }
    }

    /// Copies boxes from the nearest preceding labeled image onto `image_id` (`P`).
    pub fn copy_prev_frame_label_boxes(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some(im) = self.prepare_editable_image(job_id, image_id, cx) else { return };
        let Some(all) = self.label.images.get(job_id).and_then(|l| l.ready()).cloned() else { return };
        let Some(cur_idx) = all.iter().position(|i| i.id == image_id) else { return };
        if cur_idx == 0 {
            self.toast(
                Tone::Info,
                "No previous frame",
                Some("This is the first image in the job sequence.".into()),
                cx,
            );
            return;
        }
        let Some(prev) = previous_labeled_frame(&all, image_id) else {
            self.toast(
                Tone::Info,
                "No previous labeled boxes",
                Some("No earlier labeled image in this sequence has boxes to copy.".into()),
                cx,
            );
            return;
        };
        let n_classes = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        let added = copy_scaled_boxes(
            &prev.boxes,
            (prev.width, prev.height),
            (im.width, im.height),
            &self.label.editor.draft,
            n_classes,
        );
        if added.is_empty() {
            let (title, body) = if self.label.editor.draft.is_empty() {
                (
                    "No compatible boxes to copy",
                    format!(
                        "Boxes from {} were too small after scaling or outside this job's classes.",
                        prev.file
                    ),
                )
            } else {
                ("Boxes already present", format!("All boxes from {} are already on this image.", prev.file))
            };
            self.toast(Tone::Info, title, Some(body.into()), cx);
            return;
        }
        let count = self.label.editor.add_boxes_atomic(added);
        if count > 0 {
            let new_idx = self.label.editor.draft.len() - 1;
            let detail = if (prev.width, prev.height) != (im.width, im.height) {
                format!("From {} ({}×{} → {}×{})", prev.file, prev.width, prev.height, im.width, im.height)
            } else {
                format!("From {}", prev.file)
            };
            self.select_draft_box(image_id, new_idx, cx);
            self.toast(
                Tone::Success,
                format!("Copied {}", counted(count as u64, "box", "boxes")),
                Some(detail.into()),
                cx,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::LabelSource;

    fn img(id: &str, status: LabelImageStatus, w: u32, h: u32, boxes: Vec<BBox>) -> LabelImage {
        LabelImage {
            id: id.into(),
            file: format!("{id}.jpg"),
            width: w,
            height: h,
            status,
            boxes,
            source: (status == LabelImageStatus::Labeled).then_some(LabelSource::Agent),
            error: None,
            reviewed: false,
        }
    }

    #[test]
    fn duplicate_box_coords_offsets_cleanly_and_flips_at_image_edges() {
        let b = BBox { class: 1, x1: 100.0, y1: 80.0, x2: 200.0, y2: 160.0 };
        assert_eq!(
            duplicate_box_coords(b, 640.0, 480.0).unwrap(),
            BBox { class: 1, x1: 112.0, y1: 92.0, x2: 212.0, y2: 172.0 }
        );
        let corner = BBox { class: 2, x1: 535.0, y1: 395.0, x2: 635.0, y2: 475.0 };
        let dup_corner = duplicate_box_coords(corner, 640.0, 480.0).unwrap();
        assert_eq!(dup_corner, BBox { class: 2, x1: 523.0, y1: 383.0, x2: 623.0, y2: 463.0 });
        assert!(
            dup_corner.x1 >= 0.0 && dup_corner.x2 <= 640.0 && dup_corner.y1 >= 0.0 && dup_corner.y2 <= 480.0
        );
        let full = BBox { class: 0, x1: 0.0, y1: 0.0, x2: 640.0, y2: 480.0 };
        assert_eq!(duplicate_box_coords(full, 640.0, 480.0).unwrap(), full);
        assert_eq!(
            duplicate_box_coords(BBox { class: 0, x1: f32::NAN, y1: 0.0, x2: 50.0, y2: 50.0 }, 640.0, 480.0),
            None
        );
        assert_eq!(
            duplicate_box_coords(BBox { class: 0, x1: 10.0, y1: 10.0, x2: 12.0, y2: 50.0 }, 640.0, 480.0),
            None
        );
    }

    #[test]
    fn copy_scaled_boxes_handles_cross_resolution_clamping_and_dedup() {
        let src = vec![
            BBox { class: 0, x1: 64.0, y1: 48.0, x2: 320.0, y2: 240.0 },
            BBox { class: 1, x1: 10.0, y1: 10.0, x2: 16.0, y2: 16.0 },
            BBox { class: 5, x1: 100.0, y1: 100.0, x2: 200.0, y2: 200.0 },
            BBox { class: 0, x1: 64.0, y1: 48.0, x2: 320.0, y2: 240.0 },
        ];
        let up = copy_scaled_boxes(&src, (640, 480), (1280, 960), &[], 2);
        assert_eq!(
            up,
            vec![
                BBox { class: 0, x1: 128.0, y1: 96.0, x2: 640.0, y2: 480.0 },
                BBox { class: 1, x1: 20.0, y1: 20.0, x2: 32.0, y2: 32.0 },
            ]
        );
        let down = copy_scaled_boxes(&src, (640, 480), (320, 240), &[], 2);
        assert_eq!(down, vec![BBox { class: 0, x1: 32.0, y1: 24.0, x2: 160.0, y2: 120.0 }]);
        assert!(copy_scaled_boxes(&src, (640, 480), (320, 240), &down, 2).is_empty());
    }

    #[test]
    fn next_unlabeled_and_previous_labeled_frame_helpers() {
        let b0 = BBox { class: 0, x1: 10.0, y1: 10.0, x2: 80.0, y2: 80.0 };
        let list = vec![
            img("i0", LabelImageStatus::Pending, 640, 480, vec![]),
            img("i1", LabelImageStatus::Labeled, 640, 480, vec![b0]),
            img("i2", LabelImageStatus::Labeled, 640, 480, vec![]),
            img("i3", LabelImageStatus::Failed, 640, 480, vec![]),
            img("i4", LabelImageStatus::Pending, 640, 480, vec![]),
        ];
        assert_eq!(next_unlabeled_image_id(&list, Some("i1")).as_deref(), Some("i3"));
        assert_eq!(next_unlabeled_image_id(&list, Some("i3")).as_deref(), Some("i4"));
        assert_eq!(next_unlabeled_image_id(&list, Some("i4")).as_deref(), Some("i0"));
        assert_eq!(previous_labeled_frame(&list, "i3").map(|im| im.id.as_str()), Some("i1"));
        assert_eq!(previous_labeled_frame(&list, "i0"), None);
        assert_eq!(previous_labeled_frame(&list, "i1"), None);
        let all_done = vec![img("a", LabelImageStatus::Labeled, 640, 480, vec![b0])];
        assert_eq!(next_unlabeled_image_id(&all_done, Some("a")), None);
    }
}
