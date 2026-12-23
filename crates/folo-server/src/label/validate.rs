//! Checks of what clients send: names, class lists, instructions and notes, model names and drawn boxes.

use std::collections::HashSet;

use folo_api::{BBox, LabelImageProvenance};

use crate::error::Result;

use super::{MAX_CLASS_CHARS, MAX_CLASSES, MAX_MODEL_CHARS, MAX_NAME_CHARS, invalid, prompt};

const MAX_CLIP_CHARS: usize = 200;
const MAX_PROVENANCE_MODEL_CHARS: usize = 120;
const MAX_REASON_CHARS: usize = 48;
const MAX_REASONS: usize = 16;
const MAX_DETAIL_CHARS: usize = 500;

pub(crate) fn check_model(model: Option<&str>) -> Result<Option<String>> {
    let model = model.map(str::trim).filter(|m| !m.is_empty());
    if let Some(m) = model
        && (m.chars().count() > MAX_MODEL_CHARS
            || !m.chars().all(|c| c.is_ascii_alphanumeric() || "._:/-[]".contains(c)))
    {
        return Err(invalid(format!(
            "model must be at most {MAX_MODEL_CHARS} characters of A-Z a-z 0-9 . _ : / - [ ]"
        )));
    }
    Ok(model.map(str::to_string))
}

pub(crate) fn check_name(name: &str) -> Result<String> {
    let name = name.trim();
    if name.is_empty() {
        return Err(invalid("name must not be empty"));
    }
    if name.chars().any(char::is_control) {
        return Err(invalid("name must not contain line breaks or other control characters"));
    }
    if name.chars().count() > MAX_NAME_CHARS {
        return Err(invalid(format!("name must be at most {MAX_NAME_CHARS} characters")));
    }
    Ok(name.to_string())
}

pub(super) fn check_classes(classes: &[String]) -> Result<Vec<String>> {
    if classes.is_empty() || classes.len() > MAX_CLASSES {
        return Err(invalid(format!("classes must have 1 to {MAX_CLASSES} names")));
    }
    let mut seen = HashSet::new();
    classes
        .iter()
        .map(|class| {
            let class = class.trim();
            if class.is_empty() {
                Err(invalid("classes must not have an empty name"))
            } else if class.chars().count() > MAX_CLASS_CHARS {
                Err(invalid(format!("class '{class}' is longer than {MAX_CLASS_CHARS} characters")))
            } else if class.contains([',', ':']) || class.chars().any(char::is_control) {
                Err(invalid(format!(
                    "class '{}' must not contain a comma, a colon, a line break or another control character",
                    class.escape_debug()
                )))
            } else if !seen.insert(class.to_lowercase()) {
                Err(invalid(format!("class '{class}' is listed twice (names are compared without case)")))
            } else {
                Ok(class.to_string())
            }
        })
        .collect()
}

pub(crate) fn check_text(what: &str, text: &str, max: usize) -> Result<String> {
    if text.chars().count() > max {
        return Err(invalid(format!("{what} must be at most {max} characters")));
    }
    Ok(text.trim().to_string())
}

/// Clamps a finite box to `(width, height)`, normalizing corners; returns `None` if < 1 px on either axis.
pub(crate) fn clip_box(b: &BBox, (width, height): (u32, u32)) -> Option<BBox> {
    let (w, h) = (width as f32, height as f32);
    let (x1, x2) = (b.x1.min(b.x2).clamp(0.0, w), b.x1.max(b.x2).clamp(0.0, w));
    let (y1, y2) = (b.y1.min(b.y2).clamp(0.0, h), b.y1.max(b.y2).clamp(0.0, h));
    (x2 - x1 >= 1.0 && y2 - y1 >= 1.0).then_some(BBox { class: b.class, x1, y1, x2, y2 })
}

pub(super) fn check_boxes(boxes: &[BBox], classes: usize, size: (u32, u32)) -> Result<Vec<BBox>> {
    if boxes.len() > prompt::MAX_BOXES {
        return Err(invalid(format!("an image takes at most {} boxes", prompt::MAX_BOXES)));
    }
    boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if b.class as usize >= classes {
                return Err(invalid(format!(
                    "boxes[{i}]: class {} is not one of the job's {classes}",
                    b.class
                )));
            }
            if ![b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()) {
                return Err(invalid(format!("boxes[{i}]: coordinates must be finite numbers")));
            }
            clip_box(b, size).ok_or_else(|| {
                invalid(format!(
                    "boxes[{i}]: less than a pixel of it is inside the {}x{} image",
                    size.0, size.1
                ))
            })
        })
        .collect()
}

pub(super) fn check_clip_name(field: &str, raw: &str) -> Result<String> {
    let clip = raw.trim();
    if clip.is_empty() {
        return Err(invalid(format!("{field} must not be empty")));
    }
    if clip.chars().any(char::is_control) {
        return Err(invalid(format!("{field} must not contain control characters")));
    }
    if clip.chars().count() > MAX_CLIP_CHARS {
        return Err(invalid(format!("{field} must be at most {MAX_CLIP_CHARS} characters")));
    }
    Ok(clip.to_string())
}

fn check_opt_label(field: &str, raw: Option<String>, max: usize) -> Result<Option<String>> {
    let Some(s) = raw else { return Ok(None) };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().any(char::is_control) {
        return Err(invalid(format!("{field} must not contain control characters")));
    }
    if trimmed.chars().count() > max {
        return Err(invalid(format!("{field} must be at most {max} characters")));
    }
    Ok(Some(trimmed.to_string()))
}

pub(super) fn check_provenance(p: LabelImageProvenance) -> Result<LabelImageProvenance> {
    let clip = check_clip_name("provenance.clip", &p.clip)?;
    let model_id = check_opt_label("provenance.model_id", p.model_id, MAX_PROVENANCE_MODEL_CHARS)?;
    let model_name = check_opt_label("provenance.model_name", p.model_name, MAX_PROVENANCE_MODEL_CHARS)?;
    let compare_model_id =
        check_opt_label("provenance.compare_model_id", p.compare_model_id, MAX_PROVENANCE_MODEL_CHARS)?;
    let compare_model_name =
        check_opt_label("provenance.compare_model_name", p.compare_model_name, MAX_PROVENANCE_MODEL_CHARS)?;
    let detail = check_opt_label("provenance.detail", p.detail, MAX_DETAIL_CHARS)?;
    if p.reasons.len() > MAX_REASONS {
        return Err(invalid(format!("provenance.reasons accepts at most {MAX_REASONS} entries")));
    }
    let mut seen_reasons = HashSet::new();
    let mut reasons = Vec::with_capacity(p.reasons.len());
    for raw in p.reasons {
        let r = raw.trim();
        if r.is_empty()
            || r.chars().count() > MAX_REASON_CHARS
            || !r.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        {
            return Err(invalid(format!(
                "provenance.reasons entries must be 1..={MAX_REASON_CHARS} characters of A-Z a-z 0-9 _ -"
            )));
        }
        if seen_reasons.insert(r.to_string()) {
            reasons.push(r.to_string());
        }
    }
    if let Some(score) = p.score
        && !score.is_finite()
    {
        return Err(invalid("provenance.score must be a finite number"));
    }
    let dhash = match p.dhash {
        Some(raw) => {
            let h = raw.trim().to_ascii_lowercase();
            if h.len() != 16 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(invalid("provenance.dhash must be 16 hexadecimal characters"));
            }
            Some(h)
        }
        None => None,
    };
    Ok(LabelImageProvenance {
        clip,
        timestamp_ms: p.timestamp_ms,
        frame_index: p.frame_index,
        model_id,
        model_name,
        compare_model_id,
        compare_model_name,
        reasons,
        detail,
        score: p.score,
        dhash,
        proposed_boxes: p.proposed_boxes,
        split_hint: p.split_hint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_classes_and_boxes_are_checked() {
        assert_eq!(check_name("  street  ").unwrap(), "street");
        assert!(check_name(" ").is_err() && check_name(&"x".repeat(MAX_NAME_CHARS + 1)).is_err());
        assert!(check_name("street\npath: D:/other").is_err() && check_name("a\tb").is_err());

        let classes =
            |names: &[&str]| check_classes(&names.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(classes(&[" car ", "Traffic light"]).unwrap(), ["car", "Traffic light"]);
        for bad in [&[][..], &["car", "Car"], &["a,b"], &["a: b"], &[""], &["a\nb"], &["a\u{7}b"]] {
            assert_eq!(classes(bad).unwrap_err().body.code, "invalid_body", "{bad:?}");
        }
        let many: Vec<String> = (0..=MAX_CLASSES).map(|i| format!("c{i}")).collect();
        assert!(check_classes(&many).is_err() && check_classes(&many[..MAX_CLASSES]).is_ok());

        let b = |class, x1, y1, x2, y2| BBox { class, x1, y1, x2, y2 };
        assert_eq!(
            check_boxes(&[b(1, 90.0, 40.0, -5.0, 10.0), b(0, 0.0, 0.0, 500.0, 500.0)], 2, (100, 50)).unwrap(),
            [b(1, 0.0, 10.0, 90.0, 40.0), b(0, 0.0, 0.0, 100.0, 50.0)]
        );
        for bad in [b(2, 0.0, 0.0, 9.0, 9.0), b(0, f32::NAN, 0.0, 9.0, 9.0), b(0, 100.0, 0.0, 150.0, 9.0)] {
            let e = check_boxes(&[bad], 2, (100, 50)).unwrap_err();
            assert!(e.body.code == "invalid_body" && e.body.message.starts_with("boxes[0]"), "{e}");
        }

        let prov = check_provenance(LabelImageProvenance {
            clip: "  game.mp4  ".into(),
            timestamp_ms: Some(12_500),
            frame_index: Some(300),
            model_id: Some(" m_base ".into()),
            model_name: Some("  ".into()),
            compare_model_id: None,
            compare_model_name: None,
            reasons: vec!["uncertain".into(), "disappeared".into(), "uncertain".into()],
            detail: Some("  low margin ".into()),
            score: Some(0.82),
            dhash: Some("0123456789ABCDEF".into()),
            proposed_boxes: Some(2),
            split_hint: Some(folo_api::Split::Train),
        })
        .unwrap();
        assert_eq!(prov.clip, "game.mp4");
        assert_eq!(prov.model_id.as_deref(), Some("m_base"));
        assert_eq!(prov.model_name, None);
        assert_eq!(prov.reasons, ["uncertain", "disappeared"]);
        assert_eq!(prov.detail.as_deref(), Some("low margin"));
        assert_eq!(prov.dhash.as_deref(), Some("0123456789abcdef"));

        assert!(check_provenance(LabelImageProvenance { clip: " ".into(), ..prov.clone() }).is_err());
        assert!(check_provenance(LabelImageProvenance { score: Some(f32::NAN), ..prov.clone() }).is_err());
        assert!(
            check_provenance(LabelImageProvenance { dhash: Some("xyz".into()), ..prov.clone() }).is_err()
        );
        assert!(
            check_provenance(LabelImageProvenance { dhash: Some("+0123456789abcde".into()), ..prov.clone() })
                .is_err()
        );
        assert!(
            check_provenance(LabelImageProvenance { reasons: vec!["bad reason!".into()], ..prov }).is_err()
        );
    }
}
