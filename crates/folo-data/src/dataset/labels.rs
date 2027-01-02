//! YOLO label text parsing (boxes and segment polygons).

use crate::bbox::BBox;
use std::collections::HashSet;

crate::pub_structs! {
    #[derive(Debug, Default)]
    pub(crate) struct ParsedLabels {
        pub boxes: Vec<BBox>, pub warnings: Vec<String>,
        pub raw_lines: usize => "Total non-empty lines parsed from the label file (including dropped degenerate/duplicate lines).",
        pub dropped_indices: Vec<usize> => "Zero-based indices (in `0..raw_lines`, strictly increasing) of lines dropped as degenerate or duplicate.",
    }
}

/// Class ids at or above this are rejected.
pub(crate) const MAX_CLASSES: usize = 65_536;
const COORD_TOLERANCE: f32 = 0.01;
const ROUNDING_SLACK: f32 = 1e-5;
/// Box count at which duplicate detection switches from linear scan to a hash set.
pub(crate) const DEDUP_HASH_THRESHOLD: usize = 32;

/// Exact hashable key for a finite [`BBox`] (`-0.0` canonicalised to `+0.0`).
pub(crate) type BoxKey = (u32, u32, u32, u32, u32);

crate::short_fns! {
    #[inline] fn canon_f32(v: f32) -> u32 => { if v == 0.0 { 0 } else { v.to_bits() } };
    #[inline] pub(crate) fn box_key(b: &BBox) -> BoxKey => (b.class, canon_f32(b.cx), canon_f32(b.cy), canon_f32(b.w), canon_f32(b.h)) => "Canonical hash key matching [`BBox`]'s `PartialEq` for finite boxes.";
}

crate::pub_structs! {
    /// Linear-to-hash-set exact duplicate tracker shared by YOLO label parsing and class remapping.
    pub(crate) struct BoxDedup { seen: Option<HashSet<BoxKey>>, capacity: usize, }
}

impl BoxDedup {
    crate::short_fns!(pub(crate) fn new(capacity: usize) -> Self => { Self { seen: None, capacity } };);

    /// Returns `true` if `b` is already in `existing`; otherwise tracks `b` (promoting to a hash set once large).
    pub(crate) fn is_dup(&mut self, existing: &[BBox], b: &BBox) -> bool {
        if let Some(set) = self.seen.as_mut() {
            return !set.insert(box_key(b));
        }
        if existing.contains(b) {
            return true;
        }
        if existing.len() + 1 >= DEDUP_HASH_THRESHOLD {
            let mut set = HashSet::with_capacity(self.capacity.max(DEDUP_HASH_THRESHOLD * 2));
            for prev in existing {
                set.insert(box_key(prev));
            }
            set.insert(box_key(b));
            self.seen = Some(set);
        }
        false
    }
}

crate::pub_enums! {
    /// Why a YOLO label line makes its file broken.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum LineError { Malformed, ClassId, OutOfRange, }
    /// What one non-empty YOLO label line holds.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Line { Box { b: BBox, clipped: bool, }, Degenerate { clipped: bool, }, }
}

crate::short_fns! {
    #[inline] pub(crate) fn parse_finite(tok: &str) -> Result<f32, (LineError, String)> => { match tok.parse::<f32>() { Ok(v) if v.is_finite() => Ok(v), _ => Err((LineError::Malformed, format!("not a finite number: {tok:?}"))), } };
    #[inline] pub(crate) fn check_class_range(class: u32, num_classes: Option<usize>) -> Result<u32, (LineError, String)> => { if let Some(nc) = num_classes && class as usize >= nc { return Err((LineError::ClassId, format!("class id {class} out of range for {nc} classes"))); } Ok(class) };
}

#[cold]
pub(crate) fn parse_class_f32(c: f32) -> Result<u32, (LineError, String)> {
    if c < 0.0 || c.fract() != 0.0 || c > u32::MAX as f32 {
        return Err((LineError::ClassId, format!("class id must be a non-negative integer, got {c}")));
    }
    if c as usize >= MAX_CLASSES {
        return Err((LineError::ClassId, format!("class id {c} is implausibly large (limit {MAX_CLASSES})")));
    }
    Ok(c as u32)
}

#[inline]
fn finalize_box(
    class: u32,
    [x1, y1, x2, y2]: [f32; 4],
    exact_orig: Option<[f32; 4]>,
) -> Result<Line, (LineError, String)> {
    if x1 < -COORD_TOLERANCE
        || y1 < -COORD_TOLERANCE
        || x2 > 1.0 + COORD_TOLERANCE
        || y2 > 1.0 + COORD_TOLERANCE
    {
        return Err((LineError::OutOfRange, "coordinates out of [0, 1]: labels must be normalised".into()));
    }
    let exact = x1 >= -ROUNDING_SLACK
        && y1 >= -ROUNDING_SLACK
        && x2 <= 1.0 + ROUNDING_SLACK
        && y2 <= 1.0 + ROUNDING_SLACK;
    let clamped = [x1.clamp(0.0, 1.0), y1.clamp(0.0, 1.0), x2.clamp(0.0, 1.0), y2.clamp(0.0, 1.0)];
    if clamped[2] - clamped[0] <= 0.0 || clamped[3] - clamped[1] <= 0.0 {
        return Ok(Line::Degenerate { clipped: !exact });
    }
    let b = match (exact, exact_orig) {
        (true, Some([cx, cy, w, h])) => BBox::new(class, cx, cy, w, h),
        _ => BBox::from_xyxy(class, clamped),
    };
    Ok(Line::Box { b, clipped: !exact })
}

/// Classifies one label line (`class cx cy w h` or a polygon `class x1 y1 ...`, normalised) without heap allocations.
pub(crate) fn parse_line(line: &str, num_classes: Option<usize>) -> Result<Line, (LineError, String)> {
    let mut it = line.split_ascii_whitespace();
    let Some(t0) = it.next() else {
        return Err((LineError::Malformed, "expected 5 values (class cx cy w h) or a polygon, got 0".into()));
    };
    let (t1, t2, t3, t4, t5) = (it.next(), it.next(), it.next(), it.next(), it.next());
    if let (Some(t1), Some(t2), Some(t3), Some(t4), None) = (t1, t2, t3, t4, t5) {
        let fast_class = (!t0.is_empty() && t0.bytes().all(|b| b.is_ascii_digit()))
            .then(|| t0.parse::<u32>().ok().filter(|&v| (v as usize) < MAX_CLASSES))
            .flatten();
        let c0 = if fast_class.is_none() { Some(parse_finite(t0)?) } else { None };
        let (cx, cy, w, h) = (parse_finite(t1)?, parse_finite(t2)?, parse_finite(t3)?, parse_finite(t4)?);
        let raw_class = match fast_class {
            Some(c) => c,
            None => parse_class_f32(c0.unwrap())?,
        };
        let class = check_class_range(raw_class, num_classes)?;
        if w < 0.0 || h < 0.0 {
            return Err((LineError::OutOfRange, format!("negative box size (w={w}, h={h})")));
        }
        return finalize_box(
            class,
            [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            Some([cx, cy, w, h]),
        );
    }

    let c0 = parse_finite(t0)?;
    let mut n = 1usize;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for tok in [t1, t2, t3, t4, t5].into_iter().flatten().chain(it) {
        let v = parse_finite(tok)?;
        if n % 2 == 1 {
            min_x = min_x.min(v);
            max_x = max_x.max(v);
        } else {
            min_y = min_y.min(v);
            max_y = max_y.max(v);
        }
        n += 1;
    }
    if n < 7 || n.is_multiple_of(2) {
        let detail = if n >= 6 && n.is_multiple_of(2) {
            format!(
                "expected 5 values (class cx cy w h) or a polygon (odd count >= 7: class x1 y1 ...), got {n}"
            )
        } else {
            format!("expected 5 values (class cx cy w h) or a polygon, got {n}")
        };
        return Err((LineError::Malformed, detail));
    }
    let class = check_class_range(parse_class_f32(c0)?, num_classes)?;
    finalize_box(class, [min_x, min_y, max_x, max_y], None)
}

crate::short_fns! {
    pub(crate) fn strip_bom(text: &str) -> &str => text.strip_prefix('\u{feff}').unwrap_or(text) => "`text` without a leading UTF-8 byte order mark.";
    pub(crate) fn estimate_label_lines(text: &str) -> usize => { if text.is_empty() { 0 } else { (text.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1).min(text.len() / 9 + 1) } } => "Fast upper-bound estimate of non-empty lines in a YOLO label file.";
}

/// Parses YOLO label text (see [`parse_line`]). Returns `Err((line, message))` for a broken file.
pub(crate) fn parse_yolo(text: &str, num_classes: Option<usize>) -> Result<ParsedLabels, (usize, String)> {
    let text = strip_bom(text);
    let est = estimate_label_lines(text);
    let mut out = ParsedLabels {
        boxes: Vec::with_capacity(est),
        warnings: Vec::new(),
        raw_lines: 0,
        dropped_indices: Vec::new(),
    };
    let mut dedup = BoxDedup::new(est);
    let (mut clipped, mut degenerate) = (0usize, 0usize);
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = ln + 1;
        let raw_idx = out.raw_lines;
        out.raw_lines += 1;
        match parse_line(line, num_classes).map_err(|(_, m)| (line_no, m))? {
            Line::Degenerate { clipped: c } => {
                clipped += usize::from(c);
                degenerate += 1;
                out.dropped_indices.push(raw_idx);
            }
            Line::Box { b, clipped: c } => {
                clipped += usize::from(c);
                if dedup.is_dup(&out.boxes, &b) {
                    out.warnings.push(format!("line {line_no}: duplicate label removed"));
                    out.dropped_indices.push(raw_idx);
                } else {
                    out.boxes.push(b);
                }
            }
        }
    }
    if clipped > 0 {
        out.warnings.push(format!("{clipped} box(es) slightly outside the image were clipped"));
    }
    if degenerate > 0 {
        out.warnings.push(format!("{degenerate} zero-size box(es) dropped"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_polygons_errors_and_dense_dedup() {
        let p = parse_yolo("\u{feff}0 0.5 0.5 0.2 0.4\r\n\n  1\t0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n", Some(2))
            .unwrap();
        assert_eq!((p.boxes.len(), p.boxes[0], p.boxes[1].class), (2, BBox::new(0, 0.5, 0.5, 0.2, 0.4), 1));
        assert!(
            (p.boxes[1].cx - 0.2).abs() < 1e-6
                && (p.boxes[1].cy - 0.3).abs() < 1e-6
                && (p.boxes[1].w - 0.2).abs() < 1e-6
                && (p.boxes[1].h - 0.4).abs() < 1e-6
                && p.warnings.is_empty()
        );

        for (line, nc) in [
            ("0 0.5 0.5 0.2\n", None),
            ("0 0.5 0.5 0.2 x\n", None),
            ("0 0.5 0.5 0.2 NaN\n", None),
            ("0 0.5 0.5 0.2 inf\n", None),
            ("-1 0.5 0.5 0.2 0.2\n", None),
            ("1.5 0.5 0.5 0.2 0.2\n", None),
            ("3 0.5 0.5 0.2 0.2\n", Some(3)),
            ("1000000000 0.5 0.5 0.2 0.2", None),
            ("0 50 60 20 20\n", None),
        ] {
            assert_eq!(parse_yolo(line, nc).unwrap_err().0, 1, "{line:?}");
        }
        let neg_err = parse_yolo("0 0.5 0.5 -0.1 0.2\n", None).unwrap_err().1;
        assert!(neg_err.contains("negative box size") && neg_err.contains("-0.1"));
        assert!(parse_yolo("0 0.1 0.1 0.2 0.2 0.3\n", None).unwrap_err().1.contains("odd count >= 7"));
        let nan_err = parse_yolo("0 0.5 NaN\n", None).unwrap_err().1;
        assert!(nan_err.contains("not a finite number") && nan_err.contains("NaN"));
        assert_eq!(
            parse_yolo("2.0 0.5 0.5 0.2 0.2\n", Some(3)).unwrap().boxes,
            vec![BBox::new(2, 0.5, 0.5, 0.2, 0.2)]
        );
        let w =
            parse_yolo("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0 0.2\n0 0.995 0.5 0.02 0.1\n", None)
                .unwrap();
        assert_eq!((w.boxes.len(), w.warnings.len()), (2, 3));
        assert!(parse_yolo("", None).unwrap().boxes.is_empty());

        let mut text = String::new();
        for i in 0..80 {
            use std::fmt::Write;
            let _ = writeln!(text, "{} {:.4} 0.5 0.02 0.02", i % 4, 0.05 + i as f32 * 0.01);
        }
        text.push_str(
            "0 0.0500 0.5 0.02 0.02\n1 0.5000 0.5 0.02 0.02\n0 0.0 0.5 0.02 0.02\n0 -0.0 0.5 0.02 0.02\n",
        );
        let d = parse_yolo(&text, Some(4)).unwrap();
        assert_eq!((d.boxes.len(), d.warnings.iter().filter(|w| w.contains("duplicate")).count()), (81, 3));
    }
}
