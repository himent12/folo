//! `include/folo.h` against the library: symbols, enum values and struct layouts.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::mem::{align_of, offset_of, size_of};
use std::process::Command;

use folo_ffi::*;
use folo_test_support::TestDir;

const HEADER: &str = include_str!("../../include/folo.h");

/// The names that start with `folo_` and stand right after `before` and right in front of a parenthesis.
fn functions(text: &str, before: &str) -> BTreeSet<String> {
    let name = |rest: &str| {
        let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_')?;
        (rest.starts_with("folo_") && rest[end..].starts_with('(')).then(|| rest[..end].to_string())
    };
    text.match_indices(before).filter_map(|(i, _)| name(&text[i + before.len()..])).collect()
}

#[test]
fn the_header_declares_exactly_the_exported_functions() {
    let exported = functions(include_str!("../../src/lib.rs"), " fn ");
    let types = ["int32_t ", "uint32_t ", "void ", "const char* "];
    let declared: BTreeSet<_> =
        HEADER.lines().flat_map(|l| types.iter().filter_map(|t| l.strip_prefix(t))).collect();
    let declared = functions(&declared.into_iter().map(|l| format!("\n{l}")).collect::<String>(), "\n");
    assert_eq!(declared, exported);
    assert!(declared.len() > 59, "{declared:?}");
}

/// Compile-time checks of everything whose value both sides have to agree on.
fn assertions() -> String {
    let mut c = String::from("#include <stddef.h>\n#include \"folo.h\"\n");
    macro_rules! check {
        ($($e:expr),* $(,)?) => {$( writeln!(c, "_Static_assert({}, \"layout\");", $e).unwrap(); )*};
    }
    macro_rules! structs {
        ($($t:ident { $($f:ident),* })*) => {$(
            let t = stringify!($t);
            check!(format!("sizeof({t}) == {}", size_of::<$t>()), format!("_Alignof({t}) == {}", align_of::<$t>()));
            $( check!(format!("offsetof({t}, {}) == {}", stringify!($f), offset_of!($t, $f))); )*
        )*};
    }
    structs! {
        FoloDetection { x1, y1, x2, y2, score, class_id }
        FoloTiming { preprocess_ms, inference_ms, postprocess_ms, total_ms }
        FoloPrediction { width, height, detections, num_detections, timing, json }
        FoloBatchPrediction { items, count, json }
        FoloImageView { data, data_len, width, height, channels, stride_bytes }
        FoloTrackedDetection { track_id, age, hits, class_id, score, x1, y1, x2, y2 }
        FoloTrackList { tracks, count, frame_id, json }
        FoloMask { x, y, width, height, stride_bytes, area, data }
        FoloSegmentResult {
            width, height, detections, masks, num_detections, mask_data, mask_data_len, mask_format, timing, json
        }
        FoloPoseResult { width, height, detections, num_detections, keypoints, kpt_count, kpt_stride, timing, json }
        FoloClassScore { class_id, score, name }
        FoloClassifyResult { width, height, top, num_top, scores, num_classes, timing, json }
        FoloObbDetection { cx, cy, w, h, angle, corners, score, class_id }
        FoloObbResult { width, height, detections, num_detections, timing, json }
        FoloClassShare { class_id, pixels, fraction, name }
        FoloSemsegResult { width, height, class_map, class_map_len, shares, num_shares, timing, json }
        FoloDepthResult { width, height, depth, depth_len, min_depth, max_depth, mean_depth, timing, json }
    }
    check!(
        format!("FOLO_ABI_VERSION == {FOLO_ABI_VERSION}"),
        format!("FOLO_PIXEL_RGB24 == {}", FoloPixelFormat::Rgb24.code()),
        format!("FOLO_PIXEL_RGBA32 == {}", FoloPixelFormat::Rgba32.code()),
        format!("FOLO_PIXEL_BGR24 == {}", FoloPixelFormat::Bgr24.code()),
        format!("FOLO_PIXEL_BGRA32 == {}", FoloPixelFormat::Bgra32.code()),
        format!("FOLO_MASK_BITS == {}", FoloMaskFormat::Bits.code()),
        format!("FOLO_MASK_BYTES == {}", FoloMaskFormat::Bytes.code()),
        format!("FOLO_TRACKER_BYTETRACK == {}", FoloTrackerKind::ByteTrack.code()),
        format!("FOLO_TRACKER_BOTSORT == {}", FoloTrackerKind::BotSort.code()),
        format!("FOLO_TRACKER_OCSORT == {}", FoloTrackerKind::OcSort.code()),
        format!("FOLO_OK == {}", FoloStatus::Ok.code()),
        format!("FOLO_ERR_NOT_SUPPORTED == {}", FoloStatus::NotSupported.code()),
        format!("FOLO_ERR_PANIC == {}", FoloStatus::Panic.code()),
    );
    c
}

#[test]
fn c_compilers_accept_the_header_and_agree_on_every_layout() {
    let dir = TestDir::new("ffi-header");
    let source = dir.join("layout.c");
    std::fs::write(&source, assertions()).unwrap();
    let include = concat!(env!("CARGO_MANIFEST_DIR"), "/include");
    for cc in ["cc", "gcc", "clang"] {
        let args = ["-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", include];
        // Not every machine has a C compiler, but one that is there has to agree.
        let Ok(out) = Command::new(cc).args(args).arg(&source).output() else { continue };
        assert!(out.status.success(), "{cc}: {}", String::from_utf8_lossy(&out.stderr));
    }
}
