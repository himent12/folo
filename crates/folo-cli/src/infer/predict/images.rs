//! Static image & directory batch inference for `folo predict`.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::ImageFormat;
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::PredictArgs;
use crate::output::{CliError, Out, record_path};

use super::super::profile::print_effective_human;
use super::track::step_tracker;
use super::video::resolve_ffmpeg_bin;
use super::video_writer::VideoWriter;
use super::{
    BatchOutput, PredictSession, annotate_frame, finalize_done_record, format_boxes_json, image_line,
    run_batch, save_annotated_image, timing_obj,
};

/// Collects every image under `sources` (recursively in name order), paired with its relative path.
pub(super) fn collect_images(sources: &[PathBuf]) -> Result<Vec<(PathBuf, PathBuf)>, CliError> {
    fn walk(dir: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        let mut entries: Vec<PathBuf> =
            std::fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                match std::fs::canonicalize(&p) {
                    Ok(canon) if !ancestors.contains(&canon) => {
                        ancestors.push(canon);
                        let res = walk(&p, ancestors, out);
                        ancestors.pop();
                        res?;
                    }
                    Ok(_) => {}
                    Err(_) => walk(&p, ancestors, out)?,
                }
            } else if folo_data::is_image_path(&p) {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for s in sources {
        if s.is_dir() {
            let (mut ancestors, mut found) = (std::fs::canonicalize(s).into_iter().collect(), Vec::new());
            walk(s, &mut ancestors, &mut found)
                .map_err(|e| io_err(format!("cannot read {}: {e}", json::path(s))))?;
            out.extend(found.into_iter().map(|p| {
                let rel = p.strip_prefix(s).map(Path::to_path_buf).unwrap_or_else(|_| p.clone());
                (p, rel)
            }));
        } else if s.is_file() {
            out.push((s.clone(), s.file_name().map_or_else(|| PathBuf::from("image"), PathBuf::from)));
        } else {
            return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(s))));
        }
    }
    if out.is_empty() {
        return Err(not_found_err("path_not_found", "no images found in the given sources")
            .hint(format!("supported extensions: {}", folo_data::IMAGE_EXTENSIONS.join(", "))));
    }
    Ok(out)
}

/// Computes `--save` destinations (`_2`, `_3`, … on case-insensitive collisions), refusing to overwrite inputs.
pub(super) fn save_paths(
    dir: &Path,
    selected: &[(PathBuf, PathBuf)],
    all_inputs: &[(PathBuf, PathBuf)],
) -> Result<Vec<(PathBuf, ImageFormat)>, CliError> {
    let inputs: HashSet<PathBuf> =
        all_inputs.iter().filter_map(|(p, _)| std::fs::canonicalize(p).ok()).collect();
    let (mut used, mut out) = (HashSet::new(), Vec::with_capacity(selected.len()));
    for (path, rel) in selected {
        let (fmt, ext) = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
            (ImageFormat::Png, "png")
        } else {
            (ImageFormat::Jpeg(92), "jpg")
        };
        let base = dir.join(rel).with_extension("");
        let mut dst = PathBuf::from(format!("{}.{ext}", base.display()));
        for i in 2u32.. {
            if used.insert(dst.to_string_lossy().to_lowercase()) {
                break;
            }
            dst = PathBuf::from(format!("{}_{i}.{ext}", base.display()));
        }
        if std::fs::canonicalize(&dst).ok().is_some_and(|c| inputs.contains(&c)) {
            return Err(usage_err(format!("--save would overwrite the input image {}", json::path(path)))
                .hint("pass a --save folder outside the source folders"));
        }
        out.push((dst, fmt));
    }
    Ok(out)
}

/// Decodes a chunk of image paths in parallel (capped at 8 threads) while preserving input order.
fn decode_chunk(chunk: &[(PathBuf, PathBuf)]) -> (Vec<Result<folo_data::Image, String>>, f64) {
    let t = Instant::now();
    let decode = |(p, _): &(PathBuf, PathBuf)| folo_data::read_image(p).map_err(|e| e.to_string());
    if chunk.len() <= 1 {
        let out = chunk.iter().map(decode).collect();
        return (out, t.elapsed().as_secs_f64() * 1e3);
    }
    let workers = std::thread::available_parallelism().map_or(4, usize::from).min(8).min(chunk.len());
    let slot_len = chunk.len().div_ceil(workers);
    let mut parts: Vec<Vec<Result<folo_data::Image, String>>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunk
            .chunks(slot_len)
            .map(|slice| scope.spawn(move || slice.iter().map(decode).collect()))
            .collect();
        for h in handles {
            parts.push(h.join().expect("image decode worker panicked"));
        }
    });
    let out = parts.into_iter().flatten().collect();
    (out, t.elapsed().as_secs_f64() * 1e3)
}

pub(super) fn run_images(
    mut session: PredictSession,
    images: Vec<(PathBuf, PathBuf)>,
    args: &PredictArgs,
    out: Out,
) -> Result<(), CliError> {
    let eng = |e| crate::engine::engine_error("predict", e);
    let selected: Vec<(PathBuf, PathBuf)> = {
        let iter = images.iter().step_by(args.vid_stride.max(1));
        match args.max_frames {
            Some(limit) => iter.take(limit).cloned().collect(),
            None => iter.cloned().collect(),
        }
    };
    let dests = args.save.as_deref().map(|dir| save_paths(dir, &selected, &images)).transpose()?;
    drop(images);
    let images = selected;
    let (mut boxes, mut failed, mut frame_index) = (0usize, 0usize, 0usize);
    let mut fourth = 0usize;
    let mut chosen = [0usize; 3];
    let mut canvases = folo_vision::val::CanvasCounts::new();
    let mut unique_tracks: BTreeSet<u64> = BTreeSet::new();
    let (mut first, mut sum, t_all) = (None::<[f64; 4]>, [0f64; 4], Instant::now());
    let batch_size = args.batch as usize;
    let mut video_writer = args.save_video.as_ref().map(|p| {
        VideoWriter::new(
            p.clone(),
            resolve_ffmpeg_bin(args.ffmpeg.as_deref()),
            30.0 / args.vid_stride.max(1) as f64,
        )
    });

    for (chunk_idx, chunk) in images.chunks(batch_size).enumerate() {
        let base_i = chunk_idx * batch_size;
        let (decoded, chunk_decode_ms) = decode_chunk(chunk);
        let mut ok_imgs = Vec::with_capacity(chunk.len());
        let mut slot_map: Vec<Result<usize, String>> = Vec::with_capacity(chunk.len());
        for res in decoded {
            match res {
                Ok(img) => {
                    slot_map.push(Ok(ok_imgs.len()));
                    ok_imgs.push(img);
                }
                Err(msg) => slot_map.push(Err(msg)),
            }
        }
        let decode_ms = if ok_imgs.is_empty() { 0.0 } else { chunk_decode_ms / ok_imgs.len() as f64 };
        let mut batch_out = if ok_imgs.is_empty() {
            BatchOutput { preds: Vec::new(), seconds: Vec::new(), canvases: Vec::new() }
        } else {
            run_batch(
                &session.predictor,
                &ok_imgs,
                args,
                session.resolved.refine_edges,
                session.pyramid,
                &session.predict_opts,
                &mut fourth,
                &mut chosen,
                &mut canvases,
            )
            .map_err(eng)?
        };
        let mut ok_iter = ok_imgs
            .into_iter()
            .zip(batch_out.preds.drain(..))
            .zip(batch_out.seconds.drain(..))
            .zip(batch_out.canvases.drain(..));

        for (offset, slot) in slot_map.into_iter().enumerate() {
            let i = base_i + offset;
            let (path, _) = &images[i];
            if let Err(msg) = slot {
                failed += 1;
                out.record(&json!({ "event": "error", "file": json::path(path), "error": { "code": "image_decode_failed", "message": msg } }));
                out.human(format!("{}: {msg}", json::path(path)));
                continue;
            }
            let (((mut img, mut p), second), canvas) =
                ok_iter.next().expect("decoded image matches prediction");
            p.timing.preprocess_ms += decode_ms;
            p.timing.total_ms += decode_ms;
            let tracks = session.tracker.as_mut().map(|trk| {
                let t_trk = Instant::now();
                let active = step_tracker(trk, &p.detections, session.cal_gate.as_ref());
                let trk_ms = t_trk.elapsed().as_secs_f64() * 1e3;
                p.timing.postprocess_ms += trk_ms;
                p.timing.total_ms += trk_ms;
                unique_tracks.extend(active.iter().map(|tr| tr.track_id));
                active
            });
            let ti = p.timing;
            let parts = [ti.preprocess_ms, ti.inference_ms, ti.postprocess_ms, ti.total_ms];
            if first.is_none() {
                first = Some(parts);
            } else {
                for (s, v) in sum.iter_mut().zip(parts) {
                    *s += v;
                }
            }
            boxes += tracks.as_ref().map_or(p.detections.len(), Vec::len);
            if dests.is_some() || video_writer.is_some() {
                annotate_frame(&mut img, tracks.as_deref(), &p.detections);
            }
            let saved = dests.as_ref().map(|d| save_annotated_image(&img, &d[i].0, d[i].1)).transpose()?;
            if let Some(writer) = video_writer.as_mut() {
                writer.write_frame(&img)?;
            }
            let (boxes_json, count, summary) = format_boxes_json(&p, tracks.as_deref(), &session.classes);
            let mut rec = json!({
                "event": "prediction", "file": record_path(path), "image": { "width": p.width, "height": p.height },
                "boxes": boxes_json, "timing": ti.to_api(), "device": session.device, "dtype": session.precision,
                "saved": saved.as_ref().map(record_path),
            });
            if let Some(side) = second {
                rec["second_imgsz"] = json!(side);
            }
            if let Some(size) = canvas {
                rec["selected_canvas"] = json!(size);
            }
            if tracks.is_some() {
                rec["frame_index"] = json!(frame_index);
                frame_index += 1;
            }
            out.record(&rec);
            out.human(image_line(&json::path(path), count, &summary, ti.total_ms));
        }
    }

    let saved_video = video_writer.map(VideoWriter::finish).transpose()?.flatten();
    let done = images.len() - failed;
    if done == 1 {
        sum = first.unwrap_or_default();
    }
    let n = done.saturating_sub(1).max(1) as f64;
    let mut done_rec = json!({
        "event": "done", "images": done, "failed": failed, "boxes": boxes,
        "preset": session.effective.preset, "effective": session.effective,
        "iou_alpha": session.resolved.iou_alpha,
        "mean_timing": timing_obj(sum.map(|v| v / n)), "first_timing": first.map(timing_obj),
        "seconds": t_all.elapsed().as_secs_f64(), "saved_to": args.save.as_ref().map(record_path),
    });
    if args.save_video.is_some() {
        done_rec["saved_video"] = json!(saved_video.as_ref().map(record_path));
    }
    finalize_done_record(
        &session,
        args,
        Some(out),
        &mut done_rec,
        &canvases,
        fourth,
        chosen,
        unique_tracks.len(),
    );
    out.record(&done_rec);
    print_effective_human(out, &session.effective);
    let track_note = if session.tracker.is_some() {
        format!(", {} unique track(s)", unique_tracks.len())
    } else {
        String::new()
    };
    let thresh_note = session.thresholds_human_note();
    let warm = if done > 1 { "; the first image, with warm-up, left out" } else { "" };
    let saved_note =
        args.save.as_ref().map_or(String::new(), |d| format!("; annotated images in {}", json::path(d)));
    let video_note =
        saved_video.as_ref().map_or(String::new(), |p| format!("; annotated video in {}", json::path(p)));
    out.human(format!(
        "{done} images, {boxes} boxes{track_note}; mean {:.1} ms (pre {:.1}, inference {:.1}, post {:.1}{warm}){thresh_note}{saved_note}{video_note}",
        sum[3] / n, sum[0] / n, sum[1] / n, sum[2] / n
    ));
    if failed == images.len() {
        return Err(rt_err("image_decode_failed", "no image could be decoded"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use crate::output::ExitCode;

    use super::*;

    #[test]
    fn save_paths_refuses_to_overwrite_skipped_input_files() {
        let dir = TestDir::new("predict-save-paths-skipped");
        let a_jpeg = dir.join("a.jpeg");
        let a_jpg = dir.join("a.jpg");
        std::fs::write(&a_jpeg, b"jpeg").unwrap();
        std::fs::write(&a_jpg, b"jpg").unwrap();
        let all = vec![(a_jpeg.clone(), PathBuf::from("a.jpeg")), (a_jpg.clone(), PathBuf::from("a.jpg"))];
        // Even if only `a.jpeg` is selected (e.g. `--max-frames 1`), writing `a.jpg` into `dir` would overwrite
        // the skipped original `a.jpg`, so `save_paths` must reject it.
        let err = save_paths(dir.path(), &all[..1], &all).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
    }
}
