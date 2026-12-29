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
use super::video_writer::VideoWriter;
use super::{PredictSession, box_summary, boxes_json, image_line, save_frame};

/// Collects every image under `sources` (recursively in name order), paired with its relative path.
pub(super) fn collect_images(sources: &[PathBuf]) -> Result<Vec<(PathBuf, PathBuf)>, CliError> {
    fn walk(
        root: &Path,
        dir: &Path,
        ancestors: &mut Vec<PathBuf>,
        out: &mut Vec<(PathBuf, PathBuf)>,
    ) -> std::io::Result<()> {
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(dir)?.flatten() {
            let name = entry.file_name();
            // Windows can drop trailing dots/spaces during lookup, resolving even a regular
            // file's name to a different entry. Keep the path check for those names too.
            let may_alias = cfg!(windows) && matches!(name.as_encoded_bytes().last(), Some(b'.' | b' '));
            let regular = !may_alias && entry.file_type().is_ok_and(|t| t.is_file());
            if !regular || folo_data::is_image_path(Path::new(&name)) {
                entries.push((name, regular));
            }
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (name, regular) in entries {
            let p = dir.join(name);
            // Follow links and junctions, preserving is_dir's behavior on failed lookups.
            if !regular && p.is_dir() {
                match std::fs::canonicalize(&p) {
                    Ok(canon) if !ancestors.contains(&canon) => {
                        ancestors.push(canon);
                        let res = walk(root, &p, ancestors, out);
                        ancestors.pop();
                        res?;
                    }
                    Ok(_) => {}
                    Err(_) => walk(root, &p, ancestors, out)?,
                }
            } else if regular || folo_data::is_image_path(&p) {
                let rel = p.strip_prefix(root).map(Path::to_path_buf).unwrap_or_else(|_| p.clone());
                out.push((p, rel));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for s in sources {
        if s.is_dir() {
            let mut ancestors = std::fs::canonicalize(s).into_iter().collect();
            walk(s, s, &mut ancestors, &mut out)
                .map_err(|e| io_err(format!("cannot read {}: {e}", json::path(s))))?;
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

fn canonical_inputs(images: &[(PathBuf, PathBuf)]) -> HashSet<PathBuf> {
    images.iter().filter_map(|(p, _)| std::fs::canonicalize(p).ok()).collect()
}

/// Computes `--save` destinations (`_2`, `_3`, … on case-insensitive collisions), refusing to overwrite inputs.
fn save_paths(
    dir: &Path,
    selected: &[(PathBuf, PathBuf)],
    inputs: &HashSet<PathBuf>,
) -> Result<Vec<(PathBuf, ImageFormat)>, CliError> {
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

type DecodedChunk = (Vec<Result<folo_data::Image, String>>, f64);

/// Decodes a chunk of image paths in parallel (capped at 8 threads) while preserving input order.
fn decode_chunk(chunk: &[(PathBuf, PathBuf)]) -> DecodedChunk {
    let t = Instant::now();
    let decode = |(p, _): &(PathBuf, PathBuf)| folo_data::read_image(p).map_err(|e| e.to_string());
    if chunk.len() <= 1 {
        let out = chunk.iter().map(decode).collect();
        return (out, t.elapsed().as_secs_f64() * 1e3);
    }
    let workers = std::thread::available_parallelism().map_or(4, usize::from).min(8).min(chunk.len());
    let slot_len = chunk.len().div_ceil(workers);
    let out = std::thread::scope(|scope| {
        let handles: Vec<_> = chunk
            .chunks(slot_len)
            .map(|slice| scope.spawn(move || slice.iter().map(decode).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("image decode worker panicked")).collect()
    });
    (out, t.elapsed().as_secs_f64() * 1e3)
}

/// Visit chunks in order, overlapping at most one decode with batch-one GPU inference.
fn for_each_chunk(
    images: &[(PathBuf, PathBuf)],
    batch_size: usize,
    gpu: bool,
    decode: impl Fn(&[(PathBuf, PathBuf)]) -> DecodedChunk + Sync,
    mut visit: impl FnMut(usize, DecodedChunk) -> Result<(), CliError>,
) -> Result<(), CliError> {
    let mut next = 0;
    if gpu && batch_size == 1 && images.len() > 1 && !folo_data::guard::installed() {
        std::thread::scope(|scope| -> Result<(), CliError> {
            // A rendezvous keeps the worker from starting another read until we take this image.
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let decode = &decode;
            let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                for image in images {
                    // Never speculate on e.g. a FIFO named *.jpg: joining could block on a failed save.
                    let path = &image.0;
                    if !folo_data::is_image_path(path) || !path.is_file() {
                        break;
                    }
                    if tx.send(decode(std::slice::from_ref(image))).is_err() {
                        break;
                    }
                }
            });
            // Drop the receiver before the scope joins the worker, including on an early error.
            if worker.is_ok() {
                for decoded in rx {
                    visit(next, decoded)?;
                    next += 1;
                }
            }
            Ok(())
        })?;
    }
    // Also handles a failed spawn or the suffix starting at a nonregular or unrecognized path.
    for chunk in images[next..].chunks(batch_size) {
        visit(next, decode(chunk))?;
        next += chunk.len();
    }
    Ok(())
}

pub(super) fn run_images(
    mut session: PredictSession,
    mut images: Vec<(PathBuf, PathBuf)>,
    args: &PredictArgs,
    out: Out,
) -> Result<(), CliError> {
    let eng = |e| crate::engine::engine_error("predict", e);
    // Protect even skipped inputs before consuming the list.
    let save = args.save.as_deref().map(|dir| (dir, canonical_inputs(&images)));
    let limit = args.max_frames.unwrap_or(usize::MAX);
    if args.vid_stride > 1 {
        images = images.into_iter().step_by(args.vid_stride).take(limit).collect();
    } else if limit < images.len() {
        images.truncate(limit);
        // A small frame limit should not pin a large discovery buffer throughout inference.
        if limit < images.capacity() / 2 {
            images.shrink_to_fit();
        }
    }
    let dests = save.map(|(dir, inputs)| save_paths(dir, &images, &inputs)).transpose()?;
    let (mut boxes, mut failed, mut frame_index) = (0usize, 0usize, 0usize);
    let mut unique_tracks: BTreeSet<u64> = BTreeSet::new();
    let t_all = Instant::now();
    let batch_size = args.batch as usize;
    let mut video_writer = VideoWriter::from_args(args);

    let gpu = session.predictor.device().is_gpu();
    for_each_chunk(&images, batch_size, gpu, decode_chunk, |base_i, (decoded, chunk_decode_ms)| {
        let mut ok_imgs = Vec::with_capacity(decoded.len());
        // Keep decode errors in input order even though only successful images enter the batch.
        let slots = decoded.into_iter().map(|result| result.map(|img| ok_imgs.push(img))).collect::<Vec<_>>();
        let decode_ms = if ok_imgs.is_empty() { 0.0 } else { chunk_decode_ms / ok_imgs.len() as f64 };
        let predictions = session.run_batch(&ok_imgs).map_err(eng)?;
        let mut ok_iter = ok_imgs.into_iter().zip(predictions);

        for (offset, slot) in slots.into_iter().enumerate() {
            let i = base_i + offset;
            let (path, _) = &images[i];
            if let Err(msg) = slot {
                failed += 1;
                out.record(&json!({ "event": "error", "file": json::path(path), "error": { "code": "image_decode_failed", "message": msg } }));
                out.human(format!("{}: {msg}", json::path(path)));
                continue;
            }
            let (mut img, (mut p, view)) = ok_iter.next().expect("decoded image matches prediction");
            let tracks = session.track_frame(&mut p, decode_ms, |_, active| {
                unique_tracks.extend(active.iter().map(|tr| tr.track_id));
            });
            let ti = p.timing;
            let count = tracks.as_ref().map_or(p.detections.len(), Vec::len);
            boxes += count;
            let destination = dests.as_ref().map(|d| (d[i].0.as_path(), d[i].1));
            let saved =
                save_frame(&mut img, tracks.as_deref(), &p.detections, destination, video_writer.as_mut())?;
            let classes = session.predictor.classes();
            if out.json {
                let mut rec = json!({
                    "event": "prediction", "file": record_path(path), "image": { "width": p.width, "height": p.height },
                    "boxes": null, "timing": ti.to_api(), "device": session.device, "dtype": session.precision,
                    "saved": saved.map(record_path),
                });
                // Move the array into its original field position. json! would serialize it again.
                rec["boxes"] = boxes_json(&p, tracks.as_deref(), classes);
                view.record(&mut rec);
                if tracks.is_some() {
                    rec["frame_index"] = json!(frame_index);
                    frame_index += 1;
                }
                let _ = out.try_record_value(rec);
            }
            let summary = box_summary(&p, tracks.as_deref(), classes);
            out.human(image_line(&json::path(path), count, &summary, ti.total_ms));
        }
        Ok(())
    })?;

    let saved_video = video_writer.map(VideoWriter::finish).transpose()?.flatten();
    let done = images.len() - failed;
    let mean = session.timing.mean(done);
    let done_rec = session.build_done_record(
        args,
        mean,
        t_all.elapsed().as_secs_f64(),
        saved_video.as_deref(),
        json!({ "images": done, "failed": failed, "boxes": boxes }),
        Some(out),
        unique_tracks.len(),
    );
    out.record(&done_rec);
    print_effective_human(out, &session.effective);
    let (track_note, tail) =
        session.footer_notes(args, unique_tracks.len(), "images", saved_video.as_deref());
    let warm = if done > 1 { "; the first image, with warm-up, left out" } else { "" };
    out.human(format!(
        "{done} images, {boxes} boxes{track_note}; mean {:.1} ms (pre {:.1}, inference {:.1}, post {:.1}{warm}){tail}",
        mean[3], mean[0], mean[1], mean[2]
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
    fn discovery_preserves_source_order_and_relative_names() {
        let dir = TestDir::new("predict-discovery");
        let root = dir.join("input");
        std::fs::create_dir_all(root.join("a.jpg/nested folder")).unwrap();
        let names = ["a.jpg/nested folder/z.PNG", "a.jpg/second.webp", "a.jpg2.BmP", "b.jpeg"];
        for name in names.iter().rev().chain(["notes.txt", ".jpg", "b.jpeg.txt"].iter()) {
            std::fs::write(root.join(name), []).unwrap();
        }
        // A file named explicitly is tried even when its extension would be skipped in a folder.
        let explicit = root.join("notes.txt");
        let mut expected = vec![(explicit.clone(), PathBuf::from("notes.txt"))];
        expected.extend(names.map(|name| (root.join(name), PathBuf::from(name))));
        assert_eq!(collect_images(&[explicit, root]).unwrap(), expected);
    }

    #[cfg(windows)]
    #[test]
    fn discovery_respects_windows_path_normalization() {
        let dir = TestDir::new("predict-trailing-dot");
        std::fs::create_dir(dir.join("frames")).unwrap();
        std::fs::write(dir.join("frames/a.png"), []).unwrap();
        // A verbatim path permits a distinct regular file with a trailing dot.
        let verbatim = dir.canonicalize().unwrap();
        std::fs::write(verbatim.join("frames."), []).unwrap();
        assert_eq!(collect_images(&[verbatim]).unwrap().len(), 1);
        if dir.join("frames.").is_dir() {
            let found = collect_images(&[dir.to_path_buf()]).unwrap();
            assert_eq!(found.len(), 2);
            assert_eq!(found[1].1, Path::new("frames./a.png"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn discovery_keeps_native_names_and_dangling_image_links() {
        use std::ffi::OsStr;
        use std::os::unix::{ffi::OsStrExt, fs::symlink};

        let dir = TestDir::new("predict-links");
        let mut name = Path::new(OsStr::from_bytes(b"\xff.png"));
        // Some Unix filesystems only accept UTF-8. Still exercise both kinds of link there.
        if std::fs::write(dir.join(name), []).is_err() {
            name = Path::new("target.png");
            std::fs::write(dir.join(name), []).unwrap();
        }
        symlink(name, dir.join("alias.JPG")).unwrap();
        symlink(name, dir.join("ignored.txt")).unwrap();
        symlink("missing", dir.join("broken.jpg")).unwrap();
        let expected = [Path::new("alias.JPG"), Path::new("broken.jpg"), name];
        assert_eq!(
            collect_images(&[dir.to_path_buf()]).unwrap(),
            expected.map(|p| (dir.join(p), p.to_path_buf()))
        );
    }

    #[test]
    fn decode_ahead_stops_after_one_extra_image_on_consumer_error() {
        let dir = TestDir::new("predict-drop");
        let path = dir.join("frame.jpg");
        std::fs::write(&path, b"bad jpeg").unwrap();
        let images = vec![(path, PathBuf::new()); 4];
        let (started, reads) = std::sync::mpsc::channel();
        let err = for_each_chunk(
            &images,
            1,
            true,
            |chunk| {
                started.send(()).unwrap();
                decode_chunk(chunk)
            },
            |i, (decoded, _)| {
                assert_eq!(i, 0);
                assert!(decoded[0].is_err());
                // The next decode can start before this callback returns, even after a corrupt image.
                for _ in 0..2 {
                    reads.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
                }
                Err(io_err("save failed"))
            },
        )
        .unwrap_err();
        assert_eq!(err.message, "save failed");
        assert!(reads.try_recv().is_err());
    }

    #[test]
    fn decode_ahead_keeps_regular_files_and_errors_in_order() {
        let dir = TestDir::new("predict-order");
        let png = |width| {
            let path = dir.join(format!("{width}.png"));
            image::RgbImage::new(width, 1).save(&path).unwrap();
            path
        };
        let bad = dir.join("bad.jpg");
        std::fs::write(&bad, b"bad jpeg").unwrap();
        let images = [png(3), png(1), bad, png(2)].map(|p| (p, PathBuf::new()));
        let caller = std::thread::current().id();
        let mut visits = Vec::new();
        for_each_chunk(
            &images,
            1,
            true,
            |chunk| {
                assert_ne!(std::thread::current().id(), caller);
                decode_chunk(chunk)
            },
            |base, (decoded, _)| {
                assert_eq!(decoded.len(), 1);
                visits.push((base, decoded[0].as_ref().ok().map(|img| img.width)));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(visits, [(0, Some(3)), (1, Some(1)), (2, None), (3, Some(2))]);
    }

    #[test]
    fn decode_ahead_resumes_on_the_caller_at_the_first_special_path() {
        let dir = TestDir::new("predict-fallback");
        let path = dir.join("frame.png");
        image::RgbImage::new(2, 1).save(&path).unwrap();
        let special = dir.join("special.jpg");
        std::fs::create_dir(&special).unwrap();
        let notes = dir.join("notes.txt");
        std::fs::write(&notes, b"not an image").unwrap();
        let inputs = |middle| [path.clone(), middle, path.clone()].map(|p| (p, PathBuf::new()));
        let images = inputs(special);
        let explicit = inputs(notes);
        let caller = std::thread::current().id();
        for (gpu, batch, selected, expected) in [
            (true, 1, &images[..], vec![(false, 1), (true, 1), (true, 1)]),
            (true, 1, &explicit[..], vec![(false, 1), (true, 1), (true, 1)]),
            (true, 1, &images[..1], vec![(true, 1)]),
            (false, 1, &images[..], vec![(true, 1); 3]),
            (true, 2, &images[..], vec![(true, 2), (true, 1)]),
        ] {
            let calls = std::sync::Mutex::new(Vec::new());
            let mut results = Vec::new();
            for_each_chunk(
                selected,
                batch,
                gpu,
                |chunk| {
                    calls.lock().unwrap().push((std::thread::current().id() == caller, chunk.len()));
                    decode_chunk(chunk)
                },
                |base, (decoded, _)| {
                    assert_eq!(base, results.len());
                    results.extend(decoded.iter().map(Result::is_ok));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(calls.into_inner().unwrap(), expected);
            assert_eq!(results, [true, false, true][..selected.len()]);
        }
    }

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
        let err = save_paths(dir.path(), &all[..1], &canonical_inputs(&all)).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
    }
}
