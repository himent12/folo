//! Static image & directory batch inference for `folo predict`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err};
use crate::cli::PredictArgs;
use crate::output::{CliError, Out, record_path};

use super::super::profile::print_effective_human;
use super::input::{image_record_path, image_url};
use super::mjpeg::{fetch_image, url_image_name};
use super::saver::{Frame, Outputs, Report, Saver};
use super::sidecar::{Sidecars, safe_name, unique_stems};
use super::video_writer::VideoWriter;
use super::{PredictSession, box_summary, boxes_json, image_line, save};

/// Retain the directory walk's file-type information for save planning.
#[derive(Default)]
pub(super) struct Images {
    /// Each file or image URL with its name below the `--save` folder.
    pub(super) paths: Vec<(PathBuf, PathBuf)>,
    pub(super) may_have_dangling_links: bool,
}

/// Collects every image under `sources` (recursively in name order), paired with its relative path.
pub(super) fn collect_images(sources: &[PathBuf]) -> Result<Images, CliError> {
    fn walk(root: &Path, dir: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Images) -> std::io::Result<()> {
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
                // A dangling image link can point to a future annotation, even in a new tree.
                out.may_have_dangling_links |= !regular;
                out.paths.push((p, rel));
            }
        }
        Ok(())
    }
    let mut out = Images::default();
    for s in sources {
        if let Some((stem, ext)) = image_url(s).and_then(url_image_name) {
            let stem = match safe_name(&stem) {
                stem if stem.is_empty() => "image".to_string(),
                stem => stem,
            };
            out.paths.push((s.clone(), format!("{stem}.{ext}").into()));
        } else if s.is_dir() {
            let mut ancestors = std::fs::canonicalize(s).into_iter().collect();
            walk(s, s, &mut ancestors, &mut out)
                .map_err(|e| io_err(format!("cannot read {}: {e}", json::path(s))))?;
        } else if s.is_file() {
            out.paths.push((s.clone(), s.file_name().map_or_else(|| PathBuf::from("image"), PathBuf::from)));
        } else {
            return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(s))));
        }
    }
    if out.paths.is_empty() {
        let given: Vec<_> = sources.iter().map(json::path).collect();
        return Err(not_found_err("path_not_found", format!("no images found in {}", given.join(", ")))
            .hint(format!("supported extensions: {}", folo_data::IMAGE_EXTENSIONS.join(", "))));
    }
    Ok(out)
}

/// An image, and whether its JPEG was cut off. Decoders fill the missing rows with grey and report no error.
pub(super) type ReadImage = (folo_data::Image, bool);
/// What was read for each path, and the milliseconds it took.
pub(super) type DecodedChunk = (Vec<Result<ReadImage, CliError>>, f64);

/// What [`for_each_chunk`] tells its caller, in order.
enum Step<'a> {
    /// The calling thread opens these inputs next, which can block on e.g. a FIFO.
    Open(&'a [(PathBuf, PathBuf)]),
    /// The chunk that starts at this index was decoded.
    Decoded(usize, DecodedChunk),
}

/// Reads a file, or downloads an image URL.
pub(super) fn read_input(path: &Path) -> Result<ReadImage, CliError> {
    let decoded = match image_url(path) {
        Some(url) => {
            let bytes = fetch_image(url)?;
            folo_data::decode(&bytes).map(|image| (image, folo_data::jpeg_truncated(&bytes)))
        }
        None => folo_data::read_image_checked(path),
    };
    decoded.map_err(|e| rt_err("image_decode_failed", e.to_string()))
}

/// The line below the result of an image whose JPEG was cut off. A progressive one can also be whole but blurred.
pub(crate) fn cut_off_warning(name: &str) -> String {
    format!("warning: {name} ends too early, so its lower part may be missing. Copy or download it again")
}

/// The part of the closing line about files that could not be read or were cut off.
pub(crate) fn problem_files(unreadable: usize, cut_off: usize) -> String {
    let part = |n: usize, what: &str| if n > 0 { format!(", {n} {what}") } else { String::new() };
    part(unreadable, "unreadable") + &part(cut_off, "cut off")
}

/// Decodes a chunk of image paths in parallel (capped at 8 threads) while preserving input order.
pub(super) fn decode_chunk(chunk: &[(PathBuf, PathBuf)]) -> DecodedChunk {
    let t = Instant::now();
    let decode = |(p, _): &(PathBuf, PathBuf)| read_input(p);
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
    mut visit: impl FnMut(Step<'_>) -> Result<(), CliError>,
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
                    visit(Step::Decoded(next, decoded))?;
                    next += 1;
                }
            }
            Ok(())
        })?;
    }
    // Also handles a failed spawn or the suffix starting at a nonregular or unrecognized path.
    for chunk in images[next..].chunks(batch_size) {
        visit(Step::Open(chunk))?;
        visit(Step::Decoded(next, decode(chunk)))?;
        next += chunk.len();
    }
    Ok(())
}

pub(super) fn run_images(
    mut session: PredictSession,
    inputs: Images,
    args: &PredictArgs,
    out: Out,
) -> Result<(), CliError> {
    let eng = |e| crate::engine::engine_error("predict", e);
    let Images { paths: mut images, may_have_dangling_links } = inputs;
    // Protect even skipped inputs before consuming the list.
    let limit = args.max_frames.unwrap_or(usize::MAX);
    let dests = args
        .save
        .as_deref()
        .map(|dir| save::plan(dir, &images, args.vid_stride, limit, may_have_dangling_links))
        .transpose()?;
    let mut sidecars = Sidecars::from_args(args, session.predictor.classes());
    if let Some(sidecars) = &mut sidecars {
        sidecars.protect_inputs(&images, may_have_dangling_links)?;
    }
    let labels_dir = sidecars.as_ref().and_then(Sidecars::labels_dir).map(Path::to_path_buf);
    let labels = labels_dir
        .as_deref()
        .map(|dir| save::plan_labels(dir, &images, args.vid_stride, limit, may_have_dangling_links))
        .transpose()?;
    // Crops take the names of the label files, so both show which image they belong to.
    let stems = match labels.as_ref().zip(labels_dir.as_deref()) {
        Some((labels, dir)) => {
            let stem = |path: &Path| path.strip_prefix(dir).unwrap_or(path).with_extension("");
            labels.iter().map(|label| stem(label.path())).collect()
        }
        None if sidecars.is_some() => {
            unique_stems(images.iter().step_by(args.vid_stride).take(limit).map(|(_, name)| name.as_path()))
        }
        None => Vec::new(),
    };
    if args.vid_stride > 1 {
        images = images.into_iter().step_by(args.vid_stride).take(limit).collect();
    } else if limit < images.len() {
        images.truncate(limit);
        // A small frame limit should not pin a large discovery buffer throughout inference.
        if limit < images.capacity() / 2 {
            images.shrink_to_fit();
        }
    }
    let (mut boxes, mut failed, mut cut_off, mut frame_index) = (0usize, 0usize, 0usize, 0usize);
    let mut unique_tracks: BTreeSet<u64> = BTreeSet::new();
    let t_all = Instant::now();
    let batch_size = args.batch as usize;
    let threads = if dests.is_some() { Saver::threads(images.len()) } else { 0 };
    let mut saver = Saver::new(out, VideoWriter::from_args(args), threads);
    saver.sidecars = sidecars;
    let mut failure: Option<CliError> = None;

    let gpu = session.predictor.device().is_gpu();
    for_each_chunk(&images, batch_size, gpu, decode_chunk, |step| {
        let (base_i, (decoded, chunk_decode_ms)) = match step {
            Step::Open(chunk) => return saver.before_open(chunk.iter().map(|(path, _)| path.as_path())),
            Step::Decoded(base_i, chunk) => (base_i, chunk),
        };
        let mut ok_imgs = Vec::with_capacity(decoded.len());
        // Keep decode errors in input order even though only successful images enter the batch.
        let mut keep = |(image, cut): ReadImage| {
            ok_imgs.push(image);
            cut
        };
        let slots = decoded.into_iter().map(|result| result.map(&mut keep)).collect::<Vec<_>>();
        let decode_ms = if ok_imgs.is_empty() { 0.0 } else { chunk_decode_ms / ok_imgs.len() as f64 };
        let predictions = match session.run_batch(&ok_imgs) {
            Ok(predictions) => predictions,
            Err(e) => {
                saver.finish()?;
                return Err(eng(e));
            }
        };
        let mut ok_iter = ok_imgs.into_iter().zip(predictions);

        for (offset, slot) in slots.into_iter().enumerate() {
            let i = base_i + offset;
            let (path, _) = &images[i];
            let cut = match slot {
                Ok(cut) => cut,
                Err(e) => {
                    failed += 1;
                    let line = format!("{}: {}", image_record_path(path), e.message);
                    let record = json!({ "event": "error", "file": image_record_path(path), "error": { "code": e.code, "message": e.message } });
                    failure.get_or_insert(e);
                    saver.report(Report { record: Some(record), line })?;
                    continue;
                }
            };
            cut_off += usize::from(cut);
            let (canvas, (mut p, view)) = ok_iter.next().expect("decoded image matches prediction");
            let tracks = session.track_frame(&mut p, decode_ms, |_, active| {
                unique_tracks.extend(active.iter().map(|tr| tr.track_id));
            });
            let ti = p.timing;
            let count = tracks.as_ref().map_or(p.detections.len(), Vec::len);
            boxes += count;
            let destination = dests.as_ref().map(|d| &d[i]);
            let size = (canvas.width, canvas.height);
            let files = saver.sidecars.as_ref().map_or_else(Default::default, |sidecars| {
                sidecars.image_files(&stems[i], size, &p.detections, tracks.as_deref())
            });
            let classes = session.predictor.classes();
            let record = out.json.then(|| {
                let mut rec = json!({
                    "event": "prediction", "file": image_record_path(path), "image": { "width": p.width, "height": p.height },
                    "boxes": null, "timing": ti.to_api(), "device": session.device, "dtype": session.precision,
                    "saved": destination.map(|d| record_path(d.path())),
                });
                // Move the array into its original field position. json! would serialize it again.
                rec["boxes"] = boxes_json(&p, tracks.as_deref(), classes);
                if cut {
                    rec["truncated"] = json!(true);
                }
                files.record(&mut rec);
                view.record(&mut rec);
                if tracks.is_some() {
                    rec["frame_index"] = json!(frame_index);
                    frame_index += 1;
                }
                rec
            });
            let summary = box_summary(&p, tracks.as_deref(), classes);
            let name = image_record_path(path);
            let mut line = image_line(&name, count, &summary, ti.total_ms);
            if cut {
                line = format!("{line}\n{}", cut_off_warning(&name));
            }
            let report = Report { record, line };
            let frame = Frame { canvas, detections: p.detections, tracks };
            match destination {
                Some(copy) => {
                    let label = labels.as_ref().map(|labels| &labels[i]);
                    saver.save(Outputs { copy, label, files }, frame, report)?;
                }
                None => saver.draw(frame, report)?,
            }
        }
        Ok(())
    })?;

    let saved_video = saver.finish_video()?;
    let done = images.len() - failed;
    let mean = session.timing.mean(done);
    let mut counts = json!({ "images": done, "failed": failed, "boxes": boxes });
    if cut_off > 0 {
        counts["truncated"] = json!(cut_off);
    }
    let done_rec = session.build_done_record(
        args,
        mean,
        t_all.elapsed().as_secs_f64(),
        saved_video.as_deref(),
        counts,
        Some(out),
        unique_tracks.len(),
        args.batch,
    );
    out.record(&done_rec);
    print_effective_human(out, &session.effective);
    let (track_note, tail) =
        session.footer_notes(args, unique_tracks.len(), "images", saved_video.as_deref());
    let warm = if done > 1 { "; the first image, with warm-up, left out" } else { "" };
    out.human(format!(
        "{done} images, {boxes} boxes{track_note}{}; mean {:.1} ms (pre {:.1}, inference {:.1}, post {:.1}{warm}){tail}",
        problem_files(failed, cut_off), mean[3], mean[0], mean[1], mean[2]
    ));
    if failed == images.len() {
        return Err(match failure {
            // One failed download explains itself. With more inputs, each has had its own record.
            Some(e) if failed == 1 && image_url(&images[0].0).is_some() => e,
            _ => rt_err("image_decode_failed", "no image could be decoded"),
        });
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
        let found = collect_images(&[explicit, root]).unwrap();
        assert_eq!(found.paths, expected);
    }

    #[test]
    fn image_urls_get_a_name_inside_the_output_folder() {
        let (dots, long) = (".".repeat(300), "x".repeat(300));
        for (url, want) in [
            ("http://h/a/b%20c.JPG?w=1".to_string(), "b c.JPG".to_string()),
            ("http://h/%2e%2e%2Fup.png".into(), ".._up.png".into()),
            // Nothing is left of these stems, and the long one keeps its extension.
            (format!("http://h/{dots}x.jpg"), "image.jpg".into()),
            ("http://h/%20.webp".into(), "image.webp".into()),
            (format!("http://h/1.0-{long}.png"), format!("1.0-{}.png", &long[..196])),
        ] {
            let found = collect_images(&[PathBuf::from(&url)]).unwrap();
            assert_eq!(found.paths, [(PathBuf::from(url), PathBuf::from(want))]);
        }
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
        assert_eq!(collect_images(&[verbatim]).unwrap().paths.len(), 1);
        if dir.join("frames.").is_dir() {
            let found = collect_images(&[dir.to_path_buf()]).unwrap().paths;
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
        let found = collect_images(&[dir.to_path_buf()]).unwrap();
        assert!(found.may_have_dangling_links);
        assert_eq!(found.paths, expected.map(|p| (dir.join(p), p.to_path_buf())));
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
            |step| {
                let Step::Decoded(0, (decoded, _)) = step else { panic!("the worker opens regular files") };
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
            |step| {
                let Step::Decoded(base, (decoded, _)) = step else {
                    panic!("the worker opens regular files")
                };
                assert_eq!(decoded.len(), 1);
                visits.push((base, decoded[0].as_ref().ok().map(|(img, _)| img.width)));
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
            let mut opened = Vec::new();
            let mut results = Vec::new();
            for_each_chunk(
                selected,
                batch,
                gpu,
                |chunk| {
                    calls.lock().unwrap().push((std::thread::current().id() == caller, chunk.len()));
                    decode_chunk(chunk)
                },
                |step| {
                    let (base, (decoded, _)) = match step {
                        Step::Open(chunk) => {
                            // Every earlier chunk was visited, and this one was not read yet.
                            let read: usize = calls.lock().unwrap().iter().map(|(_, len)| len).sum();
                            assert_eq!(read, results.len());
                            opened.push((true, chunk.len()));
                            return Ok(());
                        }
                        Step::Decoded(base, chunk) => (base, chunk),
                    };
                    assert_eq!(base, results.len());
                    results.extend(decoded.iter().map(Result::is_ok));
                    Ok(())
                },
            )
            .unwrap();
            let calls = calls.into_inner().unwrap();
            assert_eq!(calls, expected);
            // Each read on this thread was announced.
            assert_eq!(opened, calls.into_iter().filter(|(on_caller, _)| *on_caller).collect::<Vec<_>>());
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
        // the skipped original `a.jpg`, so the planner must reject it.
        let err = save::plan(dir.path(), &all, 1, 1, false).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
    }
}
