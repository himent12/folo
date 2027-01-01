//! Streaming frame inference loop for `folo predict` (`--stdin-rgb24`, HTTP/HTTPS MJPEG, etc.).

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use folo_api::json;
use folo_data::{Image, ImageFormat};
use folo_vision::{CoastingTrack, TrackedDetection};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::PredictArgs;
use crate::output::{CliError, Out, record_path};

use super::super::profile::print_effective_human;
use super::mjpeg::is_truncated_jpeg;
use super::reader::{FrameReader, NextFrame, ReadOptions, Reading};
use super::sidecar::Sidecars;
use super::video::CancelSlot;
use super::video_writer::VideoWriter;
use super::{PredictSession, box_summary, boxes_json, image_line, save_frame};

/// Shared HTTP read and video probe timeout.
pub(super) fn stream_timeout() -> Duration {
    Duration::from_millis(
        std::env::var("FOLO_STREAM_TIMEOUT_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(15_000),
    )
}

/// Read a positive per-frame size cap, ignoring invalid overrides.
pub(super) fn frame_byte_limit(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(default)
}

/// Payload delivered by a [`FrameSource`].
pub(super) enum RawFrameData {
    /// Already decoded RGB24 image.
    Image(Image),
    /// Encoded image bytes (e.g. JPEG from an MJPEG part), decoded only when not skipped by `--vid-stride`.
    Encoded(Vec<u8>),
}

/// One frame produced by a streaming input source, before applying `--vid-stride`.
pub(super) struct RawFrame {
    pub(super) data: RawFrameData,
    pub(super) source_frame: usize,
    pub(super) timestamp_ms: f64,
    pub(super) source: String,
    pub(super) reset: bool,
}

/// Abstraction implemented by streaming frame sources (`--stdin-rgb24`, MJPEG, video/RTSP).
pub(super) trait FrameSource: Send + 'static {
    /// Probed source frame rate in frames/second when known (used to set default `--save-video` FPS).
    fn source_fps(&self) -> Option<f64> {
        None
    }

    /// When to read the next frame.
    fn reading(&self) -> Reading {
        Reading::WhenAsked
    }

    /// Reads one frame. RGB24 sources can overwrite `pixels`, an empty or recycled buffer from this source.
    fn next_frame(&mut self, pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError>;
}

/// Closure opening one streaming [`FrameSource`] on the reader thread with a shared [`CancelSlot`].
pub(super) type StreamOpenFn = Box<dyn FnOnce(CancelSlot) -> Result<Box<dyn FrameSource>, CliError> + Send>;

/// Lazy stream source opener paired with its redacted display label.
pub(super) type StreamOpener = (String, StreamOpenFn);

/// Runs streaming inference with Ctrl+C graceful stop handling.
pub(super) fn run_stream(
    session: PredictSession,
    sources: Vec<StreamOpener>,
    args: &PredictArgs,
    out: Out,
) -> Result<(), CliError> {
    let stop = Arc::new(AtomicBool::new(false));
    crate::train::watch_interrupt(
        stop.clone(),
        "stopping after the current frame (interrupt again to abort)…",
    );
    run_stream_with_stop(session, sources, args, out, stop)
}

/// Counts the tracks of a run. It forgets an ID once the tracker has dropped it, so a long stream needs no more memory
/// than its current tracks.
#[derive(Default)]
struct TrackCounter {
    /// The IDs of this clip that were counted and that the tracker still holds.
    counted: BTreeSet<u64>,
    total: usize,
}

impl TrackCounter {
    fn reset_clip(&mut self) {
        self.counted.clear()
    }

    /// `coasting` are the tracks whose object is hidden. Any of them can come back with its ID.
    fn record(&mut self, active: &[TrackedDetection], coasting: &[CoastingTrack]) {
        let hidden = coasting.iter().map(|c| c.track.track_id).filter(|id| self.counted.contains(id));
        let held = hidden.chain(active.iter().map(|t| t.track_id)).collect();
        self.total += active.iter().filter(|t| !self.counted.contains(&t.track_id)).count();
        self.counted = held;
    }
}

/// What is said once per run about reading a live stream.
#[derive(Default)]
struct Notes {
    /// A source of this run leaves older frames out.
    newest_only: bool,
    every_frame: bool,
    batch: bool,
    dropped: bool,
}

impl Notes {
    fn say(said: &mut bool, text: &str) {
        if !std::mem::replace(said, true) {
            eprintln!("note: {text}");
        }
    }

    fn opened(&mut self, reader: &FrameReader, args: &PredictArgs) {
        if reader.newest_only() {
            self.newest_only = true;
            if args.batch > 1 {
                let text = "the newest frame of a live stream is predicted alone, so --batch has no effect on it. \
                            With --every-frame it has";
                Self::say(&mut self.batch, text);
            }
        } else if reader.is_live() && !args.every_frame {
            let text = "--save-video writes every frame of a live stream, so the results can fall behind it";
            Self::say(&mut self.every_frame, text);
        }
    }

    fn dropped(&mut self) {
        let text = "the predictions are slower than the live stream, so only its newest frame is used each time. \
                    --every-frame uses all of them, but then the results fall behind";
        Self::say(&mut self.dropped, text);
    }
}

struct FrameMeta {
    decode_ms: f64,
    recycle_pixels: bool,
    source_frame: usize,
    timestamp_ms: f64,
    source: String,
    reset: bool,
    /// How many frames a live stream left out since the prediction before.
    dropped: Option<usize>,
}

/// Core streaming inference loop accepting an explicit stop flag (for Ctrl+C and deterministic tests).
pub(super) fn run_stream_with_stop(
    session: PredictSession,
    sources: Vec<StreamOpener>,
    args: &PredictArgs,
    out: Out,
    stop: Arc<AtomicBool>,
) -> Result<(), CliError> {
    run_stream_with_sink(session, sources, args, out, stop, |value| {
        out.try_record_value(value).map_err(|e| rt_err("io_error", format!("writing stream output: {e}")))
    })
}

fn run_stream_with_sink(
    mut session: PredictSession,
    sources: Vec<StreamOpener>,
    args: &PredictArgs,
    out: Out,
    stop: Arc<AtomicBool>,
    mut emit: impl FnMut(serde_json::Value) -> Result<(), CliError>,
) -> Result<(), CliError> {
    let eng = |e| crate::engine::engine_error("predict", e);
    let source_labels: Vec<String> = sources.iter().map(|(label, _)| label.clone()).collect();
    let multi_source = source_labels.len() > 1;
    let vid_stride = args.vid_stride.max(1);
    let max_frames = args.max_frames;
    let options = ReadOptions {
        // The video gets every frame, as its frame rate is a fixed one.
        every_frame: args.every_frame || args.save_video.is_some(),
        vid_stride,
        counts: Arc::default(),
    };

    let (mut frames_processed, mut failed, mut boxes) = (0usize, 0usize, 0usize);
    let mut clip_index = 0u64;
    let mut track_counter = TrackCounter::default();
    let t_all = Instant::now();
    let mut stopped_early = false;
    let mut batch = 1u32;
    let mut notes = Notes::default();
    let mut video_writer = VideoWriter::from_args(args);
    let mut sidecars = Sidecars::from_args(args, session.predictor.classes());

    'sources: for (src_idx, (_, open)) in sources.into_iter().enumerate() {
        if let Some(limit) = max_frames
            && frames_processed >= limit
        {
            break 'sources;
        }
        let Some(mut reader) = FrameReader::open(open, &options, &stop)? else {
            stopped_early = true;
            break 'sources;
        };
        let newest_only = reader.newest_only();
        // Waiting for a full batch would make the first of its frames old.
        let source_batch = if newest_only { 1 } else { args.batch.max(1) };
        batch = batch.max(source_batch);
        let batch_size = source_batch as usize;
        notes.opened(&reader, args);
        if let (Some(writer), Some(fps)) = (video_writer.as_mut(), reader.source_fps()) {
            writer.set_fps(fps / vid_stride as f64)?;
        }
        let mut pending_reset = src_idx > 0;
        let mut imgs: Vec<Image> = Vec::with_capacity(batch_size);
        let mut metas: Vec<FrameMeta> = Vec::with_capacity(batch_size);
        // Grow on demand to at most one batch and the frame read ahead. A reset carry-over still owns its
        // pixels until processed.
        let mut recycled = Vec::new();
        let mut carry_over: Option<(Image, FrameMeta)> = None;
        let mut pending_decode_err: Option<(String, usize, String)> = None;
        let mut pending_fatal_err: Option<CliError> = None;

        let mut source_eof = false;
        // With only the newest frame: the number that follows without a gap, and the frames in the gaps.
        let (mut expected_frame, mut left_out) = (0usize, 0usize);
        let mut last_tracked = None;
        loop {
            if let Some((img, meta)) = carry_over.take() {
                imgs.push(img);
                metas.push(meta);
            }
            let remaining_budget = max_frames.map_or(usize::MAX, |l| l.saturating_sub(frames_processed));
            let target_batch = batch_size.min(remaining_budget);

            while imgs.len() < target_batch && !source_eof {
                let raw = match reader.next(&mut recycled, &stop) {
                    Ok(NextFrame::Frame(f)) => f,
                    Ok(NextFrame::Eof) => {
                        source_eof = true;
                        break;
                    }
                    Ok(NextFrame::Interrupted) => {
                        stopped_early = true;
                        break;
                    }
                    Err(e) => {
                        if imgs.is_empty() {
                            return Err(e);
                        }
                        pending_fatal_err = Some(e);
                        break;
                    }
                };
                pending_reset |= raw.reset;
                if newest_only {
                    left_out += (raw.source_frame - expected_frame) / vid_stride;
                    expected_frame = raw.source_frame + vid_stride;
                    if left_out > 0 {
                        notes.dropped();
                    }
                }

                let t_dec = Instant::now();
                let recycle_pixels = matches!(raw.data, RawFrameData::Image(_));
                let decoded: Result<Image, String> = match raw.data {
                    RawFrameData::Image(img) => Ok(img),
                    RawFrameData::Encoded(bytes) => {
                        if is_truncated_jpeg(&bytes) {
                            Err("truncated JPEG frame".into())
                        } else {
                            folo_data::decode(&bytes).map_err(|e| e.to_string())
                        }
                    }
                };
                let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

                match decoded {
                    Ok(img) => {
                        let reset = std::mem::take(&mut pending_reset);
                        let meta = FrameMeta {
                            decode_ms,
                            recycle_pixels,
                            source_frame: raw.source_frame,
                            timestamp_ms: raw.timestamp_ms,
                            source: raw.source,
                            reset,
                            dropped: newest_only.then(|| std::mem::take(&mut left_out)),
                        };
                        // Do not cross a clip reset boundary within a micro-batch: flush current clip first.
                        if reset && !imgs.is_empty() {
                            carry_over = Some((img, meta));
                            break;
                        }
                        imgs.push(img);
                        metas.push(meta);
                    }
                    Err(msg) => {
                        // Emit this error after earlier valid frames, before reading any more input.
                        pending_decode_err = Some((raw.source, raw.source_frame, msg));
                        break;
                    }
                }
            }

            // A full batch had no end or error. The remaining budget counts it too.
            if imgs.len() == target_batch && imgs.len() < remaining_budget {
                reader.read_ahead(&mut recycled);
            }
            let predictions = session.run_batch(&imgs).map_err(eng)?;
            for ((mut img, meta), (mut p, view)) in imgs.drain(..).zip(metas.drain(..)).zip(predictions) {
                if meta.reset && frames_processed > 0 {
                    if let Some(trk) = session.tracker.as_mut() {
                        trk.reset();
                    }
                    track_counter.reset_clip();
                    clip_index += 1;
                }
                // All camera frames in between, also those of --vid-stride, so that tracks move and expire in real time.
                if newest_only
                    && let Some(last) = last_tracked.replace(meta.source_frame)
                    && let Some(trk) = session.tracker.as_mut()
                {
                    trk.skip_frames(u32::try_from(meta.source_frame - last - 1).unwrap_or(u32::MAX));
                }
                let tracks = session.track_frame(&mut p, meta.decode_ms, |trk, active| {
                    track_counter.record(active, &trk.coasting_tracks());
                });
                let ti = p.timing;
                let count = tracks.as_ref().map_or(p.detections.len(), Vec::len);
                boxes += count;

                let frame_num = frames_processed;
                frames_processed += 1;

                let stem = format!("frame_{frame_num:06}");
                let dst = args.save.as_ref().map(|dir| dir.join(format!("{stem}.png")));
                let mut files = Default::default();
                if let Some(sidecars) = &mut sidecars {
                    let size = (img.width, img.height);
                    files = sidecars.image_files(Path::new(&stem), size, &p.detections, tracks.as_deref());
                    sidecars.prepare(&files)?;
                }
                let saved = save_frame(
                    &mut img,
                    tracks.as_deref(),
                    &p.detections,
                    dst.as_deref().map(|p| (p, ImageFormat::Png)),
                    &files,
                    video_writer.as_mut(),
                )?;
                if meta.recycle_pixels {
                    recycled.push(img.data);
                }

                let classes = session.predictor.classes();
                if out.json {
                    let mut rec = json!({
                        "event": "prediction", "frame": frame_num, "source_frame": meta.source_frame,
                        "timestamp_ms": json::round_ms(meta.timestamp_ms), "source": meta.source,
                        "width": p.width, "height": p.height, "image": { "width": p.width, "height": p.height },
                        "boxes": null, "timing": ti.to_api(), "device": session.device,
                        "dtype": session.precision, "saved": saved.map(record_path),
                    });
                    rec["boxes"] = boxes_json(&p, tracks.as_deref(), classes);
                    if let Some(dropped) = meta.dropped {
                        rec["dropped"] = json!(dropped);
                    }
                    files.record(&mut rec);
                    view.record(&mut rec);
                    if tracks.is_some() {
                        rec["frame_index"] = json!(frame_num);
                        if args.reset_tags || multi_source {
                            rec["clip_index"] = json!(clip_index);
                        }
                    }
                    emit(rec)?;
                } else {
                    let summary = box_summary(&p, tracks.as_deref(), classes);
                    let label = format!("{}#{}", meta.source, meta.source_frame);
                    out.human(image_line(&label, count, &summary, ti.total_ms));
                }
            }

            if let Some((err_src, err_frame, msg)) = pending_decode_err.take() {
                failed += 1;
                emit(json!({
                    "event": "error", "source": err_src, "source_frame": err_frame,
                    "error": { "code": "image_decode_failed", "message": msg },
                }))?;
                if !out.json {
                    out.human(format!("{err_src}#{err_frame}: {msg}"));
                }
            }
            if let Some(err) = pending_fatal_err.take() {
                return Err(err);
            }

            if stopped_early {
                break 'sources;
            }
            if let Some(limit) = max_frames
                && frames_processed >= limit
            {
                break 'sources;
            }
            if source_eof && carry_over.is_none() {
                break;
            }
        }
    }

    let (source_frames_seen, dropped) = (options.counts.read(), options.counts.dropped());
    let stop_reason = if stopped_early {
        "interrupted"
    } else if max_frames.is_some_and(|limit| frames_processed >= limit) {
        "max_frames"
    } else {
        "eof"
    };
    let saved_video = video_writer.map(VideoWriter::finish).transpose()?.flatten();
    let mean = session.timing.mean(frames_processed);
    let elapsed_secs = t_all.elapsed().as_secs_f64();
    let fps = if elapsed_secs > 0.0 && frames_processed > 0 {
        ((frames_processed as f64 / elapsed_secs) * 100.0).round() / 100.0
    } else {
        0.0
    };
    let primary_source = source_labels.first().cloned().unwrap_or_default();
    let mut extra = json!({
        "stream": true, "source": primary_source, "frames": frames_processed,
        "source_frames": source_frames_seen, "failed": failed, "boxes": boxes, "fps": fps,
        "tracks": track_counter.total, "stopped_early": stopped_early,
        "stop_reason": stop_reason, "vid_stride": vid_stride,
    });
    if multi_source {
        extra["sources"] = json!(source_labels);
    }
    if notes.newest_only {
        extra["dropped"] = json!(dropped);
    }
    if let Some(limit) = max_frames {
        extra["max_frames"] = json!(limit);
    }
    let done_rec = session.build_done_record(
        args,
        mean,
        elapsed_secs,
        saved_video.as_deref(),
        extra,
        (!out.json).then_some(out),
        track_counter.total,
        batch,
    );
    emit(done_rec)?;
    if !out.json {
        print_effective_human(out, &session.effective);
        let (track_note, tail) =
            session.footer_notes(args, track_counter.total, "frames", saved_video.as_deref());
        let stop_note = if stopped_early { " (stopped early)" } else { "" };
        let dropped_note = if dropped > 0 { format!(", {dropped} dropped") } else { String::new() };
        out.human(format!(
            "{frames_processed} frames ({source_frames_seen} read{dropped_note}, {fps:.1} fps), {boxes} boxes{track_note}{stop_note}; mean {:.1} ms{tail}",
            mean[3]
        ));
    }
    if frames_processed == 0 && failed > 0 && !stopped_early {
        return Err(rt_err("image_decode_failed", "no stream frame could be decoded"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;

    use clap::Parser;
    use folo_data::Image;

    use crate::cli::{Cli, Command};
    use crate::infer::predict::{setup_session, validate_upfront};
    use crate::output::Out;
    use folo_test_support::TestDir;

    use super::*;

    struct ScriptedSource {
        label: String,
        remaining: usize,
        idx: usize,
        stop_after: Option<(usize, Arc<AtomicBool>, CancelSlot)>,
        panic_at: Option<usize>,
        ahead: bool,
    }

    impl FrameSource for ScriptedSource {
        fn reading(&self) -> Reading {
            if self.ahead { Reading::OneAhead } else { Reading::WhenAsked }
        }

        fn next_frame(&mut self, _pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
            if self.panic_at == Some(self.idx) {
                panic!("simulated reader panic");
            }
            if let Some((at, flag, cancel)) = &self.stop_after
                && self.idx == *at
            {
                flag.store(true, Ordering::Relaxed);
                // Block until `FrameReader::drop` calls `cancel_slot.cancel()`, then return a frame that nobody
                // takes. The thread must end anyway, because `Drop` waits for it.
                assert!(
                    cancel.wait_cancelled(Duration::from_secs(5)),
                    "CancelSlot was not cancelled on drop"
                );
            }
            if self.idx >= self.remaining {
                return Ok(None);
            }
            let cur = self.idx;
            self.idx += 1;
            let data = RawFrameData::Image(Image::new(32, 32, [(cur * 40) as u8, 80, 120]));
            Ok(Some(RawFrame {
                data,
                source_frame: cur,
                timestamp_ms: cur as f64 * 33.3,
                source: self.label.clone(),
                reset: false,
            }))
        }
    }

    fn tiny_predict_fixture(name: &str) -> (TestDir, PredictArgs) {
        let dir = TestDir::new(name);
        let model_path = dir.join("tiny.folo");
        let cfg = folo_nn::io::ModelConfig::new("n", 2).unwrap();
        let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(1)).unwrap();
        m.set_classes(vec!["a".into(), "b".into()]).unwrap();
        m.set_imgsz(32);
        m.save(&model_path).unwrap();
        let Command::Predict(args) = Cli::try_parse_from([
            "folo",
            "predict",
            "--model",
            model_path.to_str().unwrap(),
            "--stdin-rgb24",
            "32x32",
            "--device",
            "cpu",
            "--save",
            dir.join("out").to_str().unwrap(),
        ])
        .unwrap()
        .command
        else {
            unreachable!()
        };
        (dir, args)
    }

    #[test]
    fn recycles_skipped_and_saved_pixels_without_overwriting_a_clip_reset() {
        struct Tagged(usize);
        impl FrameSource for Tagged {
            fn next_frame(&mut self, mut pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
                let idx = self.0;
                self.0 += 1;
                assert!(idx <= 6, "read past --max-frames");
                assert_eq!(pixels.is_empty(), idx < 2, "only two buffers for a batch of two");
                // Frame 1 is skipped but resets the clip. Frame 2 uses its buffer and must stay live
                // while we flush frame 0, so only frame 0's pixels are available for frame 3.
                if idx == 2 {
                    assert_eq!(pixels[0], 2);
                } else if idx == 3 {
                    assert_eq!(pixels[0], 1);
                }
                pixels.resize(32 * 32 * 3, 0);
                pixels.fill(idx as u8 + 1);
                Ok(Some(RawFrame {
                    data: RawFrameData::Image(Image { width: 32, height: 32, data: pixels }),
                    source_frame: idx,
                    timestamp_ms: idx as f64,
                    source: "tagged".into(),
                    reset: idx == 1,
                }))
            }
        }

        let (dir, mut args) = tiny_predict_fixture("predict-stream-recycle");
        args.batch = 2;
        args.vid_stride = 2;
        args.max_frames = Some(4);
        args.reset_tags = true;
        args.conf = 1.0;
        args.explicit.push("conf".into());
        let out = Out { json: false };
        let stop = Arc::new(AtomicBool::new(false));
        let run = |args: &mut PredictArgs, label: &str, open: StreamOpenFn, stop: Arc<AtomicBool>| {
            let (_, prepared) = validate_upfront(args).unwrap();
            let session = setup_session(args, prepared, None, out).unwrap();
            run_stream_with_stop(session, vec![(label.into(), open)], args, out, stop)
        };
        run(&mut args, "tagged", Box::new(|_| Ok(Box::new(Tagged(0)))), stop.clone()).unwrap();
        for (i, value) in [1, 3, 5, 7].into_iter().enumerate() {
            let saved = folo_data::read_image(&dir.join(format!("out/frame_{i:06}.png"))).unwrap();
            assert_eq!(saved, Image::new(32, 32, [value; 3]));
        }

        // Decoded encoded-stream (e.g. MJPEG) images stay out of the RGB24 pixel pool across batches.
        struct EncodedOnly(usize, Vec<u8>);
        impl FrameSource for EncodedOnly {
            fn next_frame(&mut self, pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
                assert!(pixels.is_empty(), "decoded encoded frames must stay out of the pixel pool");
                if self.0 >= 4 {
                    return Ok(None);
                }
                let idx = self.0;
                self.0 += 1;
                let bytes = if idx.is_multiple_of(2) { self.1.clone() } else { b"skipped".to_vec() };
                Ok(Some(RawFrame {
                    data: RawFrameData::Encoded(bytes),
                    source_frame: idx,
                    timestamp_ms: idx as f64,
                    source: "encoded".into(),
                    reset: false,
                }))
            }
        }
        let png = folo_data::encode(&Image::new(32, 32, [9, 9, 9]), ImageFormat::Png).unwrap();
        run(&mut args, "encoded", Box::new(move |_| Ok(Box::new(EncodedOnly(0, png)))), stop).unwrap();
    }

    #[test]
    fn graceful_stop_during_read_and_open_and_reader_panic_is_surfaced() {
        let (dir, mut args) = tiny_predict_fixture("predict-stream-stop");
        let out = Out { json: false };
        let fresh_session = |args: &mut PredictArgs| {
            let (_, prepared) = validate_upfront(args).unwrap();
            setup_session(args, prepared, None, out).unwrap()
        };
        // 1. Interrupt while blocked in `next_frame` with `had_child() == true`: worker blocks until
        // `FrameReader::drop` calls `cancel_slot.cancel()`, then returns a frame that nobody takes, and `Drop` still
        // gets to the end of the thread. A frame read ahead blocks during the prediction.
        for ahead in [false, true] {
            let session = fresh_session(&mut args);
            let stop = Arc::new(AtomicBool::new(false));
            let stop_flag = stop.clone();
            let opener: StreamOpenFn = Box::new(move |cancel| {
                cancel.mark_child_for_test();
                Ok(Box::new(ScriptedSource {
                    label: "scripted".into(),
                    remaining: 10,
                    idx: 0,
                    stop_after: Some((2, stop_flag, cancel)),
                    panic_at: None,
                    ahead,
                }))
            });
            run_stream_with_stop(session, vec![("scripted".into(), opener)], &args, out, stop).unwrap();
            assert!(dir.join("out/frame_000000.png").is_file());
            assert!(dir.join("out/frame_000001.png").is_file());
            assert!(!dir.join("out/frame_000002.png").exists());
            std::fs::remove_dir_all(dir.join("out")).unwrap();
        }

        // 2. Interrupt while blocked inside `open()` returns Ok(()) immediately without waiting for network timeout.
        let session = fresh_session(&mut args);
        let stop_open = Arc::new(AtomicBool::new(false));
        let stop_flag = stop_open.clone();
        let (open_rel_tx, open_rel_rx) = mpsc::channel::<()>();
        let blocking_opener: StreamOpenFn = Box::new(move |_| {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = open_rel_rx.recv_timeout(Duration::from_secs(5));
            Err(rt_err("stream_error", "should not reach caller"))
        });
        run_stream_with_stop(session, vec![("slow-open".into(), blocking_opener)], &args, out, stop_open)
            .unwrap();
        drop(open_rel_tx);

        // 3. A worker-thread panic surfaces as `internal` error instead of silent EOF, after the frames before it.
        for ahead in [false, true] {
            let session = fresh_session(&mut args);
            let src_panic = ScriptedSource {
                label: "panic".into(),
                remaining: 5,
                idx: 0,
                stop_after: None,
                panic_at: Some(1),
                ahead,
            };
            let panic_opener: StreamOpenFn = Box::new(move |_| Ok(Box::new(src_panic)));
            let err = run_stream_with_stop(
                session,
                vec![("panic".into(), panic_opener)],
                &args,
                out,
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap_err();
            assert_eq!(err.code.as_str(), "internal", "{err:?}");
            assert!(dir.join("out/frame_000000.png").is_file());
            std::fs::remove_dir_all(dir.join("out")).unwrap();
        }
    }

    #[test]
    fn only_video_files_read_one_frame_ahead_and_never_past_the_limit() {
        /// Counts the reads, and those that got no recycled buffer.
        struct Counted {
            idx: usize,
            ahead: bool,
            seen: Arc<[AtomicUsize; 2]>,
        }
        impl FrameSource for Counted {
            fn reading(&self) -> Reading {
                if self.ahead { Reading::OneAhead } else { Reading::WhenAsked }
            }
            fn next_frame(&mut self, pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
                self.seen[0].fetch_add(1, Ordering::Relaxed);
                self.seen[1].fetch_add(pixels.is_empty().into(), Ordering::Relaxed);
                let idx = self.idx;
                self.idx += 1;
                Ok((idx < 7).then(|| RawFrame {
                    data: RawFrameData::Image(Image::new(32, 32, [(idx * 30) as u8, 80, 120])),
                    source_frame: idx,
                    timestamp_ms: idx as f64,
                    source: "counted".into(),
                    reset: false,
                }))
            }
        }

        let (dir, mut args) = tiny_predict_fixture("predict-stream-ahead");
        let out = Out { json: false };
        // Batch, stride, limit, saved frames, reads with the one at the end, and buffers without reading ahead.
        for (batch, stride, limit, saved, reads, buffers) in [
            (1, 1, None, 7, 8, 1),
            (1, 1, Some(3), 3, 3, 1),
            (1, 2, Some(3), 3, 5, 1),
            (4, 1, Some(6), 6, 6, 4),
            (4, 1, Some(4), 4, 4, 4),
        ] {
            (args.batch, args.vid_stride, args.max_frames) = (batch, stride, limit);
            let mut images = Vec::new();
            for ahead in [false, true] {
                let seen = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
                let counts = seen.clone();
                let open: StreamOpenFn = Box::new(move |cancel| {
                    // Makes the drop wait for the reader, so that a read too many is counted.
                    cancel.mark_child_for_test();
                    Ok(Box::new(Counted { idx: 0, ahead, seen: counts }))
                });
                let (_, prepared) = validate_upfront(&mut args).unwrap();
                let session = setup_session(&args, prepared, None, out).unwrap();
                let stop = Arc::new(AtomicBool::new(false));
                run_stream_with_stop(session, vec![("counted".into(), open)], &args, out, stop).unwrap();
                let case = format!("batch {batch}, stride {stride}, limit {limit:?}, ahead {ahead}");
                assert_eq!(seen[0].load(Ordering::Relaxed), reads, "{case}: reads");
                // One more buffer shows that the request came while the batch still held its own.
                let more = usize::from(ahead && limit != Some(batch as usize));
                assert_eq!(seen[1].load(Ordering::Relaxed), buffers + more, "{case}: buffers");
                let paths = (0..saved).map(|i| dir.join(format!("out/frame_{i:06}.png")));
                images.push(paths.map(|p| folo_data::read_image(&p).unwrap()).collect::<Vec<_>>());
                assert!(!dir.join(format!("out/frame_{saved:06}.png")).exists(), "{case}");
                std::fs::remove_dir_all(dir.join("out")).unwrap();
            }
            assert_eq!(images[0], images[1]);
        }
    }

    #[test]
    fn a_track_counts_once_as_long_as_the_tracker_holds_it() {
        let shown = |ids: &[u64]| -> Vec<TrackedDetection> {
            let bbox = folo_vision::Xyxy::new(0.0, 0.0, 10.0, 10.0);
            let track =
                |&track_id| TrackedDetection { track_id, age: 1, hits: 1, class_id: 0, score: 0.9, bbox };
            ids.iter().map(track).collect()
        };
        let mut c = TrackCounter::default();
        // IDs in the result, IDs of hidden objects, all so far, and how many IDs are kept. A hidden object can come
        // back after any time. ID 4 was never shown, so it only counts once it is.
        for (active, hidden, total, kept) in [
            (&[1, 2][..], &[][..], 2, 2),
            (&[1], &[2, 4], 2, 2),
            (&[], &[1, 2, 4], 2, 2),
            (&[2, 3, 4], &[], 4, 3),
            (&[], &[], 4, 0),
        ] {
            let hidden =
                shown(hidden).into_iter().map(|track| CoastingTrack { track, time_since_update: 90 });
            c.record(&shown(active), &hidden.collect::<Vec<_>>());
            assert_eq!((c.total, c.counted.len()), (total, kept), "{active:?}");
        }
        // The IDs of the next clip start from 1 again.
        c.record(&shown(&[1]), &[]);
        c.reset_clip();
        c.record(&shown(&[1]), &[]);
        assert_eq!((c.total, c.counted.len()), (6, 1));
    }

    #[test]
    fn done_record_reports_actual_stream_batch_size() {
        struct FixedSource {
            reading: Reading,
            remaining: usize,
            idx: usize,
        }
        impl FrameSource for FixedSource {
            fn reading(&self) -> Reading {
                self.reading
            }
            fn next_frame(&mut self, _pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
                if self.idx >= self.remaining {
                    return Ok(None);
                }
                let cur = self.idx;
                self.idx += 1;
                Ok(Some(RawFrame {
                    data: RawFrameData::Image(Image::new(32, 32, [cur as u8, 64, 128])),
                    source_frame: cur,
                    timestamp_ms: cur as f64,
                    source: "fixed".into(),
                    reset: false,
                }))
            }
        }

        let (_dir, mut args) = tiny_predict_fixture("predict-stream-done-batch");
        args.save = None;
        let out = Out { json: true };
        let run_case = |args: &mut PredictArgs, sources: &[Reading], stop: bool| -> serde_json::Value {
            let (_, prepared) = validate_upfront(args).unwrap();
            let session = setup_session(args, prepared, None, out).unwrap();
            let openers = sources
                .iter()
                .map(|&reading| {
                    let open: StreamOpenFn =
                        Box::new(move |_| Ok(Box::new(FixedSource { reading, remaining: 2, idx: 0 })));
                    ("fixed".into(), open)
                })
                .collect();
            let mut records = Vec::new();
            run_stream_with_sink(session, openers, args, out, Arc::new(AtomicBool::new(stop)), |v| {
                records.push(v);
                Ok(())
            })
            .unwrap();
            let done = records.pop().expect("done record");
            assert_eq!(done["event"], "done", "{done}");
            done
        };

        // Live newest-only ignores --batch and omits `"batch"` from `done`.
        args.batch = 8;
        args.every_frame = false;
        args.max_frames = None;
        let live_done = run_case(&mut args, &[Reading::Newest], false);
        assert!(live_done.get("batch").is_none(), "{live_done}");
        assert!(live_done.get("dropped").is_some(), "{live_done}");

        // With --every-frame, live streams batch normally and report `"batch": 8`.
        args.every_frame = true;
        let every_done = run_case(&mut args, &[Reading::Newest], false);
        assert_eq!(every_done.get("batch"), Some(&json!(8)), "{every_done}");
        assert!(every_done.get("dropped").is_none(), "{every_done}");

        // Regular video footage preserves batch reporting, including when mixed with a live stream.
        args.every_frame = false;
        args.batch = 4;
        let footage_done = run_case(&mut args, &[Reading::OneAhead], false);
        assert_eq!(footage_done.get("batch"), Some(&json!(4)), "{footage_done}");
        let mixed_done = run_case(&mut args, &[Reading::OneAhead, Reading::Newest], false);
        assert_eq!(mixed_done.get("batch"), Some(&json!(4)), "{mixed_done}");
        assert!(mixed_done.get("dropped").is_some(), "{mixed_done}");

        // Stopping during a live source before a later footage source opens never ran batched inference.
        args.max_frames = Some(1);
        let early_mixed = run_case(&mut args, &[Reading::Newest, Reading::OneAhead], false);
        assert!(early_mixed.get("batch").is_none(), "{early_mixed}");

        // Interrupting before any source opens omits `"batch"`.
        args.max_frames = None;
        let interrupted = run_case(&mut args, &[Reading::Newest], true);
        assert!(interrupted.get("batch").is_none(), "{interrupted}");
        assert_eq!(interrupted["stop_reason"], "interrupted");
    }
}
