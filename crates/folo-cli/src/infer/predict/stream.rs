//! Streaming frame inference loop for `folo predict` (`--stdin-rgb24`, HTTP/HTTPS MJPEG, etc.).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use folo_api::json;
use folo_data::{Image, ImageFormat};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::PredictArgs;
use crate::output::{CliError, Out, record_path};

use super::super::profile::print_effective_human;
use super::mjpeg::is_truncated_jpeg;
use super::sidecar::Sidecars;
use super::video::CancelSlot;
use super::video_writer::VideoWriter;
use super::{PredictSession, box_summary, boxes_json, image_line, save_frame};

const INTERRUPT_POLL: Duration = Duration::from_millis(50);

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

    /// Whether the next frame may be read before it is needed. Live frames would be old by then.
    fn reads_ahead(&self) -> bool {
        false
    }

    /// Reads one frame. RGB24 sources can overwrite `pixels`, an empty or recycled buffer from this source.
    fn next_frame(&mut self, pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError>;
}

enum NextOutcome {
    Frame(RawFrame),
    Eof,
    Interrupted,
}

enum OpenOutcome {
    Ready(InterruptibleReader),
    Interrupted,
}

/// Request-driven background reader so Ctrl+C unblocks immediately even while opening a stream or waiting on
/// stdin / a live socket / `ffmpeg`, while never reading ahead past `--max-frames` and always terminating
/// spawned video subprocesses on drop or interrupt. Only video files read ahead, by one frame.
struct InterruptibleReader {
    req_tx: Option<mpsc::SyncSender<Vec<u8>>>,
    resp_rx: Option<mpsc::Receiver<Result<Option<RawFrame>, CliError>>>,
    cancel_slot: CancelSlot,
    join: Option<std::thread::JoinHandle<()>>,
    source_fps: Option<f64>,
    reads_ahead: bool,
    /// A frame was asked for and not taken yet.
    requested: bool,
}

impl InterruptibleReader {
    fn open(open: StreamOpenFn, stop: &AtomicBool) -> Result<OpenOutcome, CliError> {
        if stop.load(Ordering::Relaxed) {
            return Ok(OpenOutcome::Interrupted);
        }
        let cancel_slot = CancelSlot::default();
        let worker_cancel = cancel_slot.clone();
        let (open_tx, open_rx) = mpsc::sync_channel::<Result<(Option<f64>, bool), CliError>>(1);
        let (req_tx, req_rx) = mpsc::sync_channel::<Vec<u8>>(0);
        let (resp_tx, resp_rx) = mpsc::sync_channel::<Result<Option<RawFrame>, CliError>>(1);
        let join = std::thread::spawn(move || {
            let mut source =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || open(worker_cancel))) {
                    Ok(Ok(src)) => {
                        if open_tx.send(Ok((src.source_fps(), src.reads_ahead()))).is_err() {
                            return;
                        }
                        src
                    }
                    Ok(Err(e)) => {
                        let _ = open_tx.send(Err(e));
                        return;
                    }
                    Err(_) => {
                        let _ = open_tx.send(Err(rt_err("internal", "stream opener panicked")));
                        return;
                    }
                };
            while let Ok(pixels) = req_rx.recv() {
                let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    source.next_frame(pixels)
                })) {
                    Ok(r) => r,
                    Err(_) => Err(rt_err("internal", "stream reader thread panicked")),
                };
                let stop_after = matches!(res, Ok(None) | Err(_));
                if resp_tx.send(res).is_err() || stop_after {
                    break;
                }
            }
        });
        let (mut req_tx, mut resp_rx, mut join) = (Some(req_tx), Some(resp_rx), Some(join));
        let mut cleanup = |cancel: bool| {
            drop(req_tx.take());
            drop(resp_rx.take());
            if cancel {
                cancel_slot.cancel();
            }
            if cancel_slot.had_child()
                && let Some(j) = join.take()
            {
                let _ = j.join();
            }
        };
        loop {
            match open_rx.recv_timeout(INTERRUPT_POLL) {
                Ok(Ok((source_fps, reads_ahead))) => {
                    return Ok(OpenOutcome::Ready(Self {
                        req_tx,
                        resp_rx,
                        cancel_slot,
                        join,
                        source_fps,
                        reads_ahead,
                        requested: false,
                    }));
                }
                Ok(Err(e)) => {
                    drop(open_rx);
                    cleanup(false);
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Timeout) if stop.load(Ordering::Relaxed) => {
                    drop(open_rx);
                    cleanup(true);
                    return Ok(OpenOutcome::Interrupted);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(rt_err("internal", "stream opener terminated unexpectedly"));
                }
            }
        }
    }

    fn source_fps(&self) -> Option<f64> {
        self.source_fps
    }

    /// Asks for the next frame, into one of the `recycled` buffers, unless one was asked for already.
    fn request(&mut self, recycled: &mut Vec<Vec<u8>>) {
        if !self.requested {
            let pixels = recycled.pop().unwrap_or_default();
            self.requested = self.req_tx.as_ref().is_some_and(|tx| tx.send(pixels).is_ok());
        }
    }

    /// Lets a video file read its next frame during the prediction. [`Self::next`] returns it.
    fn read_ahead(&mut self, recycled: &mut Vec<Vec<u8>>) {
        if self.reads_ahead {
            self.request(recycled);
        }
    }

    fn next(&mut self, recycled: &mut Vec<Vec<u8>>, stop: &AtomicBool) -> Result<NextOutcome, CliError> {
        if stop.load(Ordering::Relaxed) {
            return Ok(NextOutcome::Interrupted);
        }
        self.request(recycled);
        if !std::mem::take(&mut self.requested) {
            return Err(rt_err("internal", "stream reader thread terminated unexpectedly"));
        }
        let Some(ref resp_rx) = self.resp_rx else {
            return Err(rt_err("internal", "stream reader closed"));
        };
        loop {
            match resp_rx.recv_timeout(INTERRUPT_POLL) {
                Ok(Ok(Some(frame))) => return Ok(NextOutcome::Frame(frame)),
                Ok(Ok(None)) => return Ok(NextOutcome::Eof),
                Ok(Err(e)) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if stop.load(Ordering::Relaxed) {
                        return Ok(NextOutcome::Interrupted);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(rt_err("internal", "stream reader thread terminated unexpectedly"));
                }
            }
        }
    }
}

impl Drop for InterruptibleReader {
    fn drop(&mut self) {
        // Drop both channel endpoints BEFORE cancelling/joining so a worker finishing `next_frame()`
        // can never block in `resp_tx.send(...)` while `drop()` waits on `join.join()`.
        drop(self.req_tx.take());
        drop(self.resp_rx.take());
        self.cancel_slot.cancel();
        if self.cancel_slot.had_child()
            && let Some(join) = self.join.take()
        {
            let _ = join.join();
        }
    }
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

/// Bounded unique-track counter for long-running live streams: retains only track IDs seen within the active
/// `ByteTracker` recovery window (`track_buffer + 1` frames) and clears on clip resets, keeping memory O(live).
#[derive(Default)]
struct BoundedTrackCounter {
    live_in_clip: BTreeMap<u64, u64>,
    total: usize,
}

impl BoundedTrackCounter {
    fn reset_clip(&mut self) {
        self.live_in_clip.clear()
    }

    fn record(&mut self, frame_id: u64, track_buffer: u32, active: &[folo_vision::TrackedDetection]) {
        for tr in active {
            if self.live_in_clip.insert(tr.track_id, frame_id).is_none() {
                self.total += 1;
            }
        }
        let retain_after = frame_id.saturating_sub(u64::from(track_buffer).saturating_add(1));
        self.live_in_clip.retain(|_, &mut seen_at| seen_at >= retain_after);
    }

    fn total(&self) -> usize {
        self.total
    }
}

struct FrameMeta {
    decode_ms: f64,
    recycle_pixels: bool,
    source_frame: usize,
    timestamp_ms: f64,
    source: String,
    reset: bool,
}

/// Core streaming inference loop accepting an explicit stop flag (for Ctrl+C and deterministic tests).
pub(super) fn run_stream_with_stop(
    mut session: PredictSession,
    sources: Vec<StreamOpener>,
    args: &PredictArgs,
    out: Out,
    stop: Arc<AtomicBool>,
) -> Result<(), CliError> {
    let eng = |e| crate::engine::engine_error("predict", e);
    let emit = |value: serde_json::Value| -> Result<(), CliError> {
        out.try_record_value(value).map_err(|e| rt_err("io_error", format!("writing stream output: {e}")))
    };
    let source_labels: Vec<String> = sources.iter().map(|(label, _)| label.clone()).collect();
    let multi_source = source_labels.len() > 1;
    let vid_stride = args.vid_stride.max(1);
    let max_frames = args.max_frames;
    let batch_size = args.batch.max(1) as usize;

    let (mut frames_processed, mut source_frames_seen, mut failed, mut boxes) =
        (0usize, 0usize, 0usize, 0usize);
    let mut clip_index = 0u64;
    let mut track_counter = BoundedTrackCounter::default();
    let t_all = Instant::now();
    let mut stopped_early = false;
    let mut video_writer = VideoWriter::from_args(args);
    let mut sidecars = Sidecars::from_args(args, session.predictor.classes());

    'sources: for (src_idx, (_, open)) in sources.into_iter().enumerate() {
        if let Some(limit) = max_frames
            && frames_processed >= limit
        {
            break 'sources;
        }
        let mut reader = match InterruptibleReader::open(open, &stop)? {
            OpenOutcome::Ready(r) => r,
            OpenOutcome::Interrupted => {
                stopped_early = true;
                break 'sources;
            }
        };
        if let (Some(writer), Some(fps)) = (video_writer.as_mut(), reader.source_fps()) {
            writer.set_fps(fps / vid_stride as f64)?;
        }
        let mut local_source_frame = 0usize;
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
        loop {
            if let Some((img, meta)) = carry_over.take() {
                imgs.push(img);
                metas.push(meta);
            }
            let remaining_budget = max_frames.map_or(usize::MAX, |l| l.saturating_sub(frames_processed));
            let target_batch = batch_size.min(remaining_budget);

            while imgs.len() < target_batch && !source_eof {
                let skip = !local_source_frame.is_multiple_of(vid_stride);
                let raw = match reader.next(&mut recycled, &stop) {
                    Ok(NextOutcome::Frame(f)) => f,
                    Ok(NextOutcome::Eof) => {
                        source_eof = true;
                        break;
                    }
                    Ok(NextOutcome::Interrupted) => {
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
                local_source_frame += 1;
                source_frames_seen += 1;
                pending_reset |= raw.reset;

                if skip {
                    if let RawFrameData::Image(img) = raw.data {
                        recycled.push(img.data);
                    }
                    continue;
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
                let tracks = session.track_frame(&mut p, meta.decode_ms, |trk, active| {
                    track_counter.record(trk.frame_id(), trk.config().track_buffer, active);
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
        "tracks": track_counter.total(), "stopped_early": stopped_early,
        "stop_reason": stop_reason, "vid_stride": vid_stride,
    });
    if multi_source {
        extra["sources"] = json!(source_labels);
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
        track_counter.total(),
    );
    emit(done_rec)?;
    if !out.json {
        print_effective_human(out, &session.effective);
        let (track_note, tail) =
            session.footer_notes(args, track_counter.total(), "frames", saved_video.as_deref());
        let stop_note = if stopped_early { " (stopped early)" } else { "" };
        out.human(format!(
            "{frames_processed} frames ({source_frames_seen} read, {fps:.1} fps), {boxes} boxes{track_note}{stop_note}; mean {:.1} ms{tail}",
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
        fn reads_ahead(&self) -> bool {
            self.ahead
        }

        fn next_frame(&mut self, _pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
            if self.panic_at == Some(self.idx) {
                panic!("simulated reader panic");
            }
            if let Some((at, flag, cancel)) = &self.stop_after
                && self.idx == *at
            {
                flag.store(true, Ordering::Relaxed);
                // Block until `InterruptibleReader::drop` calls `cancel_slot.cancel()`, then return a frame
                // to prove `Drop` drops `resp_rx` before joining the worker (no rendezvous deadlock).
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
        // `InterruptibleReader::drop` calls `cancel_slot.cancel()`, then returns a frame to verify `Drop`
        // drops `resp_rx` before `join.join()` (no deadlock). A frame read ahead blocks during the prediction.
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
            fn reads_ahead(&self) -> bool {
                self.ahead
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
    fn bounded_track_counter_prunes_retired_ids_and_counts_across_resets() {
        let mk = |track_id: u64| folo_vision::TrackedDetection {
            track_id,
            age: 1,
            hits: 1,
            class_id: 0,
            score: 0.9,
            bbox: folo_vision::Xyxy::new(0.0, 0.0, 10.0, 10.0),
        };
        let mut c = BoundedTrackCounter::default();
        c.record(1, 2, &[mk(1), mk(2)]);
        c.record(2, 2, &[mk(1)]);
        // By frame 5 with track_buffer = 2, track 2 (seen at frame 1) is pruned (`5 - 3 = 2 > 1`),
        // while track 1 (seen at frame 2) is kept for its last possible recovery step and pruned on frame 6.
        c.record(5, 2, &[mk(3)]);
        assert_eq!(c.total(), 3);
        assert!(
            !c.live_in_clip.contains_key(&2)
                && c.live_in_clip.contains_key(&1)
                && c.live_in_clip.contains_key(&3)
        );
        c.record(6, 2, &[]);
        assert_eq!(c.live_in_clip.len(), 1);
        assert!(c.live_in_clip.contains_key(&3));
        // Resetting clip clears live IDs and counts fresh ID 1 as a new clip track.
        c.reset_clip();
        assert!(c.live_in_clip.is_empty());
        c.record(1, 2, &[mk(1)]);
        assert_eq!(c.total(), 4);
    }
}
