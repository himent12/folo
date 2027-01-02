//! The thread that reads the frames of a stream, so that Ctrl+C works while it opens or waits for one.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::bench::rt_err;
use crate::output::CliError;

use super::mjpeg::is_truncated_jpeg;
use super::stream::{FrameSource, RawFrame, RawFrameData, StreamOpenFn};
use super::video::CancelSlot;

const INTERRUPT_POLL: Duration = Duration::from_millis(50);

/// When a source reads its next frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reading {
    /// Once it is needed. Nothing is left out, and nothing is read past `--max-frames`.
    WhenAsked,
    /// During the prediction of the one before. For video files, whose frames don't get old.
    OneAhead,
    /// All the time. Only the newest frame waits, so a slow prediction doesn't fall behind a camera.
    Newest,
}

/// What [`FrameReader::next`] found.
pub(super) enum NextFrame {
    Frame(RawFrame),
    Eof,
    Interrupted,
}

/// Frames of all sources of a run. Final once the readers are dropped.
#[derive(Default)]
pub(super) struct FrameCounts {
    read: AtomicUsize,
    dropped: AtomicUsize,
}

impl FrameCounts {
    delegate_methods! {
        /// Also counts the frames that `--vid-stride` skips and those that were [dropped](Self::dropped), but not one that
        /// was read ahead and never used.
        pub(super) fn read(&self) -> usize { self.read.load(Ordering::Relaxed) }
        /// Frames that [`Reading::Newest`] left out because a newer one came or the run ended.
        pub(super) fn dropped(&self) -> usize { self.dropped.load(Ordering::Relaxed) }
    }
}

/// How a run reads its streams.
#[derive(Clone)]
pub(super) struct ReadOptions {
    /// Uses every frame of a live source too.
    pub(super) every_frame: bool,
    pub(super) vid_stride: usize,
    pub(super) counts: Arc<FrameCounts>,
}

#[derive(Default)]
struct Desk {
    /// The buffer for the frame that was asked for.
    asked: Option<Vec<u8>>,
    frame: Option<RawFrame>,
    /// The end of the stream or an error. It comes after `frame`.
    end: Option<Result<(), CliError>>,
    /// Buffers for [`Reading::Newest`], which doesn't wait to be asked.
    spare: Vec<Vec<u8>>,
    /// Frames of this source that were counted.
    position: usize,
    /// A frame that `--vid-stride` skipped began a new clip.
    reset: bool,
    closed: bool,
}

impl Desk {
    /// Counts a frame. Returns it if `--vid-stride` uses it, and its buffer if not.
    fn count(&mut self, mut frame: RawFrame, options: &ReadOptions) -> Result<RawFrame, Vec<u8>> {
        options.counts.read.fetch_add(1, Ordering::Relaxed);
        let used = self.position.is_multiple_of(options.vid_stride);
        self.position += 1;
        self.reset |= frame.reset;
        bail_if!(!used, frame.into_pixels());
        frame.reset = std::mem::take(&mut self.reset);
        Ok(frame)
    }
}

/// What the reading thread and the prediction share.
#[derive(Default)]
struct Shared {
    desk: Mutex<Desk>,
    changed: Condvar,
}

impl Shared {
    delegate_methods! {
        fn lock(&self) -> MutexGuard<'_, Desk> { self.desk.lock().unwrap_or_else(PoisonError::into_inner) }
        /// Waits for a request. None when the reader was dropped.
        fn wait_until_asked(&self) -> Option<Vec<u8>> {
            let waiting = |desk: &mut Desk| !desk.closed && desk.asked.is_none();
            let mut desk = self.changed.wait_while(self.lock(), waiting).unwrap_or_else(PoisonError::into_inner);
            desk.asked.take().filter(|_| !desk.closed)
        }
    }
}

/// The side of the reading thread.
struct Worker {
    source: Box<dyn FrameSource>,
    shared: Arc<Shared>,
    reading: Reading,
    options: ReadOptions,
}

impl Worker {
    fn run(mut self) {
        let mut pixels = Vec::new();
        loop {
            if self.reading != Reading::Newest {
                let Some(asked) = self.shared.wait_until_asked() else { return };
                pixels = asked;
            }
            let read = catch_unwind(AssertUnwindSafe(|| self.source.next_frame(pixels)))
                .unwrap_or_else(|_| Err(rt_err("internal", "stream reader thread panicked")));
            let mut desk = self.shared.lock();
            if desk.closed {
                return;
            }
            let frame = match read {
                Ok(Some(frame)) => frame,
                end => {
                    desk.end = Some(end.map(|_| ()));
                    return self.shared.changed.notify_all();
                }
            };
            pixels = if self.reading == Reading::Newest {
                match desk.count(frame, &self.options) {
                    Ok(frame) => self.put(&mut desk, frame),
                    Err(pixels) => pixels,
                }
            } else {
                // It counts once it is taken. After Ctrl+C that may never happen.
                desk.frame = Some(frame);
                self.shared.changed.notify_all();
                Vec::new()
            };
        }
    }

    /// Hands over the newest frame and returns the buffer for the next one.
    fn put(&self, desk: &mut Desk, frame: RawFrame) -> Vec<u8> {
        // A picture that was cut off on the way would replace a good one and then fail to decode.
        let old = if desk.frame.is_some() && frame.is_cut_off() {
            Some(frame)
        } else {
            self.shared.changed.notify_all();
            desk.frame.replace(frame)
        };
        match old {
            Some(old) => {
                self.options.counts.dropped.fetch_add(1, Ordering::Relaxed);
                old.into_pixels()
            }
            None => desk.spare.pop().unwrap_or_default(),
        }
    }
}

impl RawFrame {
    delegate_methods! {
        /// The buffer for the next frame. Encoded frames have none to give.
        fn into_pixels(self) -> Vec<u8> { match self.data { RawFrameData::Image(img) => img.data, RawFrameData::Encoded(_) => Vec::new() } }
        fn is_cut_off(&self) -> bool { matches!(&self.data, RawFrameData::Encoded(bytes) if is_truncated_jpeg(bytes)) }
    }
}

/// One open stream. Dropping it ends the thread and any `ffmpeg` behind it.
pub(super) struct FrameReader {
    shared: Arc<Shared>,
    cancel_slot: CancelSlot,
    join: Option<JoinHandle<()>>,
    options: ReadOptions,
    source_fps: Option<f64>,
    live: bool,
    reading: Reading,
    /// A frame was asked for and not taken yet.
    requested: bool,
}

impl FrameReader {
    /// None when `stop` was set before the stream was open.
    pub(super) fn open(
        open: StreamOpenFn,
        options: &ReadOptions,
        stop: &AtomicBool,
    ) -> Result<Option<Self>, CliError> {
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        // Dropping it cleans up, also when the stream did not open.
        let mut reader = Self {
            shared: Arc::default(),
            cancel_slot: CancelSlot::default(),
            join: None,
            options: options.clone(),
            source_fps: None,
            live: false,
            reading: Reading::WhenAsked,
            requested: false,
        };
        let (shared, cancel, options) = (reader.shared.clone(), reader.cancel_slot.clone(), options.clone());
        // Without room for a message, the thread only starts to read if the stream is taken here. The receiver has to
        // be declared after `reader`, so that it is gone when dropping that waits for the thread.
        let (open_tx, open_rx) = mpsc::sync_channel::<Result<(Option<f64>, bool, Reading), CliError>>(0);
        reader.join = Some(std::thread::spawn(move || {
            let opened = catch_unwind(AssertUnwindSafe(move || open(cancel)))
                .unwrap_or_else(|_| Err(rt_err("internal", "stream opener panicked")));
            let source = match opened {
                Ok(source) => source,
                Err(e) => {
                    let _ = open_tx.send(Err(e));
                    return;
                }
            };
            let live = source.reading() == Reading::Newest;
            let reading = if live && options.every_frame { Reading::WhenAsked } else { source.reading() };
            if open_tx.send(Ok((source.source_fps(), live, reading))).is_ok() {
                Worker { source, shared, reading, options }.run();
            }
        }));
        loop {
            match open_rx.recv_timeout(INTERRUPT_POLL) {
                Ok(Ok(opened)) => {
                    (reader.source_fps, reader.live, reader.reading) = opened;
                    return Ok(Some(reader));
                }
                Ok(Err(e)) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) if stop.load(Ordering::Relaxed) => {
                    return Ok(None);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(rt_err("internal", "stream opener terminated unexpectedly"));
                }
            }
        }
    }

    delegate_methods! {
        /// Source frame rate reported by the underlying stream.
        pub(super) fn source_fps(&self) -> Option<f64> { self.source_fps }
        /// Whether a frame gets old while it waits.
        pub(super) fn is_live(&self) -> bool { self.live }
        /// Whether only the newest frame waits for the prediction.
        pub(super) fn newest_only(&self) -> bool { self.reading == Reading::Newest }
        /// Asks for the next frame, into one of the `recycled` buffers, unless one was asked for already.
        fn request(&mut self, recycled: &mut Vec<Vec<u8>>) {
            if self.reading == Reading::Newest { self.shared.lock().spare.append(recycled); }
            else if !self.requested { self.requested = true; self.shared.lock().asked = Some(recycled.pop().unwrap_or_default()); self.shared.changed.notify_all(); }
        }
        /// Lets a video file read its next frame during the prediction. [`Self::next`] returns it.
        pub(super) fn read_ahead(&mut self, recycled: &mut Vec<Vec<u8>>) { if self.reading == Reading::OneAhead { self.request(recycled); } }
    }

    /// Waits for the next frame that `--vid-stride` uses. With [`Reading::Newest`] that is the newest one, and never one
    /// that was returned before.
    pub(super) fn next(
        &mut self,
        recycled: &mut Vec<Vec<u8>>,
        stop: &AtomicBool,
    ) -> Result<NextFrame, CliError> {
        while !stop.load(Ordering::Relaxed) {
            self.request(recycled);
            let frame = match self.wait(stop)? {
                NextFrame::Frame(frame) if self.reading != Reading::Newest => frame,
                // The thread has counted that one.
                found => return Ok(found),
            };
            let counted = self.shared.lock().count(frame, &self.options);
            match counted {
                Ok(frame) => return Ok(NextFrame::Frame(frame)),
                Err(pixels) if pixels.is_empty() => {}
                Err(pixels) => recycled.push(pixels),
            }
        }
        Ok(NextFrame::Interrupted)
    }

    /// Waits for what the thread hands over.
    fn wait(&mut self, stop: &AtomicBool) -> Result<NextFrame, CliError> {
        let mut desk = self.shared.lock();
        loop {
            if let Some(frame) = desk.frame.take() {
                // Not earlier. After an interruption the thread still reads the frame that was asked for.
                self.requested = false;
                return Ok(NextFrame::Frame(frame));
            }
            if let Some(end) = desk.end.take() {
                return end.map(|()| NextFrame::Eof);
            }
            // The thread hands over its last result before it ends, and it needs the lock for that.
            if self.join.as_ref().is_none_or(JoinHandle::is_finished) {
                return Err(rt_err("internal", "stream reader thread terminated unexpectedly"));
            }
            let waited = self.shared.changed.wait_timeout(desk, INTERRUPT_POLL);
            let timeout;
            (desk, timeout) = waited.unwrap_or_else(PoisonError::into_inner);
            if timeout.timed_out() && stop.load(Ordering::Relaxed) {
                return Ok(NextFrame::Interrupted);
            }
        }
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        // The thread only needs the lock for a moment, so the join cannot wait for a frame nobody takes.
        let mut desk = self.shared.lock();
        desk.closed = true;
        if self.reading == Reading::Newest && desk.frame.take().is_some() {
            self.options.counts.dropped.fetch_add(1, Ordering::Relaxed);
        }
        drop(desk);
        self.shared.changed.notify_all();
        self.cancel_slot.cancel();
        // Without a child process, a read can take as long as its timeout. The thread ends after it.
        if self.cancel_slot.had_child()
            && let Some(join) = self.join.take()
        {
            let _ = join.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_data::Image;

    use super::*;

    type Sent = Result<Option<RawFrameData>, CliError>;

    /// A source whose frames the test sends. Each `send` returns once the reader took the frame, so the one before it
    /// is handed over by then.
    struct Fed {
        frames: mpsc::Receiver<Sent>,
        reading: Reading,
        position: usize,
        seen: Arc<Seen>,
    }

    #[derive(Default)]
    struct Seen {
        reads: AtomicUsize,
        /// Reads that got no buffer.
        empty: AtomicUsize,
    }

    impl Seen {
        /// Until the thread began this many reads. Then it has handed over all frames before the last one.
        fn wait_for_reads(&self, count: usize) {
            while self.reads.load(Ordering::Relaxed) < count {
                std::thread::yield_now();
            }
        }
    }

    impl FrameSource for Fed {
        fn reading(&self) -> Reading {
            self.reading
        }

        fn next_frame(&mut self, pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
            self.seen.empty.fetch_add(pixels.is_empty().into(), Ordering::Relaxed);
            self.seen.reads.fetch_add(1, Ordering::Relaxed);
            let Some(data) = self.frames.recv().unwrap_or(Ok(None))? else { return Ok(None) };
            self.position += 1;
            Ok(Some(RawFrame {
                data,
                source_frame: self.position - 1,
                timestamp_ms: 0.0,
                source: "fed".into(),
                reset: false,
            }))
        }
    }

    struct Test {
        send: mpsc::SyncSender<Sent>,
        reader: FrameReader,
        counts: Arc<FrameCounts>,
        seen: Arc<Seen>,
        recycled: Vec<Vec<u8>>,
    }

    impl Test {
        delegate_methods! {
            fn new(reading: Reading, every_frame: bool, vid_stride: usize) -> Self {
                let (send, frames) = mpsc::sync_channel(0);
                let (counts, seen) = (Arc::<FrameCounts>::default(), Arc::<Seen>::default());
                let options = ReadOptions { every_frame, vid_stride, counts: counts.clone() };
                let source = Fed { frames, reading, position: 0, seen: seen.clone() };
                let open: StreamOpenFn = Box::new(move |_| Ok(Box::new(source)));
                let reader = FrameReader::open(open, &options, &AtomicBool::new(false)).unwrap().unwrap();
                Self { send, reader, counts, seen, recycled: Vec::new() }
            }
            fn image(&self) { self.send.send(Ok(Some(RawFrameData::Image(Image::new(2, 2, [1; 3]))))).unwrap(); }
            fn jpeg(&self, bytes: &[u8]) { self.send.send(Ok(Some(RawFrameData::Encoded(bytes.to_vec())))).unwrap(); }
            fn end(&self) { self.send.send(Ok(None)).unwrap(); }
            /// Frames that were read and those that were dropped, once the reader is gone.
            fn counts(self) -> (usize, usize) { drop(self.reader); (self.counts.read(), self.counts.dropped()) }
        }

        /// The number of the next frame, or None at the end.
        fn next(&mut self) -> Result<Option<usize>, CliError> {
            match self.reader.next(&mut self.recycled, &AtomicBool::new(false))? {
                NextFrame::Frame(frame) => {
                    let number = frame.source_frame;
                    let pixels = frame.into_pixels();
                    if !pixels.is_empty() {
                        self.recycled.push(pixels);
                    }
                    Ok(Some(number))
                }
                NextFrame::Eof => Ok(None),
                NextFrame::Interrupted => panic!("interrupted"),
            }
        }

        /// Asks for a frame and stops the run once the thread began read number `reads`.
        fn interrupt_during_read(&mut self, reads: usize) {
            let (stop, seen) = (AtomicBool::new(false), self.seen.clone());
            let found = std::thread::scope(|scope| {
                scope.spawn(|| {
                    seen.wait_for_reads(reads);
                    stop.store(true, Ordering::Relaxed);
                });
                self.reader.next(&mut self.recycled, &stop).unwrap()
            });
            assert!(matches!(found, NextFrame::Interrupted));
        }
    }

    #[test]
    fn a_live_source_keeps_only_its_newest_frame_and_gives_it_before_the_end() {
        for (vid_stride, newest, dropped) in [(1, 5, 5), (2, 4, 2), (4, 4, 1)] {
            let mut t = Test::new(Reading::Newest, false, vid_stride);
            assert!(t.reader.is_live() && t.reader.newest_only());
            (0..6).for_each(|_| t.image());
            t.end();
            assert_eq!(t.next().unwrap(), Some(newest), "stride {vid_stride}");
            assert_eq!(t.next().unwrap(), None);
            assert_eq!(t.counts(), (6, dropped), "stride {vid_stride}");
        }

        let mut t = Test::new(Reading::Newest, false, 1);
        t.image();
        t.send.send(Err(rt_err("stream_error", "gone"))).unwrap();
        assert_eq!(t.next().unwrap(), Some(0));
        assert_eq!(t.next().unwrap_err().code.as_str(), "stream_error");
        assert_eq!(t.counts(), (1, 0));
    }

    #[test]
    fn a_live_source_needs_three_buffers() {
        let mut t = Test::new(Reading::Newest, false, 1);
        for round in 0..8 {
            // The second one is only taken once the first is handed over, and then the reader has a buffer again.
            (0..3).for_each(|_| t.image());
            assert!(t.next().unwrap().is_some(), "round {round}");
        }
        t.end();
        t.next().unwrap();
        let empty = t.seen.empty.load(Ordering::Relaxed);
        assert!(empty <= 3, "{empty}");
    }

    #[test]
    fn every_frame_of_a_live_source_comes_in_order() {
        let mut t = Test::new(Reading::Newest, true, 2);
        assert!(t.reader.is_live() && !t.reader.newest_only());
        let send = t.send.clone();
        let feeder = std::thread::spawn(move || {
            for _ in 0..6 {
                send.send(Ok(Some(RawFrameData::Image(Image::new(2, 2, [1; 3]))))).unwrap();
            }
            send.send(Ok(None)).unwrap();
        });
        for number in [Some(0), Some(2), Some(4), None] {
            assert_eq!(t.next().unwrap(), number);
        }
        feeder.join().unwrap();
        assert_eq!(t.seen.empty.load(Ordering::Relaxed), 1);
        assert_eq!(t.counts(), (6, 0));
    }

    #[test]
    fn the_frame_that_was_asked_for_still_comes_after_an_interruption() {
        let mut t = Test::new(Reading::OneAhead, false, 1);
        t.interrupt_during_read(1);
        assert!(t.reader.requested);
        for number in 0..3 {
            t.image();
            assert_eq!(t.next().unwrap(), Some(number));
            t.reader.read_ahead(&mut t.recycled);
        }
        t.end();
        assert_eq!(t.next().unwrap(), None);
        assert_eq!(t.counts(), (3, 0));
    }

    #[test]
    fn a_frame_read_ahead_counts_only_once_it_is_used() {
        for vid_stride in [1, 4] {
            let mut t = Test::new(Reading::OneAhead, false, vid_stride);
            let send = t.send.clone();
            let feeder = std::thread::spawn(move || {
                let image = || Ok(Some(RawFrameData::Image(Image::new(2, 2, [1; 3]))));
                (0..2).for_each(|_| send.send(image()).unwrap());
                send
            });
            assert_eq!(t.next().unwrap(), Some(0));
            t.reader.read_ahead(&mut t.recycled);
            let send = feeder.join().unwrap();
            while t.reader.shared.lock().frame.is_none() {
                std::thread::yield_now();
            }
            // One frame, also if --vid-stride skips it.
            assert!(send.try_send(Ok(None)).is_err() && t.seen.reads.load(Ordering::Relaxed) == 2);
            let found = t.reader.next(&mut t.recycled, &AtomicBool::new(true)).unwrap();
            assert!(matches!(found, NextFrame::Interrupted));
            assert_eq!(t.counts(), (1, 0), "stride {vid_stride}");
        }
    }

    #[test]
    fn the_frames_that_the_stride_skipped_count_before_the_next_used_one_comes() {
        for reading in [Reading::WhenAsked, Reading::OneAhead, Reading::Newest] {
            let mut t = Test::new(reading, false, 4);
            let send = t.send.clone();
            let feeder = std::thread::spawn(move || {
                let image = || Ok(Some(RawFrameData::Image(Image::new(2, 2, [1; 3]))));
                (0..3).for_each(|_| send.send(image()).unwrap());
            });
            assert_eq!(t.next().unwrap(), Some(0));
            t.interrupt_during_read(4);
            feeder.join().unwrap();
            assert_eq!(t.counts(), (3, 0), "{reading:?}");
        }
    }

    #[test]
    fn a_stream_that_opens_after_the_stop_is_not_read() {
        let (stop, seen) = (Arc::<AtomicBool>::default(), Arc::<Seen>::default());
        let counts = Arc::<FrameCounts>::default();
        let options = ReadOptions { every_frame: false, vid_stride: 1, counts: counts.clone() };
        let (_, frames) = mpsc::sync_channel(0);
        let source = Fed { frames, reading: Reading::Newest, position: 0, seen: seen.clone() };
        let stopped = stop.clone();
        let open: StreamOpenFn = Box::new(move |cancel| {
            // Makes the drop wait for the thread.
            cancel.mark_child_for_test();
            stopped.store(true, Ordering::Relaxed);
            assert!(cancel.wait_cancelled(Duration::from_secs(5)));
            Ok(Box::new(source))
        });
        assert!(FrameReader::open(open, &options, &stop).unwrap().is_none());
        assert_eq!((seen.reads.load(Ordering::Relaxed), counts.read()), (0, 0));
    }

    #[test]
    fn a_cut_off_picture_does_not_replace_a_good_one() {
        // The start, the scan and two bytes of its data. Only the good one has an end.
        let good = [0xff, 0xd8, 0xff, 0xda, 0, 2, 1, 2, 0xff, 0xd9];
        let cut_off = &good[..8];
        assert!(is_truncated_jpeg(cut_off) && !is_truncated_jpeg(&good));
        for (frames, used) in [([&good, cut_off], 0), ([cut_off, &good], 1), ([&good, &good[..]], 1)] {
            let mut t = Test::new(Reading::Newest, false, 1);
            frames.iter().for_each(|bytes| t.jpeg(bytes));
            t.end();
            assert_eq!(t.next().unwrap(), Some(used));
            assert_eq!(t.counts(), (2, 1));
        }
    }

    #[test]
    fn the_thread_of_a_live_source_ends_once_nobody_takes_frames() {
        let t = Test::new(Reading::Newest, false, 1);
        t.image();
        t.image();
        let (send, counts) = (t.send.clone(), t.counts.clone());
        drop(t);
        let (read, dropped) = (counts.read(), counts.dropped());
        assert_eq!(read, dropped);
        // It waits for a frame that it may still take, and then it is gone.
        let sent = (0..3).take_while(|_| send.send(Ok(Some(RawFrameData::Encoded(Vec::new())))).is_ok());
        assert!(sent.count() <= 1);
        assert_eq!((counts.read(), counts.dropped()), (read, dropped));
    }
}
