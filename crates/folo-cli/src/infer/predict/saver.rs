//! Ordered background saves for `folo predict --save` on image folders. Workers draw, encode, write and sync each
//! copy into a temporary file, and its labels and crops with it. The caller renames the files and prints the records
//! strictly in input order.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, TryRecvError, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use folo_data::Image;
use folo_vision::{Detection, TrackedDetection};
use serde_json::Value;

use crate::bench::rt_err;
use crate::output::{CliError, Out};
use crate::output_file::{StagedFile, ensure_parent, parent_dir};

use super::save::{Destination, copy_format};
use super::sidecar::{ImageFiles, Sidecars, StagedFiles};
use super::video_writer::VideoWriter;
use super::{draw, save_error, stage_copy};

const MAX_WORKERS: usize = 8;
/// Unpublished pixels held at once, so large photos cannot pile up behind a slow disk.
const MAX_PENDING_BYTES: usize = 256 << 20;

/// The output of one image, printed once its copy is in place.
pub(super) struct Report {
    pub(super) record: Option<Value>,
    pub(super) line: String,
}

impl Report {
    fn print(self, out: Out) {
        if let Some(record) = self.record {
            let _ = out.try_record_value(record);
        }
        out.human(self.line);
    }
}

/// A predicted image and what to draw on it.
pub(super) struct Frame {
    pub(super) canvas: Image,
    pub(super) detections: Vec<Detection>,
    pub(super) tracks: Option<Vec<TrackedDetection>>,
}

impl Frame {
    fn draw(&mut self) {
        draw(&mut self.canvas, self.tracks.as_deref(), &self.detections);
    }
}

/// Where the files of one image go.
pub(super) struct Outputs<'a> {
    pub(super) copy: &'a Destination,
    /// The planned path of the label file in `files`.
    pub(super) label: Option<&'a Destination>,
    pub(super) files: ImageFiles,
}

/// The synced files of one image, with its drawn pixels when a video needs them too.
struct StagedImage {
    copy: StagedFile,
    files: StagedFiles,
    pixels: Option<Image>,
}

type Staged = Result<StagedImage, CliError>;

struct Job {
    frame: Frame,
    files: ImageFiles,
    path: PathBuf,
    keep_pixels: bool,
    done: SyncSender<Staged>,
}

impl Job {
    fn run(self) {
        let Self { mut frame, files, path, keep_pixels, done } = self;
        let stage = || {
            // Crops show the image without boxes.
            let files = files.stage(&frame.canvas)?;
            frame.draw();
            let copy = stage_copy(&frame.canvas, &path, copy_format(&path))?;
            Ok(StagedImage { copy, files, pixels: keep_pixels.then_some(frame.canvas) })
        };
        // A failed send drops the staged files, which removes them.
        let _ = done.send(stage());
    }
}

struct Copy<'a> {
    destination: &'a Destination,
    label: Option<&'a Destination>,
    bytes: usize,
    staged: Receiver<Staged>,
}

impl Copy<'_> {
    /// Stands in for the result of a worker that panicked, or that no worker was left to make.
    fn lost(&self) -> Staged {
        let path = folo_api::json::path(self.destination.path());
        Err(rt_err("internal", format!("cannot write {path}: the thread saving it stopped unexpectedly")))
    }
}

/// Saves copies in the background and reports images in input order.
///
/// Dropping it, for example after an error, waits for the workers and removes every copy that was not published.
pub(super) struct Saver<'a> {
    out: Out,
    video: Option<VideoWriter>,
    /// Checks the folders of labels and crops.
    pub(super) sidecars: Option<Sidecars>,
    jobs: Option<Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
    pending: VecDeque<(Option<Copy<'a>>, Report)>,
    pending_bytes: usize,
    max_pending_bytes: usize,
    /// Runs once, when the saver first waits for a copy.
    #[cfg(test)]
    before_wait: Option<Box<dyn FnOnce()>>,
}

impl<'a> Saver<'a> {
    /// Uses up to `threads` workers. Without any, every copy is made on the calling thread.
    pub(super) fn new(out: Out, video: Option<VideoWriter>, threads: usize) -> Self {
        let (jobs, queue) = channel::<Job>();
        let queue = Arc::new(Mutex::new(queue));
        let cancelled = Arc::new(AtomicBool::new(false));
        let spawn = |_| {
            let (queue, cancelled) = (queue.clone(), cancelled.clone());
            let work = move || {
                loop {
                    let job = queue.lock().expect("workers only wait under the lock").recv();
                    let Ok(job) = job else { return };
                    if !cancelled.load(Ordering::Relaxed) {
                        job.run();
                    }
                }
            };
            std::thread::Builder::new().name("folo-save".into()).spawn(work).ok()
        };
        let workers = (0..threads).map_while(spawn).collect();
        Self {
            out,
            video,
            sidecars: None,
            jobs: Some(jobs),
            workers,
            cancelled,
            pending: VecDeque::new(),
            pending_bytes: 0,
            max_pending_bytes: MAX_PENDING_BYTES,
            #[cfg(test)]
            before_wait: None,
        }
    }

    /// The worker count for `copies` images. One copy has nothing to overlap with.
    pub(super) fn threads(copies: usize) -> usize {
        if copies < 2 {
            return 0;
        }
        std::thread::available_parallelism().map_or(4, usize::from).min(MAX_WORKERS).min(copies)
    }

    /// Publishes everything pending if opening one of `inputs` could block, as a FIFO does until something writes to
    /// it. Finished images and a failed save are then known before the wait.
    pub(super) fn before_open<'p>(
        &mut self,
        mut inputs: impl Iterator<Item = &'p Path>,
    ) -> Result<(), CliError> {
        if !self.pending.is_empty() && inputs.any(|path| !path.is_file()) {
            self.finish()?;
        }
        Ok(())
    }

    /// Publishes the oldest images until there is room for another one with `bytes` of pixels to save.
    fn make_room(&mut self, bytes: usize) -> Result<(), CliError> {
        while self.pending.len() >= 2 * self.workers.len().max(1)
            || (bytes > 0
                && self.pending_bytes > 0
                && self.pending_bytes.saturating_add(bytes) > self.max_pending_bytes)
        {
            self.publish_next()?;
        }
        Ok(())
    }

    /// Prints `report` after those of all earlier images.
    pub(super) fn report(&mut self, report: Report) -> Result<(), CliError> {
        self.make_room(0)?;
        self.pending.push_back((None, report));
        self.publish_ready()
    }

    /// Adds a drawn `frame` to the video, then prints `report`. For runs without `--save`.
    pub(super) fn draw(&mut self, mut frame: Frame, report: Report) -> Result<(), CliError> {
        if let Some(video) = &mut self.video {
            frame.draw();
            video.write_frame(&frame.canvas)?;
        }
        self.report(report)
    }

    /// Saves a drawn copy of `frame` with its labels and crops, then prints `report`. An error can belong to this
    /// image or an earlier one.
    pub(super) fn save(
        &mut self,
        outputs: Outputs<'a>,
        frame: Frame,
        report: Report,
    ) -> Result<(), CliError> {
        let Outputs { copy: destination, label, files } = outputs;
        let bytes = frame.canvas.data.len();
        self.make_room(bytes)?;
        let ready = destination.planned().is_some_and(|path| parent_dir(path).is_dir())
            && label.is_none_or(|label| label.planned().is_some())
            && files.folders_exist();
        if !ready {
            // This image fails, or creates folders, only once every earlier one has succeeded.
            self.finish()?;
            let path = destination.output()?;
            label.map(Destination::output).transpose()?;
            ensure_parent(path).map_err(|e| save_error(path, e))?;
        }
        if let Some(Err(e)) = self.sidecars.as_mut().map(|sidecars| sidecars.prepare(&files)) {
            self.finish()?;
            return Err(e);
        }
        let (done, staged) = sync_channel(1);
        let path = destination.path().to_owned();
        let job = Job { frame, files, path, keep_pixels: self.video.is_some(), done };
        match &self.jobs {
            // Fails only once every worker has panicked. The job goes with it, so `staged` reports that in order.
            Some(jobs) if !self.workers.is_empty() => drop(jobs.send(job)),
            _ => job.run(),
        }
        self.pending.push_back((Some(Copy { destination, label, bytes, staged }), report));
        self.pending_bytes += bytes;
        self.publish_ready()
    }

    /// Publishes the oldest images up to the first copy that is still being made.
    fn publish_ready(&mut self) -> Result<(), CliError> {
        while let Some((copy, _)) = self.pending.front() {
            let staged = match copy.as_ref().map(|c| (c, c.staged.try_recv())) {
                Some((_, Err(TryRecvError::Empty))) => break,
                staged => staged.map(|(copy, staged)| staged.unwrap_or_else(|_| copy.lost())),
            };
            self.publish(staged)?;
        }
        Ok(())
    }

    /// Waits for the oldest image and publishes it.
    fn publish_next(&mut self) -> Result<(), CliError> {
        let Some((copy, _)) = self.pending.front() else { return Ok(()) };
        #[cfg(test)]
        if let Some(before_wait) = self.before_wait.take() {
            before_wait();
        }
        let staged = copy.as_ref().map(|copy| copy.staged.recv().unwrap_or_else(|_| copy.lost()));
        self.publish(staged)
    }

    fn publish(&mut self, staged: Option<Staged>) -> Result<(), CliError> {
        let (copy, report) = self.pending.pop_front().expect("an image is pending");
        if let Some((copy, staged)) = copy.zip(staged) {
            self.pending_bytes -= copy.bytes;
            // Every earlier copy is in place now, so this sees a name that one of them took.
            let path = copy.destination.output()?;
            copy.label.map(Destination::output).transpose()?;
            let staged = staged?;
            staged.files.publish()?;
            staged.copy.publish(path).map_err(|e| save_error(path, e))?;
            if let Some((video, pixels)) = self.video.as_mut().zip(staged.pixels) {
                video.write_frame(&pixels)?;
            }
        }
        report.print(self.out);
        Ok(())
    }

    /// Publishes everything pending.
    pub(super) fn finish(&mut self) -> Result<(), CliError> {
        while !self.pending.is_empty() {
            self.publish_next()?;
        }
        Ok(())
    }

    /// Publishes everything pending, then completes the video and returns its path.
    pub(super) fn finish_video(&mut self) -> Result<Option<PathBuf>, CliError> {
        self.finish()?;
        Ok(self.video.take().map(VideoWriter::finish).transpose()?.flatten())
    }
}

impl Drop for Saver<'_> {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.jobs = None;
        self.pending.clear();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use crate::output_file::dir_names;

    use super::super::save;
    use super::*;

    fn frame(i: usize) -> Frame {
        // Sizes differ, so later copies often finish before earlier ones.
        let side = if i.is_multiple_of(3) { 200 } else { 20 };
        let detections = vec![Detection {
            bbox: folo_vision::Xyxy { x1: 2.0, y1: 2.0, x2: 15.0, y2: 15.0 },
            score: 0.5,
            class: i as u32,
        }];
        Frame { canvas: Image::new(side, side, [i as u8 * 9, 80, 40]), detections, tracks: None }
    }

    /// Destinations below `out` for input files that exist, as the planner requires.
    fn plan(out: &Path, input: &Path, names: &[String]) -> Vec<Destination> {
        let images: Vec<_> = names.iter().map(|n| (input.join(n), PathBuf::from(n))).collect();
        for (path, _) in &images {
            ensure_parent(path).unwrap();
            std::fs::write(path, []).unwrap();
        }
        save::plan(out, &images, 1, usize::MAX, false).unwrap()
    }

    fn copy_to(copy: &Destination) -> Outputs<'_> {
        Outputs { copy, label: None, files: ImageFiles::default() }
    }

    fn report() -> Report {
        Report { record: None, line: String::new() }
    }

    fn run_with(
        threads: usize,
        destinations: &[Destination],
        frame: impl Fn(usize) -> Frame,
    ) -> Result<(), CliError> {
        let mut saver = Saver::new(Out { json: true }, None, threads);
        for (i, destination) in destinations.iter().enumerate() {
            saver.save(copy_to(destination), frame(i), report())?;
        }
        saver.finish()
    }

    fn run(threads: usize, destinations: &[Destination]) -> Result<(), CliError> {
        run_with(threads, destinations, frame)
    }

    /// A saver with one worker and a pending copy that is not made until the saver waits for it.
    fn behind_a_slow_copy(destination: &Destination) -> Saver<'_> {
        let mut saver = Saver::new(Out { json: true }, None, 1);
        let (done, staged) = sync_channel(1);
        let path = destination.path().to_owned();
        let job = Job { frame: frame(0), files: ImageFiles::default(), path, keep_pixels: false, done };
        saver.before_wait = Some(Box::new(|| job.run()));
        saver.pending.push_back((Some(Copy { destination, label: None, bytes: 100, staged }), report()));
        saver.pending_bytes = 100;
        saver
    }

    #[test]
    fn workers_write_the_same_files_as_the_calling_thread() {
        let t = TestDir::new("predict-saver-parity");
        let names: Vec<_> =
            (0..12).map(|i| format!("{}{i}.{}", ["", "a/", "a/b/"][i % 3], ["png", "jpg"][i % 2])).collect();
        let read = |threads: usize| {
            let dir = t.join(threads.to_string());
            run(threads, &plan(&dir, &t.join("in"), &names)).unwrap();
            assert_eq!(dir_names(&dir), ["0.png", "3.jpg", "6.png", "9.jpg", "a"]);
            assert_eq!(dir_names(&dir.join("a/b")), ["11.jpg", "2.png", "5.jpg", "8.png"]);
            names.iter().map(|n| std::fs::read(dir.join(n)).unwrap()).collect::<Vec<_>>()
        };
        let expected = read(0);
        assert_eq!(read(1), expected);
        assert_eq!(read(4), expected);
    }

    #[test]
    fn a_failed_copy_keeps_earlier_ones_and_leaves_nothing_of_later_ones() {
        for threads in [0, 1, 4] {
            let t = TestDir::new("predict-saver-error");
            let names = ["0.jpg", "1.jpg", "2.jpg", "3.jpg", "new/4.jpg", "5.jpg"].map(String::from);
            let out = t.join("out");
            let destinations = plan(&out, &t.join("in"), &names);
            // Appears after planning, so only the rename can notice.
            std::fs::create_dir_all(out.join("2.jpg")).unwrap();
            let err = run(threads, &destinations).unwrap_err();
            assert_eq!(err.code, "io_error");
            assert!(err.message.contains("2.jpg"), "{}", err.message);
            assert_eq!(dir_names(&out), ["0.jpg", "1.jpg", "2.jpg"], "{threads} threads");
        }
    }

    #[test]
    fn a_panicking_worker_is_an_error_in_input_order() {
        for threads in [1, 2, 4] {
            let t = TestDir::new("predict-saver-panic");
            let names: Vec<_> = (0..12).map(|i| format!("{i}.png")).collect();
            let out = t.join("out");
            let destinations = plan(&out, &t.join("in"), &names);
            let err = run_with(threads, &destinations, |i| {
                let mut frame = frame(i);
                if i >= 2 {
                    // Drawing on a canvas without its pixels is out of bounds. In time this stops every worker.
                    frame.canvas.data.clear();
                }
                frame
            })
            .unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (crate::output::ExitCode::Runtime, "internal"));
            assert!(err.message.contains("2.png"), "{}", err.message);
            assert_eq!(dir_names(&out), ["0.png", "1.png"], "{threads} threads");
        }
    }

    #[test]
    fn reports_and_pixels_behind_a_slow_copy_are_bounded() {
        let t = TestDir::new("predict-saver-bounds");
        let names = ["0.png", "1.png", "2.png"].map(String::from);
        let out = t.join("out");
        let destinations = plan(&out, &t.join("in"), &names);
        std::fs::create_dir_all(&out).unwrap();

        let mut saver = behind_a_slow_copy(&destinations[0]);
        saver.report(report()).unwrap();
        assert_eq!(saver.pending.len(), 2, "there is room for one report without waiting");
        // The next one waits for the copy, which lets everything through.
        saver.report(report()).unwrap();
        assert_eq!(saver.pending.len(), 0);
        assert_eq!(dir_names(&out), ["0.png"]);

        let mut saver = behind_a_slow_copy(&destinations[0]);
        saver.max_pending_bytes = 100;
        for (i, destination) in destinations.iter().enumerate().skip(1) {
            saver.save(copy_to(destination), frame(i), report()).unwrap();
            assert!(saver.pending.len() <= 1, "{} pending", saver.pending.len());
        }
        saver.finish().unwrap();
        assert_eq!(dir_names(&out), names);
    }

    #[test]
    fn only_an_input_that_can_block_waits_for_pending_copies() {
        let t = TestDir::new("predict-saver-open");
        let out = t.join("out");
        let destinations = plan(&out, &t.join("in"), &["0.png".into()]);
        std::fs::create_dir_all(&out).unwrap();
        let mut saver = behind_a_slow_copy(&destinations[0]);
        let regular = t.join("in/0.png");
        saver.before_open([regular.as_path()].into_iter()).unwrap();
        assert_eq!(saver.pending.len(), 1);
        // A folder stands in for a FIFO, which not every system has.
        saver.before_open([regular.as_path(), t.path()].into_iter()).unwrap();
        assert!(saver.pending.is_empty());
        assert_eq!(dir_names(&out), ["0.png"]);
    }

    #[test]
    fn a_name_taken_after_planning_is_refused_when_its_turn_comes() {
        let t = TestDir::new("predict-saver-absent");
        let out = t.join("out");
        std::fs::create_dir(&out).unwrap();
        std::fs::write(out.join("prior.txt"), []).unwrap();
        let destinations = plan(&out, &t.join("in"), &["0.jpg".into(), "1.jpg".into()]);
        std::fs::write(out.join("1.jpg"), b"other program").unwrap();
        let err = run(2, &destinations).unwrap_err();
        assert!(err.message.contains("appeared after planning"), "{}", err.message);
        assert_eq!(dir_names(&out), ["0.jpg", "1.jpg", "prior.txt"]);
        assert_eq!(std::fs::read(out.join("1.jpg")).unwrap(), b"other program");
    }

    #[test]
    fn dropping_an_unfinished_saver_removes_its_temporary_files() {
        let t = TestDir::new("predict-saver-drop");
        let names: Vec<_> = (0..6).map(|i| format!("{i}.png")).collect();
        let out = t.join("out");
        let destinations = plan(&out, &t.join("in"), &names);
        let mut saver = Saver::new(Out { json: true }, None, 3);
        for (i, destination) in destinations.iter().enumerate() {
            saver.save(copy_to(destination), frame(i), report()).unwrap();
        }
        let published = names.len() - saver.pending.len();
        drop(saver);
        assert_eq!(dir_names(&out), names[..published]);
    }
}
