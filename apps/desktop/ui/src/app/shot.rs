//! Headless CLI modes: `--shot <png>` (screenshot capture) and `--bench-frames <n>` (frame bench),
//! plus [`CountingAlloc`]. Owner tag: `"runtime"`.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, anyhow};

use crate::{
    App, AppCell, AppContext, FrameTimes, Framebuffer, HeadlessApp, HeadlessOptions, PlatformInput,
    RequestFrameOptions, ScrollDelta, ScrollWheelEvent, TextBackend, platform::headless::HeadlessPlatform,
    point, px, size,
};

const SETTLE_STEP: Duration = Duration::from_millis(50);
const SETTLE_TIME: Duration = Duration::from_millis(2200);
const MAX_SETTLE_MS: f32 = 600_000.0;
const MAX_SIDE: f32 = 16384.0;
const TICK: Duration = Duration::from_nanos(1_000_000_000 / 240);
const WARMUP: usize = 3;
const SCROLL_WARMUP_STEPS: [f32; 4] = [-40.0, -40.0, 40.0, 40.0];

/// A global allocator that counts allocations and live bytes on top of `System`, for `--bench-frames`.
pub struct CountingAlloc;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static COUNTING: AtomicBool = AtomicBool::new(false);

// SAFETY: every method forwards to `System` unchanged; counters are relaxed atomics that never allocate.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.store(true, Ordering::Relaxed);
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: caller upholds `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: as `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: `ptr` came from `System` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        LIVE_BYTES.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: as `dealloc`, and caller upholds `realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn live_bytes() -> Option<u64> {
    COUNTING.load(Ordering::Relaxed).then(|| LIVE_BYTES.load(Ordering::Relaxed))
}

fn allocations() -> Option<u64> {
    COUNTING.load(Ordering::Relaxed).then(|| ALLOCATIONS.load(Ordering::Relaxed))
}

/// Reads a flag's value from `args` (program name first), failing closed on missing/empty values.
fn flag_value<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let rest = args.get(1..).unwrap_or(&[]);
    let mut found = None;
    for (i, arg) in rest.iter().enumerate() {
        if arg != name {
            continue;
        }
        match rest.get(i + 1).map(String::as_str) {
            None => return Err(anyhow!("{name}: missing its value")),
            Some("") => return Err(anyhow!("{name}: value cannot be empty")),
            Some(v) if v.starts_with("--") => return Err(anyhow!("{name}: missing its value (got `{v}`)")),
            Some(v) => {
                found.get_or_insert(v);
            }
        }
    }
    Ok(found)
}

fn parse_number(args: &[String], name: &str, default: f32) -> Result<f32> {
    match flag_value(args, name)? {
        None => Ok(default),
        Some(v) => v.parse().with_context(|| format!("{name} {v}")),
    }
}

/// Parses `--width`, `--height`, `--scale`, and `--text`, validating finite/renderable bounds up front.
fn parse_headless_options(args: &[String]) -> Result<HeadlessOptions> {
    let text = match flag_value(args, "--text")? {
        None | Some("native") => TextBackend::Native,
        Some("portable") => TextBackend::Portable,
        Some(other) => return Err(anyhow!("--text {other}: expected `native` or `portable`")),
    };
    let scale = parse_number(args, "--scale", 1.0)?;
    let (width, height) = (parse_number(args, "--width", 1280.0)?, parse_number(args, "--height", 800.0)?);
    anyhow::ensure!(scale > 0.0 && scale <= 8.0, "--scale {scale}: expected more than 0 and at most 8");
    for (name, v) in [("--width", width), ("--height", height)] {
        let device = (v * scale).round();
        anyhow::ensure!(
            v >= 1.0 && (1.0..=MAX_SIDE).contains(&device),
            "{name} {v}: expected {} to {} px at --scale {scale}",
            (0.5 / scale).ceil().max(1.0),
            (MAX_SIDE / scale).floor()
        );
    }
    Ok(HeadlessOptions { size: size(px(width), px(height)), scale_factor: scale, text })
}

enum HeadlessArgs {
    Shot { path: PathBuf, options: HeadlessOptions, settle_time: Duration },
    Bench { frames: usize, options: HeadlessOptions },
}

impl HeadlessArgs {
    fn parse(args: &[String]) -> Result<Option<Self>> {
        let rest = args.get(1..).unwrap_or(&[]);
        if rest.iter().any(|a| a == "--shot") && rest.iter().any(|a| a == "--bench-frames") {
            anyhow::bail!("--shot and --bench-frames cannot be used together");
        }
        let prefix = |flag: &str, error: anyhow::Error| {
            let msg = format!("{error:#}");
            if msg.starts_with(flag) { anyhow!("{msg}") } else { anyhow!("{flag}: {msg}") }
        };
        if let Some(frames) = flag_value(args, "--bench-frames").map_err(|e| prefix("--bench-frames", e))? {
            let frames: usize = frames
                .parse()
                .with_context(|| format!("--bench-frames {frames}"))
                .map_err(|e| prefix("--bench-frames", e))?;
            anyhow::ensure!(frames > 0, "--bench-frames must be positive");
            let options = parse_headless_options(args).map_err(|e| prefix("--bench-frames", e))?;
            return Ok(Some(Self::Bench { frames, options }));
        }
        if let Some(path) = flag_value(args, "--shot").map_err(|e| prefix("--shot", e))? {
            let options = parse_headless_options(args).map_err(|e| prefix("--shot", e))?;
            let settle_ms = parse_number(args, "--shot-time", SETTLE_TIME.as_millis() as f32)
                .map_err(|e| prefix("--shot", e))?;
            anyhow::ensure!(
                (0.0..=MAX_SETTLE_MS).contains(&settle_ms),
                "--shot-time {settle_ms}: expected 0 to {MAX_SETTLE_MS} ms"
            );
            return Ok(Some(Self::Shot {
                path: PathBuf::from(path),
                options,
                settle_time: Duration::from_millis(settle_ms as u64),
            }));
        }
        Ok(None)
    }
}

pub(crate) enum HeadlessRun {
    Shot { path: PathBuf, platform: Rc<HeadlessPlatform>, settle_time: Duration },
    Bench { frames: usize, options: HeadlessOptions, platform: Rc<HeadlessPlatform> },
}

impl HeadlessRun {
    pub(crate) fn from_args(args: &[String]) -> Result<Option<(Rc<AppCell>, Self)>> {
        let Some(parsed) = HeadlessArgs::parse(args)? else { return Ok(None) };
        let (flag, options) = match &parsed {
            HeadlessArgs::Shot { options, .. } => ("--shot", *options),
            HeadlessArgs::Bench { options, .. } => ("--bench-frames", *options),
        };
        let platform = Rc::new(HeadlessPlatform::try_from_options(options).context(flag)?);
        let app = App::new_app(platform.clone(), Arc::new(()));
        let run = match parsed {
            HeadlessArgs::Shot { path, settle_time, .. } => Self::Shot { path, platform, settle_time },
            HeadlessArgs::Bench { frames, options } => Self::Bench { frames, options, platform },
        };
        Ok(Some((app, run)))
    }

    pub(crate) fn execute(self, app: Rc<AppCell>, on_finish_launching: impl FnOnce(&mut App)) {
        match self {
            Self::Shot { path, platform, settle_time } => {
                app.update(on_finish_launching);
                if let Err(error) = run_shot(app, platform, &path, settle_time) {
                    eprintln!("folo-ui: --shot: {error:#}");
                    std::process::exit(1);
                }
            }
            Self::Bench { frames, options, platform } => {
                let before = live_bytes();
                app.update(on_finish_launching);
                let after = live_bytes();
                if let Err(error) = run_bench(app, platform, frames, options, [before, after]) {
                    eprintln!("folo-ui: --bench-frames: {error:#}");
                    std::process::exit(1);
                }
            }
        }
    }
}

fn settle_first_window(
    app: Rc<AppCell>,
    platform: Rc<HeadlessPlatform>,
    settle_time: Duration,
) -> Result<(HeadlessApp, crate::AnyWindowHandle)> {
    let mut harness = HeadlessApp::from_parts(app, platform);
    harness.run_until_idle();
    let window = *harness.windows().first().context("the app opened no window")?;
    harness.settle_advancing(window, settle_time, SETTLE_STEP);
    Ok((harness, window))
}

fn run_shot(
    app: Rc<AppCell>,
    platform: Rc<HeadlessPlatform>,
    path: &std::path::Path,
    settle_time: Duration,
) -> Result<()> {
    let (mut harness, window) = settle_first_window(app, platform, settle_time)?;
    let frame = harness.frame(window).clone();
    if let Some(dump) = std::env::var_os("FOLO_UI_SCENE_DUMP") {
        let blend = harness.read(|cx| cx.text_system().glyph_blend());
        let text: String = std::iter::once(format!("{blend:?}\n"))
            .chain(harness.scene(window).primitives.iter().map(|p| format!("{p:?}\n")))
            .collect();
        std::fs::write(&dump, text).with_context(|| format!("writing {}", dump.display()))?;
    }
    write_png(path, &frame)
}

fn write_png(path: &std::path::Path, frame: &Framebuffer) -> Result<()> {
    anyhow::ensure!(!frame.is_empty(), "the window has no pixels ({}x{})", frame.width, frame.height);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    crate::raster::debug::write_png(frame, path)
}

// --- Frame benchmark ---

#[derive(Clone, Copy)]
enum Kind {
    Full,
    Tick,
    ScrollStep(f32),
}

struct Sample {
    times: FrameTimes,
    wall_us: u32,
    allocations: Option<u64>,
}

fn scroll_step(index: usize) -> f32 {
    if (index / 5).is_multiple_of(2) { -40.0 } else { 40.0 }
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (sorted.len() as u128 * pct.min(100) as u128).div_ceil(100) as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn shaped_lines(harness: &HeadlessApp, window: crate::AnyWindowHandle) -> usize {
    match harness.app.borrow().windows.get(&window.id) {
        Some(Some(window)) => window.text_system.shaped_line_count(),
        _ => 0,
    }
}

fn run_bench(
    app: Rc<AppCell>,
    platform: Rc<HeadlessPlatform>,
    frames: usize,
    options: HeadlessOptions,
    heap: [Option<u64>; 2],
) -> Result<()> {
    let (mut harness, window) = settle_first_window(app, platform, SETTLE_TIME)?;
    let center = point(options.size.width / 2., options.size.height / 2.);
    let measure = |harness: &mut HeadlessApp, kind: Kind| -> Sample {
        match kind {
            Kind::Full => {
                harness.app.update(|cx| cx.update_window(window, |_, w, _| w.refresh())).ok();
            }
            Kind::Tick => harness.advance_clock(TICK),
            Kind::ScrollStep(step) => {
                harness.simulate_input(
                    window,
                    PlatformInput::ScrollWheel(ScrollWheelEvent {
                        position: center,
                        delta: ScrollDelta::Pixels(point(px(0.), px(step))),
                        ..Default::default()
                    }),
                );
            }
        }
        let alloc_before = allocations();
        let start = Instant::now();
        let times = harness
            .app
            .update(|cx| {
                cx.update_window(window, |_, window, cx| {
                    let frame = window.frame_times.frame;
                    window.on_request_frame(RequestFrameOptions::default(), cx);
                    let times = window.frame_times;
                    if times.frame == frame { FrameTimes { frame, ..FrameTimes::default() } } else { times }
                })
            })
            .unwrap_or_default();
        let wall_us = start.elapsed().as_micros() as u32;
        Sample { times, wall_us, allocations: alloc_before.zip(allocations()).map(|(a, b)| b - a) }
    };

    let mut run_series = |warmup: &[Kind], make_kind: &dyn Fn(usize) -> Kind| -> (Vec<Sample>, usize) {
        for &k in warmup {
            measure(&mut harness, k);
        }
        let before = shaped_lines(&harness, window);
        let samples = (0..frames).map(|i| measure(&mut harness, make_kind(i))).collect();
        (samples, shaped_lines(&harness, window).saturating_sub(before))
    };

    let (full, shaped_full) = run_series(&[Kind::Full; WARMUP], &|_| Kind::Full);
    let (ticks, shaped_ticks) = run_series(&[Kind::Tick; WARMUP], &|_| Kind::Tick);
    let scroll_warmup = SCROLL_WARMUP_STEPS.map(Kind::ScrollStep);
    let (scrolls, shaped_scrolls) = run_series(&scroll_warmup, &|i| Kind::ScrollStep(scroll_step(i)));

    let last = full.last().map(|s| s.times).unwrap_or_default();
    let (w, h, s) = (options.size.width.0, options.size.height.0, options.scale_factor);
    println!(
        "bench-frames {w}x{h}@{s}: {} prims, {} elements, {} hitboxes, {frames} frames each",
        last.primitives, last.elements, last.hitboxes
    );
    for (name, samples, shaped) in
        [("full", &full, shaped_full), ("tick", &ticks, shaped_ticks), ("scroll", &scrolls, shaped_scrolls)]
    {
        print_line(name, samples, shaped);
    }
    print_memory(&harness, window, heap);
    Ok(())
}

fn print_memory(harness: &HeadlessApp, window: crate::AnyWindowHandle, heap: [Option<u64>; 2]) {
    let mb = |bytes: usize| bytes as f64 / (1 << 20) as f64;
    let app = harness.app.borrow();
    let Some(Some(window)) = app.windows.get(&window.id) else { return };
    let mb_of = |bytes: Option<u64>| bytes.map_or("-".to_string(), |b| format!("{:.1}", mb(b as usize)));
    let (start, launched, now) = (mb_of(heap[0]), mb_of(heap[1]), mb_of(live_bytes()));
    let framebuffer = window.framebuffer.pixels.capacity() * 4;
    let layout = window.layout_engine.as_ref().map_or(0, |e| e.tree.heap_bytes());
    let scenes = (window.rendered_frame.scene.primitives.capacity()
        + window.next_frame.scene.primitives.capacity())
        * std::mem::size_of::<crate::Primitive>();
    println!(
        "  memory: heap {now} MB (at start {start}, after the launch callback {launched}) | framebuffer {:.1} MB, renderer caches {:.1} MB, glyph masks {:.1} MB ({}), icon masks {:.1} MB ({}), layout tree {:.1} MB, scenes {:.1} MB",
        mb(framebuffer),
        mb(window.renderer.cache_bytes()),
        mb(window.glyph_masks.bytes()),
        window.glyph_masks.len(),
        mb(window.icon_masks.bytes()),
        window.icon_masks.len(),
        mb(layout),
        mb(scenes),
    );
}

fn print_line(kind: &str, samples: &[Sample], shaped: usize) {
    let pct_of = |f: fn(&Sample) -> u64| -> (u64, u64) {
        let mut v: Vec<u64> = samples.iter().map(f).collect();
        v.sort_unstable();
        (percentile(&v, 50), percentile(&v, 95))
    };
    let phase_fns: [fn(&Sample) -> u64; 8] = [
        |s| s.times.render_us.into(),
        |s| s.times.build_us.into(),
        |s| s.times.layout_us.into(),
        |s| s.times.prepaint_us.into(),
        |s| s.times.paint_us.into(),
        |s| s.times.finish_us.into(),
        |s| s.times.raster_us.into(),
        |s| s.times.present_us.into(),
    ];
    let [r, b, l, pp, p, f, rs, pr] = phase_fns.map(|f| pct_of(f).0);
    let (total_p50, total_p95) = pct_of(|s| s.times.total_us().into());
    let (wall_p50, wall_p95) = pct_of(|s| s.wall_us.into());
    let drawn = samples.iter().filter(|s| s.times.frame != 0 && s.times.total_us() != 0).count();
    let min_total = samples.iter().map(|s| s.times.total_us()).filter(|&t| t > 0).min().unwrap_or_default();
    let allocations = if samples.iter().all(|s| s.allocations.is_some()) {
        pct_of(|s| s.allocations.unwrap_or_default()).0.to_string()
    } else {
        "-".to_string()
    };
    println!(
        "  {kind}: render {r} build {b} layout {l} prepaint {pp} paint {p} finish {f} raster {rs} present {pr} total p50 {total_p50} p95 {total_p95} (min {min_total}) wall p50 {wall_p50} p95 {wall_p95} us | allocs {allocations} | drawn {drawn}/{} | shaped {shaped}",
        samples.len(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        std::iter::once("folo-desktop").chain(list.iter().copied()).map(String::from).collect()
    }

    #[test]
    fn parses_shot_and_bench_arguments_and_rejects_conflicts() {
        assert!(HeadlessArgs::parse(&args(&["--scenario", "runs"])).unwrap().is_none());
        let Some(HeadlessArgs::Shot { path, options, .. }) = HeadlessArgs::parse(&args(&[
            "--shot",
            "out/a.png",
            "--width",
            "960",
            "--scale",
            "1.5",
            "--text",
            "portable",
        ]))
        .unwrap() else {
            panic!("expected Shot");
        };
        assert_eq!(path, PathBuf::from("out/a.png"));
        assert_eq!(options.size, size(px(960.), px(800.)));
        assert_eq!(options.scale_factor, 1.5);
        assert_eq!(options.text, TextBackend::Portable);
        assert!(HeadlessArgs::parse(&args(&["--shot", "a.png", "--scale", "x"])).is_err());
        assert!(HeadlessArgs::parse(&args(&["--shot", "a.png", "--text", "dwrite"])).is_err());
        assert!(matches!(
            HeadlessArgs::parse(&args(&["--bench-frames", "2"])).unwrap(),
            Some(HeadlessArgs::Bench { frames: 2, .. })
        ));
        for conflict in [
            &["--scenario", "runs", "--shot", "missing.png", "--bench-frames", "1"][..],
            &["--shot", "--bench-frames"],
        ] {
            let err = HeadlessArgs::parse(&args(conflict)).err().unwrap().to_string();
            assert!(err.contains("--shot") && err.contains("--bench-frames"), "{err}");
        }
        // Repeated valid flags keep first-value precedence while validating every occurrence.
        let Some(HeadlessArgs::Shot { path, .. }) =
            HeadlessArgs::parse(&args(&["--shot", "first.png", "--shot", "second.png"])).unwrap()
        else {
            panic!("expected Shot");
        };
        assert_eq!(path, PathBuf::from("first.png"));
    }

    #[test]
    fn refuses_invalid_sizes_times_frames_and_missing_values() {
        let with = |prefix: &[&str], extra: &[&str]| {
            let mut list = prefix.to_vec();
            list.extend_from_slice(extra);
            HeadlessArgs::parse(&args(&list))
        };
        let modes: [&[&str]; 2] = [&["--shot", "a.png"], &["--bench-frames", "3"]];
        for mode in modes {
            for bad in [
                &["--width", "inf"][..],
                &["--width", "NaN"],
                &["--width", "0"],
                &["--height", "NaN"],
                &["--height", "-5"],
                &["--width", "20000"],
                &["--width", "9000", "--scale", "2"],
                &["--scale", "inf"],
                &["--scale", "NaN"],
                &["--scale", "0"],
                &["--scale", "9"],
                &["--scale", "0.0001"],
                &["--width", "1", "--scale", "0.4"],
                &["--text", "dwrite"],
            ] {
                assert!(with(mode, bad).is_err(), "{mode:?} {bad:?}");
            }
            for good in [
                &[][..],
                &["--width", "1", "--height", "1"],
                &["--width", "16384"],
                &["--scale", "8"],
                &["--scale", "0.001"],
                &["--width", "2", "--height", "2", "--scale", "0.25"],
            ] {
                let parsed = with(mode, good).unwrap().unwrap();
                if mode[0] == "--bench-frames" {
                    assert!(matches!(parsed, HeadlessArgs::Bench { frames: 3, .. }), "{good:?}");
                }
            }
            for missing in [
                &["--width"][..],
                &["--height"],
                &["--height", "--scale", "2"],
                &["--scale"],
                &["--text"],
                &["--width", "960", "--width"],
            ] {
                assert!(with(mode, missing).is_err(), "{mode:?} {missing:?}");
            }
        }
        for bad_time in [&["--shot-time", "1e12"][..], &["--shot-time", "NaN"], &["--shot-time", "-1"]] {
            assert!(with(&["--shot", "a.png"], bad_time).is_err(), "{bad_time:?}");
        }
        let err = with(&["--shot", "a.png"], &["--shot-time", "-1"]).err().unwrap();
        assert_eq!(format!("{err:#}"), "--shot-time -1: expected 0 to 600000 ms");
        assert!(with(&["--shot", "a.png"], &["--shot-time", "0"]).unwrap().is_some());

        for frames in ["0", "-1", "abc"] {
            assert!(HeadlessArgs::parse(&args(&["--bench-frames", frames])).is_err());
        }
        let err = HeadlessArgs::parse(&args(&["--bench-frames", "0"])).err().unwrap();
        assert_eq!(format!("{err:#}"), "--bench-frames must be positive");

        for bad in [
            &["--shot"][..],
            &["--scenario", "runs", "--shot"],
            &["--shot", ""],
            &["--shot", "--width", "960"],
            &["--shot", "a.png", "--shot-time"],
            &["--shot", "a.png", "--shot"],
            &["--bench-frames"],
            &["--scenario", "runs", "--bench-frames"],
            &["--bench-frames", ""],
            &["--bench-frames", "--width", "960"],
            &["--bench-frames", "3", "--bench-frames"],
        ] {
            assert!(HeadlessArgs::parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn percentile_and_scroll_steps_are_exact() {
        assert_eq!((percentile(&[], 50), percentile(&[], 95)), (0, 0));
        assert_eq!((percentile(&[42], 0), percentile(&[42], 50), percentile(&[42], 95)), (42, 42, 42));
        assert_eq!((percentile(&[10, 20], 50), percentile(&[10, 20], 95)), (10, 20));
        let twenty: Vec<u64> = (1..=20).collect();
        assert_eq!((percentile(&twenty, 50), percentile(&twenty, 95)), (10, 19));
        let forty: Vec<u64> = (1..=40).collect();
        assert_eq!((percentile(&forty, 50), percentile(&forty, 95)), (20, 38));
        let hundred: Vec<u64> = (1..=100).collect();
        assert_eq!(
            (
                percentile(&hundred, 0),
                percentile(&hundred, 50),
                percentile(&hundred, 95),
                percentile(&hundred, 100),
                percentile(&hundred, 150)
            ),
            (1, 50, 95, 100, 100)
        );
        assert_eq!(SCROLL_WARMUP_STEPS.iter().sum::<f32>(), 0.0);
        assert_eq!((0..10).map(scroll_step).sum::<f32>(), 0.0);
        assert_eq!(
            (scroll_step(0), scroll_step(4), scroll_step(5), scroll_step(9)),
            (-40.0, -40.0, 40.0, 40.0)
        );
    }
}
