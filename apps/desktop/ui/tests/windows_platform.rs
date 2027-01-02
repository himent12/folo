//! The Win32 platform's run loop without any window on screen: main-thread task order, pool timer, quit.
#![cfg(windows)]

use folo_ui::windows::WindowsPlatform;
use folo_ui::*;
use parking_lot::Mutex;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct NoText;
#[rustfmt::skip]
impl PlatformTextSystem for NoText {
    fn add_fonts(&self, _: Vec<std::borrow::Cow<'static, [u8]>>) -> anyhow::Result<()> { Ok(()) }
    fn all_font_names(&self) -> Vec<String> { Vec::new() }
    fn font_id(&self, _: &Font) -> anyhow::Result<FontId> { anyhow::bail!("no fonts") }
    fn font_metrics(&self, _: FontId) -> FontMetrics { panic!("no fonts") }
    fn typographic_bounds(&self, _: FontId, _: GlyphId) -> anyhow::Result<Bounds<f32>> { anyhow::bail!("no fonts") }
    fn advance(&self, _: FontId, _: GlyphId) -> anyhow::Result<Size<f32>> { anyhow::bail!("no fonts") }
    fn glyph_for_char(&self, _: FontId, _: char) -> Option<GlyphId> { None }
    fn glyph_raster_bounds(&self, _: &RenderGlyphParams) -> anyhow::Result<Bounds<DevicePixels>> { anyhow::bail!("no fonts") }
    fn rasterize_glyph(&self, _: &RenderGlyphParams, _: Bounds<DevicePixels>) -> anyhow::Result<(Size<DevicePixels>, Vec<u8>)> { anyhow::bail!("no fonts") }
    fn layout_line(&self, _: &str, _: Pixels, _: &[FontRun]) -> LineLayout { LineLayout::default() }
    fn glyph_blend(&self) -> GlyphBlend { GlyphBlend::IDENTITY }
}

folo_ui::impl_fns! {
    fn spawn_detached[F: Future<Output = ()> + Send + 'static](fut: F, sched: impl Fn(async_task::Runnable) + Send + Sync + 'static) => { let (r, t) = async_task::spawn(fut, sched); t.detach(); r.schedule(); };
}

#[test]
fn the_loop_runs_tasks_in_order_and_quits() {
    let platform = Rc::new(WindowsPlatform::new(Arc::new(NoText)).unwrap());
    let quit_ran = Rc::new(Cell::new(false));
    let q = quit_ran.clone();
    platform.on_quit(Box::new(move || q.set(true)));
    let seen: Arc<Mutex<Vec<(String, bool)>>> = Arc::default();
    let start = Instant::now();
    let (p, s) = (platform.clone(), seen.clone());
    platform.run(Box::new(move || {
        let d = p.dispatcher();
        assert!(d.is_main_thread());
        let (tx, rx) = oneshot::channel::<()>();
        let (quitter, dd) = (p.clone(), d.clone());
        let (r, t) = async_task::spawn_local(
            async move {
                let _ = rx.await;
                quitter.quit();
            },
            move |r| dd.dispatch_on_main_thread(r),
        );
        t.detach();
        r.schedule();
        std::thread::spawn(move || {
            for i in 0..100 {
                let (s, main, dd) = (s.clone(), d.clone(), d.clone());
                spawn_detached(
                    async move { s.lock().push((format!("main {i}"), main.is_main_thread())) },
                    move |r| dd.dispatch_on_main_thread(r),
                );
            }
            let (s, main, dd) = (s.clone(), d.clone(), d.clone());
            spawn_detached(
                async move {
                    s.lock().push(("timer".into(), main.is_main_thread()));
                    let _ = tx.send(());
                },
                move |r| dd.dispatch_after(Duration::from_millis(30), r),
            );
        });
    }));

    let seen = seen.lock().clone();
    assert!(quit_ran.get() && seen.len() == 101 && start.elapsed() >= Duration::from_millis(30));
    assert!(seen[..100].iter().enumerate().all(|(i, (n, m))| n == &format!("main {i}") && *m));
    assert_eq!(seen[100], ("timer".to_string(), false));
}
