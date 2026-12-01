//! Fonts added after a window has drawn: caches invalidate and the next frame matches a fresh window.

mod common;
use common::GEIST_REGULAR;
use folo_ui::{
    AnyWindowHandle, AppContext as _, Context, FontId, HeadlessApp, HeadlessOptions, IntoElement,
    ParentElement, PlatformTextSystem, Render, Styled, TextBackend, Window, WindowOptions, div, font, px,
    rgb, size,
};
use std::borrow::Cow;

struct View;
impl Render for View {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0xffffff))
            .font_family("Geist")
            .text_color(rgb(0x000000))
            .child(
                div().flex().child("alpha beta gamma WWW 01234").child(div().size(px(8.)).bg(rgb(0xff0000))),
            )
            .child(div().w(px(120.)).bg(rgb(0xddeeff)).child("wrapped words in a narrow box"))
            .child(div().w(px(90.)).truncate().child("a truncated line of text"))
    }
}

fn open(text: TextBackend) -> (HeadlessApp, AnyWindowHandle) {
    let mut app =
        HeadlessApp::new(HeadlessOptions { size: size(px(400.), px(160.)), scale_factor: 1., text });
    let handle = app.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| View))).unwrap();
    (app, handle.into())
}

fn add_geist(app: &mut HeadlessApp) {
    app.update(|cx| cx.text_system().add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap());
}

fn assert_a_late_font_is_used(text: TextBackend) {
    let (mut app, window) = open(text);
    let before = app.frame(window).clone();
    let generation = app.read(|cx| cx.text_system().font_generation());
    add_geist(&mut app);
    assert_eq!(app.read(|cx| cx.text_system().font_generation()), generation + 1);
    app.update(|cx| cx.update_window(window, |_, w, _| w.refresh())).unwrap();
    let after = app.frame(window).clone();

    let (mut fresh, fresh_window) = open(text);
    add_geist(&mut fresh);
    let want = fresh.frame(fresh_window).clone();
    let differing = |a: &[u32], b: &[u32]| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(a, b)| a != b).count()
    };
    assert!(differing(&before.pixels, &want.pixels) > 0, "{text:?}: fallback looks different from Geist");
    assert_eq!(differing(&after.pixels, &want.pixels), 0, "{text:?}: Geist after it was added");
}

#[cfg(any(not(windows), feature = "portable-text"))]
#[test]
fn a_font_added_after_the_first_frame_is_used_portable() {
    use folo_ui::text::portable::CosmicTextSystem;
    let system = CosmicTextSystem::new();
    let fallbacks =
        ["Helvetica", "Segoe UI", "Ubuntu", "Adwaita Sans", "Cantarell", "Noto Sans", "DejaVu Sans", "Arial"];
    if !fallbacks.iter().any(|family| system.font_id(&font(*family)).is_ok()) {
        eprintln!("skipped: none of the fallback families {fallbacks:?} is installed");
        return;
    }
    assert_a_late_font_is_used(TextBackend::Portable);
}

#[cfg(windows)]
#[test]
fn a_font_added_after_the_first_frame_is_used_direct_write() {
    assert_a_late_font_is_used(TextBackend::Native);
}

fn metrics(ts: &dyn PlatformTextSystem, id: FontId) -> (u32, f32, f32, f32, f32) {
    let m = ts.font_metrics(id);
    (m.units_per_em, m.ascent, m.descent, m.cap_height, m.x_height)
}

fn assert_the_backend_resolves_again(ts: &dyn PlatformTextSystem, fresh: &dyn PlatformTextSystem) {
    let geist = font("Geist");
    let before = ts.font_id(&geist).ok().map(|id| (id, metrics(ts, id)));
    ts.add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap();
    let after = ts.font_id(&geist).unwrap();
    fresh.add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap();
    assert_eq!(metrics(ts, after), metrics(fresh, fresh.font_id(&geist).unwrap()));
    if let Some((id, face)) = before {
        assert_ne!(face, metrics(ts, after));
        assert_eq!(metrics(ts, id), face);
    }
}

#[cfg(any(not(windows), feature = "portable-text"))]
#[test]
fn the_portable_backend_resolves_families_again_after_fonts_are_added() {
    use folo_ui::text::portable::CosmicTextSystem;
    assert_the_backend_resolves_again(&CosmicTextSystem::new(), &CosmicTextSystem::new());
}

#[cfg(windows)]
#[test]
fn direct_write_selects_fonts_again_after_fonts_are_added() {
    use folo_ui::text::dwrite::DirectWriteTextSystem;
    assert_the_backend_resolves_again(
        &DirectWriteTextSystem::new().unwrap(),
        &DirectWriteTextSystem::new().unwrap(),
    );
}
