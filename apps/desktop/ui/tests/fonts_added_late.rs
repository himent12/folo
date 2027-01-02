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

folo_ui::impl_fns! {
    fn open(text: TextBackend) -> (HeadlessApp, AnyWindowHandle) => { let mut app = HeadlessApp::new(HeadlessOptions { size: size(px(400.), px(160.)), scale_factor: 1., text }); let handle = app.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| View))).unwrap(); (app, handle.into()) };
    fn add_geist(app: &mut HeadlessApp) => app.update(|cx| cx.text_system().add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap());
}

fn check_late_font_frame(text: TextBackend) {
    let (mut app, win) = open(text);
    let (before, gen0) = (app.frame(win).clone(), app.read(|cx| cx.text_system().font_generation()));
    add_geist(&mut app);
    assert_eq!(app.read(|cx| cx.text_system().font_generation()), gen0 + 1);
    app.update(|cx| cx.update_window(win, |_, w, _| w.refresh())).unwrap();
    let after = app.frame(win).clone();

    let (mut fresh, fwin) = open(text);
    add_geist(&mut fresh);
    let want = fresh.frame(fwin).clone();
    assert!(before.pixels != want.pixels && after.pixels == want.pixels, "{text:?}");
}

fn check_late_font_backend(ts: &dyn PlatformTextSystem, fresh_ts: &dyn PlatformTextSystem) {
    let metrics = |s: &dyn PlatformTextSystem, id: FontId| {
        let m = s.font_metrics(id);
        (m.units_per_em, m.ascent, m.descent, m.cap_height, m.x_height)
    };
    let geist = font("Geist");
    let before = ts.font_id(&geist).ok().map(|id| (id, metrics(ts, id)));
    ts.add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap();
    fresh_ts.add_fonts(vec![Cow::Borrowed(GEIST_REGULAR)]).unwrap();
    let after = ts.font_id(&geist).unwrap();
    assert_eq!(metrics(ts, after), metrics(fresh_ts, fresh_ts.font_id(&geist).unwrap()));
    if let Some((id, face)) = before {
        assert!(face != metrics(ts, after) && metrics(ts, id) == face);
    }
}

#[cfg(any(not(windows), feature = "portable-text"))]
#[test]
fn late_font_portable() {
    use folo_ui::text::portable::CosmicTextSystem;
    check_late_font_backend(&CosmicTextSystem::new(), &CosmicTextSystem::new());
    let system = CosmicTextSystem::new();
    let fallbacks =
        ["Helvetica", "Segoe UI", "Ubuntu", "Adwaita Sans", "Cantarell", "Noto Sans", "DejaVu Sans", "Arial"];
    if fallbacks.iter().any(|f| system.font_id(&font(*f)).is_ok()) {
        check_late_font_frame(TextBackend::Portable);
    }
}

#[cfg(windows)]
#[test]
fn late_font_direct_write() {
    use folo_ui::text::dwrite::DirectWriteTextSystem;
    check_late_font_backend(&DirectWriteTextSystem::new().unwrap(), &DirectWriteTextSystem::new().unwrap());
    check_late_font_frame(TextBackend::Native);
}
