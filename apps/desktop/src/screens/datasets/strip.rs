//! A dataset's stat strip (the Statistics tab's KPI strip): counts, splits and label health. Its
//! Empty images tile shows them in the grid and its Broken labels tile copies the check command.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use super::list::names_summary;
use super::{ClickBgExt, ScreenDivExt, hstack, row, sm, sm_tnum, tip0, vstack};
use crate::api::{Dataset, SplitsExt};
use crate::app::FoloApp;
use crate::theme::{Theme, theme, ty};
use crate::ui::*;

impl FoloApp {
    pub(super) fn dataset_strip_stats(
        &self,
        ds: &Dataset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (step, pad) = (ty::X2XL, 12.);
        let stat =
            |label: &str, value: String, detail: Option<Div>| stat_at(&t, label, value, "", detail, step);
        let total = ds.splits.total().max(1) as f32;
        let s = ds.stats.as_ref();
        let split_c = [
            t.text_tertiary,
            crate::theme::alpha(t.text_tertiary, 0.6),
            crate::theme::alpha(t.text_tertiary, 0.35),
        ];
        let split_bar = div()
            .flex()
            .h(px(4.))
            .w_full()
            .rounded_full()
            .overflow_hidden()
            .gap(px(2.))
            .child(div().h_full().w(folo_ui::relative(ds.splits.train as f32 / total)).bg(split_c[0]))
            .child(div().h_full().w(folo_ui::relative(ds.splits.val as f32 / total)).bg(split_c[1]))
            .when(ds.splits.test > 0, |d| d.child(div().h_full().flex_1().bg(split_c[2])));
        let legend = row(10.).children(
            [
                ("train", ds.splits.train, split_c[0]),
                ("val", ds.splits.val, split_c[1]),
                ("test", ds.splits.test, split_c[2]),
            ]
            .into_iter()
            .filter(|x| x.1 > 0)
            .map(|(n, c, col)| {
                hstack(5.).child(swatch(col, 6.)).child(kpi_note(&t).child(format!("{n} {}", int(c))))
            }),
        );
        let boxes = s.map_or(0, |s| s.boxes);
        let broken = s.map_or(0, |s| s.broken_labels);
        let empty = s.map_or(0, |s| s.empty_images);
        let cw = self.content_width(window);
        let narrow_strip = cw < 1000.;
        let tile_px = if cw < 780. { 12. } else { 16. };
        let tile = |content: Div| div().grow().overflow_hidden().pad_xy(tile_px, pad).child(content);
        let action_tile = |id: &'static str, active: bool, selected: bool, content: Div| {
            div()
                .id(id)
                .grow()
                .pad_xy(tile_px, pad)
                .when(active, |d| d.click_bg(&t))
                .when(selected, |d| d.bg(t.bg_selected))
                .child(div().min_w_0().w_full().overflow_hidden().child(content))
        };
        let img_w = if cw < 780. {
            200.
        } else if narrow_strip {
            244.
        } else {
            300.
        };

        let on_empty = self.empty_only(&ds.id);
        let empty_el = action_tile(
            "ds-empty-tile",
            empty > 0,
            on_empty,
            stat(
                "Empty images",
                int(empty),
                Some(if empty > 0 {
                    if on_empty {
                        sm(t.accent_text, "Showing them · clear")
                    } else {
                        inline_link(&t, "Show them")
                    }
                } else if ds.splits.total() == 0 {
                    kpi_note(&t).child("no images")
                } else {
                    kpi_note(&t).child("every image has labels")
                }),
            ),
        );
        let empty_tile = if empty > 0 {
            let id = ds.id.clone();
            self.kit(window, cx).bind_any(empty_el, "ds-empty-tile", 0., move |this, w, cx| {
                this.ds_empty_of = (!this.empty_only(&id)).then(|| id.clone());
                if this.ds_empty_of.is_some() {
                    this.clear_class_for(&id);
                }
                let target = if this.ds_empty_of.is_some() { "ds-empty-chip" } else { "ds-class" };
                this.focus_images_tab(target, w, cx);
            })
        } else {
            empty_el.into_any_element()
        };

        let broken_body = if broken > 0 {
            vstack(6.)
                .min_w_0()
                .child(
                    hstack(4.)
                        .min_w_0()
                        .child(div().flex_none().child(icon(
                            "icons/triangle-alert.svg",
                            12.,
                            t.warning_solid,
                        )))
                        .child(sm(t.warning_text, "Broken labels").med().min_w_0().ellipsis()),
                )
                .child(metric(&t, broken.to_string(), "", step, ty::SM))
                .when_some(
                    self.store.issues.get(&ds.id).and_then(|l| l.ready()).filter(|c| c.error + c.warning > 0),
                    |d, c| {
                        d.child(
                            vstack(2.)
                                .child(sm(t.text_secondary, "All file checks"))
                                .child(severity_detail(&t, c)),
                        )
                    },
                )
                .child(copy_cmd(&t, if narrow_strip { "Copy check" } else { "Copy check command" }))
        } else {
            stat(
                "Broken labels",
                broken.to_string(),
                Some(div().child(sm(t.success_text, "all labels valid"))),
            )
        };
        let broken_el = action_tile("ds-broken-tile", broken > 0, false, broken_body)
            .when(broken > 0, |d| d.tooltip(tip0(broken_tip())));
        let broken_tile = if broken > 0 {
            let (cmd, how) = check_command(&ds.path);
            self.kit(window, cx).bind_any(broken_el, "ds-broken-tile", 0., move |this, _, cx| {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(cmd.clone()));
                this.toast(Tone::Neutral, "Copied the check command", Some(how.clone().into()), cx);
            })
        } else {
            broken_el.into_any_element()
        };

        panel(&t)
            .flex()
            .child(div().flex_none().w(px(img_w)).px(px(tile_px)).py(px(pad)).child(stat(
                "Images",
                int(ds.splits.total()),
                Some(vstack(6.).child(detail_line(split_bar)).child(legend)),
            )))
            .child(vline(&t))
            .child(tile(stat(
                "Boxes",
                int(boxes),
                Some(kpi_note(&t).child(format!("{:.1} per image", boxes as f32 / total))),
            )))
            .child(vline(&t))
            .child(
                tile(stat(
                    "Classes",
                    ds.classes.len().to_string(),
                    Some(kpi_note(&t).min_w_0().w_full().ellipsis().child(names_summary(&ds.classes, 24))),
                ))
                .id("ds-classes-tile")
                .when(!ds.classes.is_empty(), |d| d.tooltip(tip0(ds.classes.join(", ")))),
            )
            .child(vline(&t))
            .child(empty_tile)
            .child(vline(&t))
            .child(broken_tile)
            .into_any_element()
    }
}

fn broken_tip() -> String {
    format!(
        "{} File checks count issues across all images and labels. Click to copy the check command.",
        super::health::BROKEN_LABELS_DETAIL
    )
}

fn check_command(path: &str) -> (String, String) {
    match folo_api::json::quote_path(path) {
        Some(quoted) => {
            let cmd = format!("folo dataset check {quoted}");
            (cmd.clone(), format!("Run `{cmd}` in a terminal to list the broken labels."))
        }
        None => (
            "folo dataset check <dataset>".into(),
            format!("Replace <dataset> with this path, quoted for your shell, then run it: {path}"),
        ),
    }
}

fn severity_detail(t: &Theme, c: &crate::api::IssueCounts) -> Div {
    let n = |k: u64, one: &str, many: &str| format!("{k} {}", if k == 1 { one } else { many });
    div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap_x(px(4.))
        .gap_y(px(2.))
        .min_w_0()
        .when(c.error > 0, |d| d.child(sm_tnum(t.danger_text, n(c.error, "error", "errors")).nw()))
        .when(c.error > 0 && c.warning > 0, |d| d.child(sm(t.text_tertiary, "·")))
        .when(c.warning > 0, |d| d.child(sm_tnum(t.warning_text, n(c.warning, "warning", "warnings")).nw()))
}

fn copy_cmd(t: &Theme, label: &'static str) -> Div {
    hstack(4.)
        .min_w_0()
        .child(sm(t.text_secondary, label).min_w_0().ellipsis())
        .child(div().flex_none().child(icon("icons/copy.svg", 12., t.text_secondary)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_broken_labels_tip_counts_labels_as_the_health_finding_does() {
        let tip = super::broken_tip();
        assert!(tip.starts_with(super::super::health::BROKEN_LABELS_DETAIL), "{tip}");
        assert!(tip.contains("File checks count issues across all images and labels."), "{tip}");
        assert!(tip.ends_with("Click to copy the check command."), "{tip}");
        assert!(!tip.contains("label files") && !tip.contains("images are skipped"), "{tip}");
    }

    #[test]
    fn the_check_command_quotes_its_path_as_the_cli_does() {
        let cmd = |p: &str| super::check_command(p).0;
        assert_eq!(cmd("D:/data/shapes"), "folo dataset check D:/data/shapes");
        assert_eq!(cmd("D:/my data/shapes"), "folo dataset check \"D:/my data/shapes\"");
        assert_eq!(
            super::check_command("D:/my data").1,
            "Run `folo dataset check \"D:/my data\"` in a terminal to list the broken labels."
        );
        for odd in ["D:/O\"Brien/$set", r"/data/set\blue"] {
            let (cmd, how) = super::check_command(odd);
            assert_eq!(cmd, "folo dataset check <dataset>");
            assert_eq!(
                how,
                format!("Replace <dataset> with this path, quoted for your shell, then run it: {odd}")
            );
        }
    }

    #[test]
    fn long_class_name_clips_inside_classes_tile() {
        use crate::app::test_helpers::AppHarness;
        use crate::app::{DsTab, Route};
        use crate::store::Load;
        use folo_ui::px;

        let mut h = AppHarness::open_at(960., 720.);
        h.settle();
        let long_name = "circle-shaped-object-with-an-intentionally-long-class-name-for-testing";
        h.drive_settle(|this, w, cx| {
            let mut ds = this.store.datasets.ready().unwrap()[0].clone();
            ds.classes = vec![long_name.into(), "square".into()];
            if let Some(stats) = ds.stats.as_mut() {
                stats.empty_images = 2;
            }
            let id = ds.id.clone();
            if let Load::Ready(list) = &mut this.store.datasets {
                list[0] = ds.clone();
            }
            this.store.dataset.insert(id.clone(), Load::Ready(ds));
            this.ds_tab = DsTab::Statistics;
            this.kb = true;
            this.focus_key("ds-empty-tile", w, cx);
            this.navigate(Route::Dataset(id), w, cx);
        });
        h.drive_frame(|this, w, cx| {
            this.kb = true;
            this.focus_key("ds-empty-tile", w, cx);
            cx.notify();
        });
        let scene = h.app.scene(h.window.into());
        let s1 = px(1.).scale(1.);
        let mut dividers: Vec<_> = scene
            .primitives
            .iter()
            .filter_map(|p| match p {
                folo_ui::Primitive::Quad(q)
                    if q.bounds.size.width == s1
                        && q.bounds.size.height >= px(60.).scale(1.)
                        && (px(100.).scale(1.)..=px(350.).scale(1.)).contains(&q.bounds.origin.y) =>
                {
                    Some(q)
                }
                _ => None,
            })
            .collect();
        dividers.sort_by(|a, b| a.bounds.origin.x.partial_cmp(&b.bounds.origin.x).unwrap());
        assert_eq!(dividers.len(), 4, "expected 4 KPI strip dividers, got {}", dividers.len());
        let (classes_left, classes_right) = (dividers[1].bounds.origin.x, dividers[2].bounds.origin.x);
        let (strip_top, strip_bottom) = (dividers[1].bounds.origin.y, dividers[1].bounds.bottom());

        let classes_glyphs: Vec<_> = scene
            .primitives
            .iter()
            .filter_map(|p| match p {
                folo_ui::Primitive::MonoSprite(s)
                    if (strip_top..=strip_bottom).contains(&s.bounds.origin.y)
                        && (classes_left..classes_right).contains(&s.bounds.origin.x) =>
                {
                    Some(s)
                }
                _ => None,
            })
            .collect();
        assert!(!classes_glyphs.is_empty(), "Classes tile rendered text glyphs");
        assert!(
            classes_glyphs.len() < 45,
            "Classes tile should ellipsize long class name rather than painting all 70+ glyphs (got {})",
            classes_glyphs.len()
        );
        assert!(
            classes_glyphs.iter().all(|s| s.clip.right() <= classes_right + s1),
            "Classes tile glyph clip spills past right divider {classes_right:?}"
        );

        let focus_color = crate::theme::Theme::new(crate::theme::Mode::Dark).focus;
        let ring_quads: Vec<_> = scene
            .primitives
            .iter()
            .filter_map(|p| match p {
                folo_ui::Primitive::Quad(q)
                    if q.border_color == focus_color
                        && q.bounds.origin.y < strip_top
                        && q.bounds.bottom() > strip_bottom =>
                {
                    Some(q.clip)
                }
                _ => None,
            })
            .collect();
        assert_eq!(ring_quads.len(), 4, "ds-empty-tile focus ring should emit all 4 edge bands");
        assert!(
            ring_quads.iter().any(|c| c.origin.y < strip_top && c.size.height > px(0.).scale(1.))
                && ring_quads.iter().any(|c| c.bottom() > strip_bottom && c.size.height > px(0.).scale(1.)),
            "ds-empty-tile focus ring top and bottom edges must paint unclipped outside the tile: {ring_quads:?}"
        );
    }
}
