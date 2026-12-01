//! Settings › Appearance (design/THEMES.md, Choosing a theme): mode, per-mode themes, custom
//! themes folder with Reload, and Reduce motion.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::{ScreenDivExt, SelOpts, col, help_rich, hstack, panel_col, settings_row, sm, vstack};
use crate::app::FoloApp;
use crate::theme::{Mode, ModePref, radius, theme, ty};
use crate::ui::*;

const SELECT_W: f32 = 232.;

impl FoloApp {
    pub(super) fn appearance_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let modes = [ModePref::Dark, ModePref::Light, ModePref::System];
        let mode_sel = modes.iter().position(|m| *m == self.theme_prefs.mode).unwrap_or(0);
        let mode_seg = self.kit(window, cx).seg(
            "set-theme",
            &["Dark", "Light", "System"],
            mode_sel,
            move |this, i, cx| this.set_mode(modes[i], cx),
        );
        let mode_help = if self.theme_prefs.mode == ModePref::System {
            let now = if self.system_dark { "dark" } else { "light" };
            help_rich(&t, &format!("Follows your operating system, currently {now}."))
        } else {
            hstack(6.)
                .child(shortcut(&t, &["Ctrl", "Shift", "L"]))
                .child(sm(t.text_tertiary, "switches anywhere"))
                .into_any_element()
        };

        let mut rows = vec![settings_row(&t, "Theme", mode_help, mode_seg.into_any_element())];
        for (mode, key, title, what) in [
            (
                Mode::Dark,
                "set-dark-theme",
                "Dark theme",
                "Used when the theme is Dark, or System while your system is dark.",
            ),
            (
                Mode::Light,
                "set-light-theme",
                "Light theme",
                "Used when the theme is Light, or System while your system is light.",
            ),
        ] {
            let select = self.theme_select(mode, key, window, cx);
            rows.push(settings_row(&t, title, help_rich(&t, what), select));
        }

        let folder = self.themes.folder.clone().unwrap_or_else(crate::theme::catalog::custom_folder);
        let failed = &self.themes.failed;
        let customs: Vec<_> = self.themes.custom().collect();
        let what = if customs.is_empty() && failed.is_empty() {
            "None yet: put theme files (.json) in this folder, then Reload."
        } else {
            "Theme files (.json) in this folder. To remove one, delete its file, then Reload."
        };
        let custom_help = vstack(2.)
            .child(
                sm(t.text_secondary, crate::theme::catalog::display_path(&folder))
                    .font_family(crate::theme::MONO)
                    .text_left(),
            )
            .child(sm(t.text_tertiary, what).text_left())
            .into_any_element();
        let below = !customs.is_empty() || !failed.is_empty();
        let themes_list = (!customs.is_empty()).then(|| {
            col().border_1().border_color(t.line_subtle).rounded(px(radius::MD)).children(
                customs.iter().enumerate().map(|(i, e)| {
                    let facts = self.themes.facts(e).join(" · ");
                    vstack(2.)
                        .justify_center()
                        .min_h(px(48.))
                        .pad_xy(12., 8.)
                        .when(i > 0, |d| d.rule_t(&t))
                        .child(text(ty::BASE, t.text_primary).ellipsis().child(e.name.clone()))
                        .child(
                            div()
                                .flex()
                                .items_baseline()
                                .min_w_0()
                                .child(sm(t.text_tertiary, format!("{facts} · ")).flex_none().nw())
                                .child(
                                    sm(t.text_tertiary, e.file.clone())
                                        .min_w_0()
                                        .font_family(crate::theme::MONO)
                                        .ellipsis(),
                                ),
                        )
                }),
            )
        });
        let failed_list = (!failed.is_empty()).then(|| {
            let (sans, mono) = (folo_ui::font(crate::theme::SANS), folo_ui::font(crate::theme::MONO));
            let run = |len, font, color| folo_ui::TextRun {
                len,
                font,
                color,
                background_color: None,
                underline: None,
                strikethrough: None,
            };
            vstack(4.).children(failed.iter().map(|f| {
                let error = f.error.strip_prefix("(file): ").unwrap_or(&f.error);
                let mut combined = String::with_capacity(f.file.len() + 1 + error.len());
                let mut runs = Vec::with_capacity(2);
                if !f.file.is_empty() {
                    combined.push_str(&f.file);
                    if !error.is_empty() {
                        combined.push(' ');
                    }
                    runs.push(run(combined.len(), mono.clone(), t.text_secondary));
                }
                if !error.is_empty() {
                    combined.push_str(error);
                    runs.push(run(error.len(), sans.clone(), t.danger_text));
                }
                div()
                    .flex()
                    .items_start()
                    .gap(px(8.))
                    .child(div().flex_none().pt(px(1.)).child(icon(
                        "icons/circle-alert.svg",
                        14.,
                        t.danger_solid,
                    )))
                    .child(
                        div()
                            .grow()
                            .step(ty::SM)
                            .text_color(t.danger_text)
                            .text_left()
                            .child(folo_ui::StyledText::new(combined).with_runs(runs)),
                    )
            }))
        });
        let below_el = below.then(|| {
            vstack(8.).px(px(16.)).pb(px(12.)).rule_b(&t).children(themes_list).children(failed_list)
        });
        let mut ui = self.kit(window, cx);
        let open_folder =
            ui.sec("set-themes-open", "Open folder", Some("icons/folder-open.svg"), move |this, _, cx| {
                if let Err(e) = std::fs::create_dir_all(&folder) {
                    this.toast(Tone::Danger, "Could not open themes folder", Some(e.to_string().into()), cx);
                    return;
                }
                cx.reveal_path(&folder);
            });
        let reload = ui.sec(
            "set-themes-reload",
            if self.themes_loading { "Reloading…" } else { "Reload" },
            Some("icons/refresh-cw.svg"),
            |this, _, cx| this.reload_themes(cx),
        );
        let motion = ui.switch("set-motion", self.reduce_motion, |this, _, cx| {
            this.reduce_motion = !this.reduce_motion;
            set_reduce_motion(this.reduce_motion);
            cx.refresh_windows();
        });
        let custom_row = settings_row(
            &t,
            "Custom themes",
            custom_help,
            hstack(8.).child(open_folder).child(reload).into_any_element(),
        )
        .when(below, |d| d.border_b_0());
        panel_col(&t)
            .child(panel_header(&t, "Appearance"))
            .children(rows)
            .child(custom_row)
            .children(below_el)
            .child(settings_row(
                &t,
                "Reduce motion",
                help_rich(&t, "Turn off pulsing live indicators and transitions."),
                motion.into_any_element(),
            ))
            .into_any_element()
    }

    fn theme_select(
        &self,
        mode: Mode,
        key: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let entries: Vec<_> = self.themes.of_mode(mode).cloned().collect();
        let current = self.themes.entry_for(&self.theme_prefs, mode).id.clone();
        let selected = entries.iter().position(|e| e.id == current).unwrap_or(0);
        let options: SelOpts = entries
            .iter()
            .map(|e| {
                let detail = match (e.custom, e.description.is_empty()) {
                    (true, true) => SharedString::from("Custom theme"),
                    (true, false) => format!("Custom · {}", e.description).into(),
                    (false, _) => e.description.clone().into(),
                };
                (e.name.clone().into(), Some(detail))
            })
            .collect();
        let ids: Vec<String> = entries.iter().map(|e| e.id.clone()).collect();
        let name: SharedString = entries.get(selected).map(|e| e.name.clone()).unwrap_or_default().into();
        let sel = self.kit(window, cx).select(key, name, options, selected, move |this, i, cx| {
            let shown = this.themes.entry_for(&this.theme_prefs, mode).id.clone();
            if let Some(id) = ids.get(i).filter(|id| **id != shown) {
                this.pick_theme(id, cx);
            }
        });
        div().w(px(SELECT_W)).child(sel).into_any_element()
    }
}
