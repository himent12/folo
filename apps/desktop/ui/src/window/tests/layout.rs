//! Layout tests: nested flex rounding at 1x/1.5x, wheel scrolling, cached bounds invalidation,
//! block remeasure cache invalidation, and incremental subtree reuse exactness.

use taffy::{AvailableSpace as Space, LayoutInput, Line, RequestedAxis, RunMode, SizingMode};

use super::*;
use crate::{
    AvailableSpace, Div, Edges, Empty, InteractiveElement, Length, ParentElement, SharedString,
    StatefulInteractiveElement, Style, Styled, div, relative,
    window::{MeasureKey, layout_tree::LayoutTree},
};

fn flex_tree(_: &mut Window, _: &mut Context<TestView>) -> Div {
    div()
        .size_full()
        .flex()
        .flex_col()
        .p(px(10.))
        .border_2()
        .border_color(color(20))
        .gap(px(5.))
        .bg(color(0))
        .child(div().h(px(21.)).bg(color(1)))
        .child(
            div()
                .flex()
                .h(px(30.))
                .gap(px(6.))
                .child(div().w(px(50.)).h_full().bg(color(2)))
                .child(div().flex_1().min_w_0().h_full().bg(color(3)))
                .child(div().w(relative(0.25)).h_full().bg(color(4))),
        )
        .child(div().absolute().top(px(4.)).right(px(4.)).w(px(10.)).h(px(10.)).bg(color(5)))
        .child(
            div()
                .id("scroller")
                .flex_1()
                .overflow_y_scroll()
                .bg(color(6))
                .children((0..3).map(|i| div().h(px(100.)).flex_none().bg(color(7 + i)))),
        )
}

#[test]
fn nested_flex_scale_and_wheel_scroll() {
    #[rustfmt::skip]
    type RectCase = (usize, (f32, f32, f32, f32));
    let cases: [(f32, &[RectCase]); 2] = [
        (
            1.0,
            &[
                (0, (0., 0., 400., 300.)),
                (1, (12., 12., 376., 21.)),
                (2, (12., 38., 50., 30.)),
                (3, (68., 38., 220., 30.)),
                (4, (294., 38., 94., 30.)),
                (5, (384., 6., 10., 10.)),
                (6, (12., 73., 376., 215.)),
                (7, (12., 73., 376., 100.)),
                (9, (12., 273., 376., 100.)),
            ],
        ),
        (
            1.5,
            &[
                (0, (0., 0., 600., 450.)),
                (1, (18., 18., 564., 32.)),
                (2, (18., 57., 75., 45.)),
                (3, (102., 57., 330., 45.)),
                (4, (441., 57., 141., 45.)),
                (5, (576., 9., 15., 15.)),
                (6, (18., 110., 564., 322.)),
                (7, (18., 110., 564., 150.)),
            ],
        ),
    ];
    for (scale, expected) in cases {
        let mut w = Win::open(400., 300., scale, flex_tree);
        for &(c, (x, y, bw, bh)) in expected {
            assert_bounds(w.quad(color(c)), device(x, y, bw, bh, 1.0));
        }
    }

    let mut w = Win::open(400., 300., 1.0, flex_tree);
    w.wheel(100., 150., 20.);
    assert!(!w.is_dirty());
    w.wheel(100., 150., -40.);
    assert!(w.is_dirty());
    w.frame();
    assert_bounds(w.quad(color(7)), device(12., 33., 376., 100., 1.));
    w.wheel(100., 150., -1000.);
    assert!(w.is_dirty());
    w.frame();
    assert_bounds(w.quad(color(7)), device(12., -12., 376., 100., 1.));
    w.wheel(100., 150., -10.);
    assert!(!w.is_dirty());
    let clip = w.app.scene(w.handle).primitives.iter().find_map(|p| match p {
        Primitive::Quad(q) if q.background.solid == color(7) => Some(q.clip),
        _ => None,
    });
    assert_bounds(clip.unwrap(), device(12., 73., 376., 215., 1.));
    w.wheel(100., 20., 100.);
    assert!(!w.is_dirty());
}

#[test]
fn recomputed_bounds_block_remeasure_truncated_text_and_flex_none() {
    let mut w = Win::open_1x(400., 300., || div().size_full());
    w.with(|win, cx| {
        let child = win.request_layout(
            Style {
                size: size(Length::Definite(relative(0.5)), Length::Definite(px(20.).into())),
                ..Default::default()
            },
            [],
            cx,
        );
        let parent = win.request_layout(
            Style {
                size: size(Length::Definite(relative(1.0)), Length::Definite(px(50.).into())),
                padding: Edges::all(px(10.).into()),
                ..Default::default()
            },
            [child],
            cx,
        );
        for (avail_w, child_w) in [(200., 90.), (400., 190.)] {
            win.compute_layout(
                parent,
                size(AvailableSpace::Definite(px(avail_w)), AvailableSpace::Definite(px(100.))),
                cx,
            );
            assert_eq!(
                win.layout_bounds(child),
                Bounds::new(point(px(10.), px(10.)), size(px(child_w), px(20.)))
            );
            assert_eq!(
                win.layout_bounds(parent),
                Bounds::new(point(px(0.), px(0.)), size(px(avail_w), px(50.)))
            );
        }

        // Measuring a block after its final layout must not leave children at measured width.
        let req = |run_mode, width, available| LayoutInput {
            run_mode,
            sizing_mode: SizingMode::InherentSize,
            axis: RequestedAxis::Both,
            known_dimensions: taffy::Size { width, height: None },
            parent_size: taffy::Size { width, height: None },
            available_space: taffy::Size { width: available, height: Space::MaxContent },
            vertical_margins_are_collapsible: Line::FALSE,
        };
        let content = win.request_layout(
            Style { size: size(relative(1.).into(), Length::from(px(10.))), ..Style::default() },
            [],
            cx,
        );
        let card = win.request_layout(Style::default(), [content], cx);
        let mut engine = win.layout_engine.take().expect("layout engine");
        let w_of = |t: &LayoutTree| t.unrounded(content.0).size.width;
        engine.tree.request(card.0, req(RunMode::PerformLayout, Some(800.), Space::Definite(800.)), win, cx);
        assert_eq!(w_of(&engine.tree), 800.);
        engine.tree.request(card.0, req(RunMode::ComputeSize, None, Space::MinContent), win, cx);
        assert_eq!(w_of(&engine.tree), 0.);
        engine.tree.request(card.0, req(RunMode::PerformLayout, Some(800.), Space::Definite(800.)), win, cx);
        assert_eq!(w_of(&engine.tree), 800.);
        win.layout_engine = Some(engine);
    });

    let mut wt = Win::open_1x(1000., 200., || {
        div()
            .size_full()
            .flex()
            .items_start()
            .justify_between()
            .gap(px(16.))
            .child(
                div().flex().flex_col().flex_1().gap(px(4.)).min_w_0().child(
                    div().h(px(28.)).w_full().flex().items_center().min_w_0().child(
                        div()
                            .w_full()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .min_w_0()
                            .child(
                                div()
                                    .bg(color(1))
                                    .text_size(px(20.))
                                    .line_height(px(28.))
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_normal()
                                    .line_clamp(1)
                                    .text_ellipsis()
                                    .child("shapes-hard"),
                            )
                            .child(div().flex_none().bg(color(2)).w(px(40.)).h(px(20.))),
                    ),
                ),
            )
            .child(div().bg(color(3)).w(px(200.)).h(px(28.)))
    });
    let (q1, q2) = (wt.quad(color(1)), wt.quad(color(2)));
    assert!(q1.size.width > ScaledPixels(50.) && q2.origin.x > q1.origin.x + q1.size.width);

    let mut w2 = Win::open_1x(200., 40., || {
        div()
            .size_full()
            .flex()
            .child(div().flex_1().h_full().bg(color(1)))
            .child(div().flex_1().flex_none().w(px(60.)).h_full().bg(color(2)))
    });
    assert_eq!(
        (w2.quad(color(1)).size.width, w2.quad(color(2)).size.width, w2.quad(color(2)).origin.x),
        (ScaledPixels(140.), ScaledPixels(60.), ScaledPixels(140.))
    );
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const WORDS: [&str; 8] = ["run", "loss", "0.6123", "epoch", "validation", "mAP50-95", "·", "shapes-hard"];

#[derive(Clone)]
enum RandNode {
    Text { words: Vec<usize>, flags: u8 }, // bit 0 nowrap, 1 truncate, 2 clamp
    Box { kind: u8, width: u8, pad: u8, gap: u8, flags: u8, children: Vec<RandNode> }, // bit 0 grow, 1 center
}

fn rand_node(r: &mut Rng, d: u32) -> RandNode {
    if d == 0 || r.below(3) == 0 {
        let words = (0..1 + r.below(6)).map(|_| r.below(WORDS.len() as u64) as usize).collect();
        let flags = (r.below(3) == 0) as u8 | ((r.below(3) == 0) as u8) << 1 | ((r.below(4) == 0) as u8) << 2;
        return RandNode::Text { words, flags };
    }
    RandNode::Box {
        kind: r.below(4) as u8,
        width: r.below(4) as u8,
        pad: r.below(3) as u8,
        gap: r.below(3) as u8,
        flags: (r.below(2) == 0) as u8 | ((r.below(2) == 0) as u8) << 1,
        children: (0..1 + r.below(4)).map(|_| rand_node(r, d - 1)).collect(),
    }
}

fn mutate(r: &mut Rng, n: &mut RandNode) {
    match n {
        RandNode::Text { words, flags } => match r.below(5) {
            0 => words.push(r.below(WORDS.len() as u64) as usize),
            1 if words.len() > 1 => _ = words.pop(),
            k @ 2..=4 => *flags ^= 1 << (k - 2),
            _ => {}
        },
        RandNode::Box { children, kind, width, flags, .. } => {
            if !children.is_empty() && r.below(3) != 0 {
                let ix = r.below(children.len() as u64) as usize;
                return mutate(r, &mut children[ix]);
            }
            match r.below(6) {
                0 => children.push(rand_node(r, 2)),
                1 if children.len() > 1 => _ = children.remove(r.below(children.len() as u64) as usize),
                2 => *kind = r.below(4) as u8,
                3 => *width = r.below(4) as u8,
                4 => *flags ^= 1,
                _ => {}
            }
        }
    }
}

fn build_rand(n: &RandNode, ix: &mut usize) -> AnyElement {
    *ix += 1;
    match n {
        RandNode::Text { words, flags } => {
            let text: String = words.iter().map(|&w| WORDS[w]).collect::<Vec<_>>().join(" ");
            let mut el = div().text_color(hsla(0., 0., 0., 1.)).min_w_0();
            if flags & 1 != 0 {
                el = el.whitespace_nowrap();
            }
            if flags & 2 != 0 {
                el = el.text_ellipsis();
            }
            if flags & 4 != 0 {
                el = el.line_clamp(2);
            }
            el.child(SharedString::from(text)).into_any_element()
        }
        RandNode::Box { kind, width, pad, gap, flags, children } => {
            let mut el: Div = div()
                .bg(hsla((*ix as f32 * 0.13) % 1., 0.6, 0.6, 1.))
                .p(px(*pad as f32 * 3.))
                .gap(px(*gap as f32 * 2.));
            el = match kind {
                0 => el.flex(),
                1 => el.flex().flex_col(),
                2 => el.flex().flex_wrap(),
                _ => el.grid().grid_cols(2),
            };
            el = match width {
                1 => el.w(px(70.)),
                2 => el.w(relative(0.5)),
                3 => el.min_w_0().overflow_hidden(),
                _ => el,
            };
            if flags & 1 != 0 {
                el = el.flex_1();
            }
            if flags & 2 != 0 {
                el = el.items_center();
            }
            el.children(children.iter().map(|c| build_rand(c, ix))).into_any_element()
        }
    }
}

fn rand_win(model: Rc<RefCell<(RandNode, f32)>>) -> Win {
    Win::open(260., 200., 1.5, move |_, _| {
        let (node, width) = &*model.borrow();
        div().w(px(*width)).flex().flex_col().child(build_rand(node, &mut 0))
    })
}

#[test]
fn a_reused_layout_is_the_layout_of_a_new_window() {
    for seed in 1..=24u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let model = Rc::new(RefCell::new((rand_node(&mut rng, 4), 240.)));
        let mut w = rand_win(model.clone());
        for step in 0..12 {
            {
                let mut m = model.borrow_mut();
                match rng.below(5) {
                    0 => m.1 = 120. + rng.below(140) as f32,
                    1 => {}
                    _ => mutate(&mut rng, &mut m.0),
                }
            }
            w.refresh_frame();
            let reused = w.frame().clone();
            let mut fresh = rand_win(Rc::new(RefCell::new(model.borrow().clone())));
            assert!(fresh.frame() == &reused, "seed {seed}, step {step}");
        }
    }
}

#[test]
fn reuse_invalidation_and_cached_style_precedence() {
    let mut rng = Rng(7);
    let mut w = rand_win(Rc::new(RefCell::new((rand_node(&mut rng, 4), 240.))));
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));
    w.app.update(|cx| cx.text_system().add_fonts(Vec::new())).unwrap();
    w.refresh_frame();
    let (ans, comp) = w.layout_stats();
    assert!(ans == 0 && comp > 0);

    // Wide 16-child container reuses layout and clears frame_styles.
    let mut wide = Win::open_1x(300., 200., || {
        div()
            .size_full()
            .flex()
            .flex_col()
            .children((0..16).map(|i| div().h(px(10.)).bg(hsla(i as f32 * 0.05, 0.5, 0.5, 1.))))
    });
    wide.refresh_frame();
    assert_eq!(wide.layout_stats(), (1, 0));
    assert!(wide.with(|win, _| win.frame_styles.is_empty()));

    // Scale change lays out anew; root laid out fewer times diverges identically to fresh.
    let render = |_: &mut Window, _: &mut Context<TestView>| {
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(div().bg(hsla(0.3, 0.6, 0.6, 1.)).child(SharedString::from("loss 0.6123 epoch")))
    };
    let mut scaled = Win::open(300., 200., 1.0, render);
    scaled.with(|win, cx| win.on_resize(size(px(150.), px(100.)), 2.0, cx));
    let rescaled = scaled.frame().clone();
    let mut fresh = Win::open(150., 100., 2.0, render);
    assert_eq!(scaled.quads(hsla(0.3, 0.6, 0.6, 1.)), fresh.quads(hsla(0.3, 0.6, 0.6, 1.)));
    assert!(fresh.frame() == &rescaled);

    let lay_out = |win: &mut Window, cx: &mut App, widths: &[f32]| {
        let calls = log();
        let leaves: Vec<_> = ["alpha", "beta gamma"]
            .into_iter()
            .enumerate()
            .map(|(ix, text)| {
                let calls = calls.clone();
                win.request_keyed_measured_layout(
                    Style::default(),
                    MeasureKey::Text { hash: ix as u64, text: text.into() },
                    || {},
                    move |known, avail, _, _| {
                        calls.borrow_mut().push(format!("{ix} {known:?} {avail:?}"));
                        let w = match avail.width {
                            AvailableSpace::Definite(w) => w.min(px(text.len() as f32 * 7.)),
                            _ => px(text.len() as f32 * 7.),
                        };
                        size(w, px(10. * (text.len() as f32 * 7. / w.0).ceil()))
                    },
                )
            })
            .collect();
        let root = win.request_layout(
            Style { display: crate::Display::Flex, ..Style::default() },
            leaves.iter().copied(),
            cx,
        );
        for &width in widths {
            win.compute_layout(
                root,
                size(AvailableSpace::Definite(px(width)), AvailableSpace::MinContent),
                cx,
            );
        }
        let bounds: Vec<_> =
            std::iter::once(root).chain(leaves).map(|id| format!("{:?}", win.layout_bounds(id))).collect();
        (bounds, calls.borrow().clone())
    };
    let (reused, fresh_res) = scaled.with(|win, cx| {
        let clear = |w: &mut Window| w.layout_engine.as_mut().expect("engine").clear();
        clear(win);
        lay_out(win, cx, &[60., 30.]);
        clear(win);
        let reused = lay_out(win, cx, &[60.]);
        clear(win);
        clear(win);
        (reused, lay_out(win, cx, &[60.]))
    });
    assert_eq!(reused, fresh_res);

    // Cached style hover/active precedence + mutation invalidation.
    let (base, hover, active) = (color(1), color(4), color(8));
    let mut cs = Win::open_1x(200., 100., move || {
        div().id("btn").size(px(80.)).bg(base).hover(move |s| s.bg(hover)).active(move |s| s.bg(active))
    });
    assert!(cs.has_quad(base));
    cs.move_frame(20., 20.);
    assert!(cs.has_quad(hover));
    cs.down(20., 20.);
    cs.frame();
    assert!(cs.has_quad(active));
    let mut el = div().bg(base);
    el.interactivity.cached_style = Some(0);
    let _ = el.style();
    assert!(el.interactivity.cached_style.is_none());
}

#[test]
fn layout_style_matches_style_to_taffy_on_every_getter() {
    use std::hash::Hasher as _;
    use taffy::{
        CoreStyle as _, FlexboxContainerStyle, FlexboxItemStyle, GenericGridTemplateComponent,
        GenericRepetition, GridContainerStyle, GridItemStyle,
    };

    fn collect_tracks<I, S, R>(
        iter: Option<I>,
    ) -> Vec<(Option<taffy::RepetitionCount>, Vec<taffy::TrackSizingFunction>)>
    where
        I: Iterator<Item = GenericGridTemplateComponent<S, R>>,
        S: taffy::CheapCloneStr,
        R: GenericRepetition<CustomIdent = S>,
    {
        iter.into_iter()
            .flatten()
            .map(|c| match c {
                GenericGridTemplateComponent::Single(t) => (None, vec![t]),
                GenericGridTemplateComponent::Repeat(r) => (Some(r.count()), r.tracks().collect()),
            })
            .collect()
    }

    use crate::{
        AbsoluteLength, AlignContent, AlignItems, DefiniteLength, Display, FlexDirection, FlexWrap,
        JustifyContent, Overflow, Position, rems, window::layout_tree::style::LayoutStyle,
    };

    let assert_matches = |ui: &Style, rem: Pixels, scale: f32, label: &str| {
        let compact = LayoutStyle::from_ui(ui, rem, scale);
        let taffy = ui.to_taffy(rem, scale);
        assert_eq!(compact.box_generation_mode(), taffy.box_generation_mode(), "{label}");
        assert_eq!(compact.is_block(), taffy.is_block(), "{label}");
        assert_eq!(compact.overflow(), taffy.overflow(), "{label}");
        assert_eq!(compact.scrollbar_width().to_bits(), taffy.scrollbar_width().to_bits(), "{label}");
        assert_eq!(compact.position(), taffy.position(), "{label}");
        assert_eq!(compact.inset(), taffy.inset(), "{label}");
        assert_eq!(compact.size(), taffy.size(), "{label}");
        assert_eq!(compact.min_size(), taffy.min_size(), "{label}");
        assert_eq!(compact.max_size(), taffy.max_size(), "{label}");
        assert_eq!(compact.aspect_ratio(), taffy.aspect_ratio(), "{label}");
        assert_eq!(compact.margin(), taffy.margin(), "{label}");
        assert_eq!(compact.padding(), taffy.padding(), "{label}");
        assert_eq!(compact.border(), taffy.border(), "{label}");
        assert_eq!(compact.flex_direction(), taffy.flex_direction(), "{label}");
        assert_eq!(compact.flex_wrap(), taffy.flex_wrap(), "{label}");
        assert_eq!(FlexboxContainerStyle::gap(&compact), FlexboxContainerStyle::gap(&taffy), "{label}");
        assert_eq!(
            FlexboxContainerStyle::align_content(&compact),
            FlexboxContainerStyle::align_content(&taffy),
            "{label}"
        );
        assert_eq!(
            FlexboxContainerStyle::align_items(&compact),
            FlexboxContainerStyle::align_items(&taffy),
            "{label}"
        );
        assert_eq!(
            FlexboxContainerStyle::justify_content(&compact),
            FlexboxContainerStyle::justify_content(&taffy),
            "{label}"
        );
        assert_eq!(compact.flex_basis(), taffy.flex_basis(), "{label}");
        assert_eq!(compact.flex_grow().to_bits(), taffy.flex_grow().to_bits(), "{label}");
        assert_eq!(compact.flex_shrink().to_bits(), taffy.flex_shrink().to_bits(), "{label}");
        assert_eq!(FlexboxItemStyle::align_self(&compact), FlexboxItemStyle::align_self(&taffy), "{label}");
        assert_eq!(GridItemStyle::align_self(&compact), GridItemStyle::align_self(&taffy), "{label}");
        assert_eq!(GridContainerStyle::gap(&compact), GridContainerStyle::gap(&taffy), "{label}");
        assert_eq!(
            GridContainerStyle::align_content(&compact),
            GridContainerStyle::align_content(&taffy),
            "{label}"
        );
        assert_eq!(
            GridContainerStyle::justify_content(&compact),
            GridContainerStyle::justify_content(&taffy),
            "{label}"
        );
        assert_eq!(
            GridContainerStyle::align_items(&compact),
            GridContainerStyle::align_items(&taffy),
            "{label}"
        );
        assert_eq!(compact.grid_auto_rows().count(), taffy.grid_auto_rows().count(), "{label}");
        assert_eq!(compact.grid_auto_columns().count(), taffy.grid_auto_columns().count(), "{label}");
        assert_eq!(
            compact.grid_template_areas().map(Iterator::count),
            taffy.grid_template_areas().map(Iterator::count),
            "{label}"
        );
        assert_eq!(
            compact.grid_template_column_names().map(Iterator::count),
            taffy.grid_template_column_names().map(Iterator::count),
            "{label}"
        );
        assert_eq!(
            compact.grid_template_row_names().map(Iterator::count),
            taffy.grid_template_row_names().map(Iterator::count),
            "{label}"
        );

        assert_eq!(
            collect_tracks(compact.grid_template_rows()),
            collect_tracks(taffy.grid_template_rows()),
            "{label} grid_rows"
        );
        assert_eq!(
            collect_tracks(compact.grid_template_columns()),
            collect_tracks(taffy.grid_template_columns()),
            "{label} grid_cols"
        );
    };

    assert_eq!(LayoutStyle::from_ui(&Style::default(), px(16.), 1.5), LayoutStyle::DEFAULT);
    assert_matches(&Style::default(), px(16.), 1.5, "default");

    let mut h = crate::text::fx_hash::FxHasher::default();
    LayoutStyle::DEFAULT.hash_into(&mut h);
    assert_eq!(h.finish(), LayoutStyle::default_style_hash());

    let mut rng = Rng(0x5A17_F010);
    let rand_abs = |r: &mut Rng| match r.below(3) {
        0 => AbsoluteLength::Pixels(px(r.below(40) as f32)),
        1 => AbsoluteLength::Rems(rems((r.below(5) as f32) * 0.5)),
        _ => AbsoluteLength::Pixels(px(0.)),
    };
    let rand_def = |r: &mut Rng| match r.below(2) {
        0 => DefiniteLength::Absolute(rand_abs(r)),
        _ => DefiniteLength::Fraction((r.below(10) as f32) * 0.1),
    };
    let rand_len = |r: &mut Rng| match r.below(3) {
        0 => Length::Auto,
        _ => Length::Definite(rand_def(r)),
    };
    let rand_ov = |r: &mut Rng| match r.below(3) {
        0 => Overflow::Visible,
        1 => Overflow::Hidden,
        _ => Overflow::Scroll,
    };
    let rand_ai = |r: &mut Rng| match r.below(6) {
        0 => None,
        1 => Some(AlignItems::FlexStart),
        2 => Some(AlignItems::FlexEnd),
        3 => Some(AlignItems::Center),
        4 => Some(AlignItems::Baseline),
        _ => Some(AlignItems::Stretch),
    };
    let rand_ac = |r: &mut Rng| match r.below(6) {
        0 => None,
        1 => Some(AlignContent::Start),
        2 => Some(AlignContent::Center),
        3 => Some(AlignContent::SpaceBetween),
        4 => Some(AlignContent::SpaceAround),
        _ => Some(AlignContent::Stretch),
    };
    let rand_jc = |r: &mut Rng| match r.below(6) {
        0 => None,
        1 => Some(JustifyContent::Start),
        2 => Some(JustifyContent::End),
        3 => Some(JustifyContent::Center),
        4 => Some(JustifyContent::SpaceBetween),
        _ => Some(JustifyContent::SpaceEvenly),
    };

    for ix in 0..48 {
        let s = Style {
            display: match rng.below(4) {
                0 => Display::Block,
                1 => Display::Flex,
                2 => Display::Grid,
                _ => Display::None,
            },
            overflow: point(rand_ov(&mut rng), rand_ov(&mut rng)),
            scrollbar_width: rand_abs(&mut rng),
            position: if rng.below(2) == 0 { Position::Relative } else { Position::Absolute },
            inset: Edges {
                top: rand_len(&mut rng),
                right: rand_len(&mut rng),
                bottom: rand_len(&mut rng),
                left: rand_len(&mut rng),
            },
            size: size(rand_len(&mut rng), rand_len(&mut rng)),
            min_size: size(rand_len(&mut rng), rand_len(&mut rng)),
            max_size: size(rand_len(&mut rng), rand_len(&mut rng)),
            aspect_ratio: (rng.below(3) == 0).then(|| 0.5 + rng.below(4) as f32 * 0.5),
            margin: Edges {
                top: rand_len(&mut rng),
                right: rand_len(&mut rng),
                bottom: rand_len(&mut rng),
                left: rand_len(&mut rng),
            },
            padding: Edges {
                top: rand_def(&mut rng),
                right: rand_def(&mut rng),
                bottom: rand_def(&mut rng),
                left: rand_def(&mut rng),
            },
            border_widths: Edges {
                top: rand_abs(&mut rng),
                right: rand_abs(&mut rng),
                bottom: rand_abs(&mut rng),
                left: rand_abs(&mut rng),
            },
            align_items: rand_ai(&mut rng),
            align_self: rand_ai(&mut rng),
            align_content: rand_ac(&mut rng),
            justify_content: rand_jc(&mut rng),
            gap: size(rand_def(&mut rng), rand_def(&mut rng)),
            flex_direction: match rng.below(4) {
                0 => FlexDirection::Row,
                1 => FlexDirection::Column,
                2 => FlexDirection::RowReverse,
                _ => FlexDirection::ColumnReverse,
            },
            flex_wrap: match rng.below(3) {
                0 => FlexWrap::NoWrap,
                1 => FlexWrap::Wrap,
                _ => FlexWrap::WrapReverse,
            },
            flex_basis: rand_len(&mut rng),
            flex_grow: rng.below(4) as f32,
            flex_shrink: rng.below(3) as f32,
            grid_rows: (rng.below(3) == 0).then(|| (1 + rng.below(5)) as u16),
            grid_cols: (rng.below(3) == 0).then(|| (1 + rng.below(5)) as u16),
            ..Style::default()
        };
        let scale = if ix % 2 == 0 { 1.0 } else { 1.5 };
        assert_matches(&s, px(16.), scale, &format!("case {ix}"));
    }
}

#[test]
fn lazy_caches_and_intrusive_duplicate_sig_matching() {
    let changed = Rc::new(Cell::new(None::<usize>));
    let render = |changed: Rc<Cell<Option<usize>>>| {
        move |_: &mut Window, _: &mut Context<TestView>| {
            let mut root = div().size_full().flex().flex_wrap().gap(px(2.));
            for i in 0..64 {
                let w = if changed.get() == Some(i) { 48. } else { 24. };
                root =
                    root.child(div().w(px(w)).h(px(16.)).bg(color(i % 4)).text_color(color(0)).child("same"));
            }
            root
        }
    };

    let mut w = Win::open(320., 240., 1.5, render(changed.clone()));
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));
    assert_eq!(w.read(|win| win.layout_engine.as_ref().expect("engine").tree.allocated_caches()), 0);
    // A second steady frame trims Frame 0's full-tree Taffy cache slab down to the steady-state floor.
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));
    let steady_cap = w.read(|win| win.layout_engine.as_ref().expect("engine").tree.caches_capacity());
    assert!(steady_cap <= 24, "expected Frame 0 cache slab to shrink in steady state, got cap={steady_cap}");

    changed.set(Some(37));
    w.refresh_frame();
    let reused_fb = w.frame().clone();
    let mut fresh = Win::open(320., 240., 1.5, render(Rc::new(Cell::new(Some(37)))));
    assert!(fresh.frame() == &reused_fb);
    // Only the diverged root + changed item should need Taffy caches (far fewer than all 129 nodes).
    let caches = w.read(|win| win.layout_engine.as_ref().expect("engine").tree.allocated_caches());
    assert!(caches < 16, "expected lazy cache allocation on partial reuse, got {caches}");
}

#[test]
fn default_style_none_and_some_default_cross_reuse() {
    let flip = Rc::new(Cell::new(false));
    let flip_for_view = flip.clone();
    let mut w = Win::open(160., 80., 1.0, move |_: &mut Window, _: &mut Context<TestView>| {
        let swapped = flip_for_view.get();
        let a: AnyElement = if swapped { div().into_any_element() } else { Empty.into_any_element() };
        let b: AnyElement = if swapped { Empty.into_any_element() } else { div().into_any_element() };
        div().size_full().flex().child(a).child(b)
    });

    // Swapping Empty (`None` default style) with default-styled `div()` (`Some(LayoutStyle::DEFAULT)`)
    // must produce identical signatures and cross-reuse with zero fresh layout work.
    flip.set(true);
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));

    flip.set(false);
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));
}
