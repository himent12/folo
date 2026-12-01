//! Layout tests: nested flex rounding at 1x/1.5x, wheel scrolling, cached bounds invalidation,
//! block remeasure cache invalidation, and incremental subtree reuse exactness.

use taffy::{AvailableSpace as Space, LayoutInput, Line, RequestedAxis, RunMode, SizingMode};

use super::*;
use crate::{
    AvailableSpace, Div, Edges, InteractiveElement, Length, ParentElement, SharedString,
    StatefulInteractiveElement, Style, Styled, div, relative,
    window::{MeasureKey, layout_tree::LayoutTree},
};

fn flex_tree(_: &mut Window, _: &mut Context<TestView>) -> AnyElement {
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
        .into_any_element()
}

#[test]
fn nested_flex_at_scale_1_and_1_5() {
    for (scale, expected) in [
        (
            1.0,
            [
                (0, (0., 0., 400., 300.)),
                (1, (12., 12., 376., 21.)),
                (2, (12., 38., 50., 30.)),
                (3, (68., 38., 220., 30.)),
                (4, (294., 38., 94., 30.)),
                (5, (384., 6., 10., 10.)),
                (6, (12., 73., 376., 215.)),
                (7, (12., 73., 376., 100.)),
                (9, (12., 273., 376., 100.)),
            ]
            .as_slice(),
        ),
        (
            1.5,
            [
                (0, (0., 0., 600., 450.)),
                (1, (18., 18., 564., 32.)),
                (2, (18., 57., 75., 45.)),
                (3, (102., 57., 330., 45.)),
                (4, (441., 57., 141., 45.)),
                (5, (576., 9., 15., 15.)),
                (6, (18., 110., 564., 322.)),
                (7, (18., 110., 564., 150.)),
            ]
            .as_slice(),
        ),
    ] {
        let mut w = Win::open(400., 300., scale, flex_tree);
        for &(c, (x, y, bw, bh)) in expected {
            assert_bounds(w.quad(color(c)), device(x, y, bw, bh, 1.0));
        }
    }
}

#[test]
fn wheel_scrolls_clamps_and_moves_children() {
    let mut w = Win::open(400., 300., 1.0, flex_tree);
    w.wheel(100., 150., 0., 20.);
    assert!(!w.is_dirty(), "clamped wheel up at top does not redraw");
    w.wheel(100., 150., 0., -40.);
    assert!(w.is_dirty());
    w.frame();
    assert_bounds(w.quad(color(7)), device(12., 33., 376., 100., 1.));
    w.wheel(100., 150., 0., -1000.);
    assert!(w.is_dirty());
    w.frame();
    assert_bounds(w.quad(color(7)), device(12., -12., 376., 100., 1.));
    w.wheel(100., 150., 0., -10.);
    assert!(!w.is_dirty(), "clamped wheel down at bottom does not redraw");
    let clip = w.app.scene(w.handle).primitives.iter().find_map(|p| match p {
        Primitive::Quad(q) if q.background.solid == color(7) => Some(q.clip),
        _ => None,
    });
    assert_bounds(clip.unwrap(), device(12., 73., 376., 215., 1.));
    w.wheel(100., 20., 0., 100.);
    assert!(!w.is_dirty());
}

#[test]
fn recomputed_layout_invalidates_cached_bounds_for_entire_subtree() {
    let mut w = Win::open_1x(400., 300., |_, _| div().size_full().into_any_element());
    w.with(|win, cx| {
        let child_style = Style {
            size: size(Length::Definite(relative(0.5)), Length::Definite(px(20.).into())),
            ..Default::default()
        };
        let child = win.request_layout(child_style, [], cx);

        let parent_style = Style {
            size: size(Length::Definite(relative(1.0)), Length::Definite(px(50.).into())),
            padding: Edges::all(px(10.).into()),
            ..Default::default()
        };
        let parent = win.request_layout(parent_style, [child], cx);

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
    });
}

#[test]
fn truncated_text_and_flex_none_layout_rules() {
    let mut w = Win::open_1x(1000., 200., |_, _| {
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
            .into_any_element()
    });
    let (q1, q2) = (w.quad(color(1)), w.quad(color(2)));
    assert!(q1.size.width > ScaledPixels(50.));
    assert!(q2.origin.x > q1.origin.x + q1.size.width);

    let mut w2 = Win::open_1x(200., 40., |_, _| {
        div()
            .size_full()
            .flex()
            .child(div().flex_1().h_full().bg(color(1)))
            .child(div().flex_1().flex_none().w(px(60.)).h_full().bg(color(2)))
            .into_any_element()
    });
    assert_eq!(w2.quad(color(1)).size.width, ScaledPixels(140.));
    let q2 = w2.quad(color(2));
    assert_eq!((q2.size.width, q2.origin.x), (ScaledPixels(60.), ScaledPixels(140.)));
}

#[test]
fn measuring_a_block_after_its_final_layout_does_not_leave_its_children_at_the_measured_width() {
    let req = |run_mode, width, available| LayoutInput {
        run_mode,
        sizing_mode: SizingMode::InherentSize,
        axis: RequestedAxis::Both,
        known_dimensions: taffy::Size { width, height: None },
        parent_size: taffy::Size { width, height: None },
        available_space: taffy::Size { width: available, height: Space::MaxContent },
        vertical_margins_are_collapsible: Line::FALSE,
    };
    let mut w = Win::open_1x(400., 300., |_, _| div().into_any_element());
    w.with(|win, cx| {
        let content = win.request_layout(
            Style { size: size(relative(1.).into(), Length::from(px(10.))), ..Style::default() },
            [],
            cx,
        );
        let card = win.request_layout(Style::default(), [content], cx);
        let mut engine = win.layout_engine.take().expect("layout engine");
        let tree = &mut engine.tree;
        let width = |tree: &LayoutTree| tree.unrounded(content.0).size.width;
        tree.request(card.0, req(RunMode::PerformLayout, Some(800.), Space::Definite(800.)), win, cx);
        assert_eq!(width(tree), 800.);
        tree.request(card.0, req(RunMode::ComputeSize, None, Space::MinContent), win, cx);
        assert_eq!(width(tree), 0.);
        tree.request(card.0, req(RunMode::PerformLayout, Some(800.), Space::Definite(800.)), win, cx);
        assert_eq!(width(tree), 800.);
        win.layout_engine = Some(engine);
    });
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const WORDS: [&str; 8] = ["run", "loss", "0.6123", "epoch", "validation", "mAP50-95", "·", "shapes-hard"];

#[derive(Clone)]
enum RandNode {
    Text { words: Vec<usize>, nowrap: bool, truncate: bool, clamp: bool },
    Box { kind: u8, width: u8, grow: bool, padding: u8, gap: u8, center: bool, children: Vec<RandNode> },
}

fn random_node(rng: &mut Rng, depth: u32) -> RandNode {
    if depth == 0 || rng.below(3) == 0 {
        let words = (0..1 + rng.below(6)).map(|_| rng.below(WORDS.len() as u64) as usize).collect();
        return RandNode::Text {
            words,
            nowrap: rng.below(3) == 0,
            truncate: rng.below(3) == 0,
            clamp: rng.below(4) == 0,
        };
    }
    let children = (0..1 + rng.below(4)).map(|_| random_node(rng, depth - 1)).collect();
    RandNode::Box {
        kind: rng.below(4) as u8,
        width: rng.below(4) as u8,
        grow: rng.below(2) == 0,
        padding: rng.below(3) as u8,
        gap: rng.below(3) as u8,
        center: rng.below(2) == 0,
        children,
    }
}

fn mutate(rng: &mut Rng, node: &mut RandNode) {
    match node {
        RandNode::Text { words, nowrap, truncate, clamp } => match rng.below(5) {
            0 => words.push(rng.below(WORDS.len() as u64) as usize),
            1 if words.len() > 1 => {
                words.pop();
            }
            2 => *nowrap = !*nowrap,
            3 => *clamp = !*clamp,
            _ => *truncate = !*truncate,
        },
        RandNode::Box { children, kind, width, grow, .. } => {
            if !children.is_empty() && rng.below(3) != 0 {
                let ix = rng.below(children.len() as u64) as usize;
                mutate(rng, &mut children[ix]);
                return;
            }
            match rng.below(6) {
                0 => children.push(random_node(rng, 2)),
                1 if children.len() > 1 => {
                    children.remove(rng.below(children.len() as u64) as usize);
                }
                2 => *kind = rng.below(4) as u8,
                3 => *width = rng.below(4) as u8,
                4 => *grow = !*grow,
                _ => {}
            }
        }
    }
}

fn build_rand(node: &RandNode, ix: &mut usize) -> AnyElement {
    *ix += 1;
    let bg = hsla((*ix as f32 * 0.13) % 1., 0.6, 0.6, 1.);
    match node {
        RandNode::Text { words, nowrap, truncate, clamp } => {
            let text: String = words.iter().map(|w| WORDS[*w]).collect::<Vec<_>>().join(" ");
            let mut el = div().text_color(hsla(0., 0., 0., 1.)).min_w_0();
            if *nowrap {
                el = el.whitespace_nowrap();
            }
            if *truncate {
                el = el.text_ellipsis();
            }
            if *clamp {
                el = el.line_clamp(2);
            }
            el.child(SharedString::from(text)).into_any_element()
        }
        RandNode::Box { kind, width, grow, padding, gap, center, children } => {
            let mut el: Div = div().bg(bg).p(px(*padding as f32 * 3.)).gap(px(*gap as f32 * 2.));
            el = match kind {
                0 => el.flex(),
                1 => el.flex().flex_col(),
                2 => el.flex().flex_wrap(),
                _ => el.grid().grid_cols(2),
            };
            el = match width {
                0 => el,
                1 => el.w(px(70.)),
                2 => el.w(relative(0.5)),
                _ => el.min_w_0().overflow_hidden(),
            };
            if *grow {
                el = el.flex_1();
            }
            if *center {
                el = el.items_center();
            }
            el.children(children.iter().map(|c| build_rand(c, ix))).into_any_element()
        }
    }
}

fn rand_win(model: Rc<RefCell<(RandNode, f32)>>) -> Win {
    Win::open(260., 200., 1.5, move |_, _| {
        let (node, width) = &*model.borrow();
        div().w(px(*width)).flex().flex_col().child(build_rand(node, &mut 0)).into_any_element()
    })
}

#[test]
fn a_reused_layout_is_the_layout_of_a_new_window() {
    for seed in 1..=24u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let model = Rc::new(RefCell::new((random_node(&mut rng, 4), 240.)));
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
            w.refresh();
            let reused = w.frame().clone();
            let mut fresh = rand_win(Rc::new(RefCell::new(model.borrow().clone())));
            assert!(fresh.frame() == &reused, "seed {seed}, step {step}");
        }
    }
}

#[test]
fn reuse_invalidation_and_caching_rules() {
    // 1. Unchanged frame lays out nothing again; adding fonts invalidates reuse.
    let mut rng = Rng(7);
    let model = Rc::new(RefCell::new((random_node(&mut rng, 4), 240.)));
    let mut w = rand_win(model);
    w.refresh_frame();
    assert_eq!(w.layout_stats(), (1, 0));
    w.app.update(|cx| cx.text_system().add_fonts(Vec::new())).expect("add no fonts");
    w.refresh_frame();
    let (ans, comp) = w.layout_stats();
    assert!(ans == 0 && comp > 0);

    // 2. Wide 16-child container reuses layout and clears frame_styles.
    let mut wide = Win::open_1x(300., 200., |_, _| {
        div()
            .size_full()
            .flex()
            .flex_col()
            .children((0..16).map(|i| div().h(px(10.)).bg(hsla((i as f32) * 0.05, 0.5, 0.5, 1.))))
            .into_any_element()
    });
    wide.refresh_frame();
    assert_eq!(wide.layout_stats(), (1, 0));
    assert!(wide.with(|win, _| win.frame_styles.is_empty()));

    // 3. Scale change lays out anew (same device pixels, different logical scale).
    let render = |_: &mut Window, _: &mut Context<TestView>| {
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(div().bg(hsla(0.3, 0.6, 0.6, 1.)).child(SharedString::from("loss 0.6123 epoch")))
            .into_any_element()
    };
    let mut scaled = Win::open(300., 200., 1.0, render);
    scaled.with(|win, cx| win.on_resize(size(px(150.), px(100.)), 2.0, cx));
    let rescaled = scaled.frame().clone();
    let mut fresh = Win::open(150., 100., 2.0, render);
    assert_eq!(scaled.quads(hsla(0.3, 0.6, 0.6, 1.)), fresh.quads(hsla(0.3, 0.6, 0.6, 1.)));
    assert!(fresh.frame() == &rescaled);

    // 4. Root laid out fewer times than last frame diverges and recomputes identically to fresh.
    let lay_out = |win: &mut Window, cx: &mut App, widths: &[f32]| {
        let calls: Log = log();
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
        let clear = |win: &mut Window| win.layout_engine.as_mut().expect("engine").clear();
        clear(win);
        lay_out(win, cx, &[60., 30.]);
        clear(win);
        let reused = lay_out(win, cx, &[60.]);
        clear(win);
        clear(win);
        (reused, lay_out(win, cx, &[60.]))
    });
    assert_eq!(reused, fresh_res);
}

#[test]
fn cached_style_preserves_hover_and_active_precedence_and_invalidates_on_mutation() {
    let (base, hover, active) = (hsla(0.1, 0.6, 0.4, 1.), hsla(0.4, 0.6, 0.5, 1.), hsla(0.8, 0.7, 0.5, 1.));
    let mut w = Win::open_1x(200., 100., move |_, _| {
        div()
            .id("btn")
            .size(px(80.))
            .bg(base)
            .hover(move |s| s.bg(hover))
            .active(move |s| s.bg(active))
            .into_any_element()
    });
    assert_eq!(w.quads(base).len(), 1);
    w.move_and_frame(20., 20.);
    assert_eq!(w.quads(hover).len(), 1);
    w.down(20., 20.);
    w.frame();
    assert_eq!(w.quads(active).len(), 1);

    let mut el = div().bg(base);
    el.interactivity.cached_style = Some(0);
    let _ = el.style();
    assert!(el.interactivity.cached_style.is_none());
}
