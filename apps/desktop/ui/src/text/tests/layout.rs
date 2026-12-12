//! `LineLayout` queries, `shape_text` splitting / wrapping / clamping and `WrappedLineLayout` positions.

use super::{dummy_font, mock_layout, run, runs, window_text_system};
use crate::{
    FontId, GlyphId, Hsla, LineLayout, ShapedGlyph, ShapedRun, SharedString, TextRun, WrapBoundary, point, px,
};
use unicode_segmentation::UnicodeSegmentation;

const W: f32 = 9.6;

#[track_caller]
fn assert_near(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-3, "{a} != {b}");
}

fn wrap_starts(l: &crate::WrappedLineLayout) -> Vec<usize> {
    l.wrap_boundaries().iter().map(|b| l.unwrapped_layout.runs[b.run_ix].glyphs[b.glyph_ix].index).collect()
}

fn dec_lens(lines: &[crate::WrappedLine]) -> Vec<Vec<u32>> {
    lines.iter().map(|l| l.decoration_runs().iter().map(|r| r.len).collect()).collect()
}

#[test]
fn index_x_force_width_wrapping_and_clamping() {
    let window = window_text_system();
    let text = "héllo · wörld";
    let line = window.shape_line(text.into(), px(16.), &runs(&[text.len()]), None);
    assert_eq!(line.len(), text.len());
    assert_near(line.width.0, W * text.chars().count() as f32);

    let last = text.char_indices().last().unwrap().0;
    for (n, (ix, _)) in text.char_indices().enumerate() {
        let x = line.x_for_index(ix);
        assert_near(x.0, W * n as f32);
        assert_eq!(
            (line.index_for_x(x), line.index_for_x(x + px(W - 0.1)), line.closest_index_for_x(x)),
            (Some(ix), Some(ix), ix)
        );
        if ix != last {
            assert_eq!(line.closest_index_for_x(x + px(W * 0.4)), ix);
        }
    }
    assert_eq!(
        (
            line.x_for_index(text.len()),
            line.index_for_x(line.width),
            line.closest_index_for_x(line.width + px(5.))
        ),
        (line.width, None, text.len())
    );
    assert_eq!(
        (
            line.closest_index_for_x(line.x_for_index(last) + px(W * 0.4)),
            line.closest_index_for_x(line.x_for_index(last) + px(W * 0.6))
        ),
        (text.len(), text.len())
    );

    let one = window.shape_line("x".into(), px(16.), &runs(&[1]), None);
    assert_eq!((one.closest_index_for_x(px(4.)), one.closest_index_for_x(px(6.))), (0, 1));

    let snapped = window.layout_line("abcd", px(16.), &runs(&[4]), Some(px(12.)));
    assert_eq!(
        snapped.runs[0].glyphs.iter().map(|g| g.position.x.0).collect::<Vec<_>>(),
        [0., 12., 24., 36.]
    );
    let near_grid = window.layout_line("abcd", px(16.), &runs(&[4]), Some(px(10.)));
    near_grid.runs[0]
        .glyphs
        .iter()
        .zip([0., 9.6, 19.2, 30.])
        .for_each(|(g, want)| assert_near(g.position.x.0, want));

    // Wrapping across font runs + wrapped positions + line_clamp + newline splitting.
    let normal = |len| run(len, Hsla::default());
    let bold = |len| TextRun { font: dummy_font().bold(), ..normal(len) };
    let text = "aa bbb cccc ddddd eeee";
    let lines = window
        .shape_text(
            text.into(),
            px(16.),
            &[normal(4), bold(5), normal(6), bold(1), normal(7)],
            Some(px(72.)),
            None,
        )
        .unwrap();
    let layout = &lines[0].layout;
    assert_eq!((lines.len(), wrap_starts(layout)), (1, vec![7, 12, 18]));
    assert_eq!(
        layout.wrap_boundaries(),
        [
            WrapBoundary { run_ix: 1, glyph_ix: 3 },
            WrapBoundary { run_ix: 2, glyph_ix: 3 },
            WrapBoundary { run_ix: 4, glyph_ix: 2 }
        ]
    );
    let lh = px(20.);
    let (at7, at8) = (layout.position_for_index(7, lh).unwrap(), layout.position_for_index(8, lh).unwrap());
    assert!(layout.size(lh) == crate::size(px(72.), px(80.)) && at7.y == px(0.) && at8.y == px(20.));
    assert_near(at7.x.0, 7. * W);
    assert_near(at8.x.0, W);
    assert_eq!(layout.index_for_position(point(px(W + 1.), px(25.)), lh), Ok(8));
    assert_eq!(layout.closest_index_for_position(point(px(W * 1.6), px(25.)), lh), Ok(9));
    assert_eq!(
        (
            layout.index_for_position(point(px(500.), px(5.)), lh),
            layout.index_for_position(point(px(5.), px(500.)), lh)
        ),
        (Err(7), Err(0))
    );
    assert_eq!(
        window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), Some(2)).unwrap()[0]
            .wrap_boundaries()
            .len(),
        1
    );
    assert!(
        window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), Some(1)).unwrap()[0]
            .wrap_boundaries()
            .is_empty()
    );

    let red = crate::red();
    let split = window
        .shape_text(
            SharedString::from("ab\ncd\n\nef"),
            px(16.),
            &[run(4, Hsla::default()), run(5, red)],
            None,
            None,
        )
        .unwrap();
    assert_eq!(split.iter().map(|l| l.text.as_ref()).collect::<Vec<_>>(), ["ab", "cd", "", "ef"]);
    assert_eq!(dec_lens(&split), [vec![2], vec![1, 1], vec![], vec![2]]);
    assert_eq!((split[3].decoration_runs()[0].color, split[2].width()), (red, px(0.)));

    // shape_text_with_style parity + zero-length runs.
    let style = crate::TextStyle {
        font_family: "Dummy".into(),
        color: red,
        background_color: Some(crate::blue()),
        ..Default::default()
    };
    #[rustfmt::skip]
    let parity_cases = [
        ("", None, None), ("\n\n", None, None), ("ab\ncd\n\nef", None, None),
        (text, Some(px(72.)), None), (text, Some(px(72.)), Some(1)), (text, Some(px(72.)), Some(0)), (text, Some(px(72.)), Some(2)),
        ("line1\nline2\nline3", Some(px(200.)), Some(1)), ("aa bb cc dd\nee ff", Some(px(60.)), Some(2)),
    ];
    for (s, wrap_w, clamp) in parity_cases {
        let exp = window.shape_text(s.into(), px(16.), &[style.to_run(s.len())], wrap_w, clamp).unwrap();
        let act = window.shape_text_with_style(s.into(), px(16.), &style, wrap_w, clamp).unwrap();
        assert_eq!(act.len(), exp.len());
        for (a, e) in act.iter().zip(&exp) {
            let decs = |l: &crate::WrappedLine| {
                l.decoration_runs()
                    .iter()
                    .map(|d| (d.len, d.color, d.background_color, d.underline, d.strikethrough))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                (&a.text, a.wrap_boundaries(), a.width(), decs(a)),
                (&e.text, e.wrap_boundaries(), e.width(), decs(e))
            );
        }
        if let Some(max) = clamp {
            assert!(act.iter().map(|l| l.wrap_boundaries().len() + 1).sum::<usize>() <= max);
        }
    }
    let m1 = window
        .shape_text_with_style("line1\nline2\nline3".into(), px(16.), &style, Some(px(200.)), Some(1))
        .unwrap();
    let m2 = window
        .shape_text_with_style("aa bb cc dd\nee ff".into(), px(16.), &style, Some(px(60.)), Some(2))
        .unwrap();
    assert!(
        m1.len() == 1
            && m1[0].text.as_ref() == "line1"
            && m2.len() == 1
            && m2[0].wrap_boundaries().len() == 1
    );
    let zeros = [run(0, Hsla::default()), run(4, Hsla::default()), run(0, red), run(5, red)];
    assert_eq!(
        dec_lens(&window.shape_text("ab\ncd\n\nef".into(), px(16.), &zeros, None, None).unwrap()),
        [vec![2], vec![1, 1], vec![], vec![2]]
    );
}

#[test]
fn grapheme_safe_wrapping_and_rtl_queries() {
    let window = window_text_system();
    let text = "aa cafe\u{0301}s";
    assert_eq!(
        wrap_starts(
            &window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), None).unwrap()[0]
                .layout
        ),
        [3]
    );

    for sample in ["aaaae\u{0301}bbbb", "aa o\u{0302}\u{0323}bb", "e\u{0301}ab", "aa 😀\u{FE0F}bb"] {
        let starts: Vec<usize> = sample.grapheme_indices(true).map(|(i, _)| i).collect();
        for width in [10., 20., 35., 48., 50., 55., 60.] {
            let layout = &window
                .shape_text(sample.into(), px(16.), &runs(&[sample.len()]), Some(px(width)), None)
                .unwrap()[0]
                .layout;
            assert!(wrap_starts(layout).iter().all(|ix| starts.contains(ix)));
        }
    }

    let g = |id, x, ix| (id, x, ix, false);
    let ct = "aaae\u{0301}b";
    let same_idx = mock_layout(
        50.,
        12.,
        4.,
        ct.len(),
        &[(0, &[g(1, 0., 0), g(1, 10., 1), g(1, 20., 2), g(2, 30., 3), g(3, 36., 3), g(4, 40., 6)])],
    );
    assert_eq!(
        same_idx.compute_wrap_boundaries(ct, px(38.), None).as_slice(),
        &[WrapBoundary { run_ix: 0, glyph_ix: 3 }]
    );
    assert_eq!(
        same_idx.compute_wrap_boundaries(ct, px(25.), Some(2)).as_slice(),
        &[WrapBoundary { run_ix: 0, glyph_ix: 2 }]
    );

    let split_run = mock_layout(
        56.,
        12.,
        4.,
        ct.len(),
        &[(0, &[g(1, 0., 0), g(1, 10., 1), g(1, 20., 2), g(2, 30., 3)]), (1, &[g(3, 40., 4), g(4, 48., 6)])],
    );
    assert_eq!(
        split_run.compute_wrap_boundaries(ct, px(44.), None).as_slice(),
        &[WrapBoundary { run_ix: 0, glyph_ix: 3 }]
    );

    let ot = "aae\u{0301}b";
    let offset = mock_layout(
        36.,
        12.,
        4.,
        ot.len(),
        &[(0, &[g(1, 0., 0), g(1, 10., 1), g(2, 20., 2), g(3, 31., 3), g(4, 28., 5)])],
    );
    assert_eq!(
        offset.compute_wrap_boundaries(ot, px(30.), None).as_slice(),
        &[WrapBoundary { run_ix: 0, glyph_ix: 4 }]
    );

    let rtl_text = format!("prefix {}", "א\u{05B8}".repeat(200));
    let mut x = 0.0f32;
    let rtl_glyphs: Vec<_> = rtl_text
        .char_indices()
        .rev()
        .map(|(i, ch)| {
            let g = ShapedGlyph {
                id: GlyphId(ch as u32),
                position: point(px(x), px(0.)),
                index: i,
                is_emoji: false,
            };
            x += 8.;
            g
        })
        .collect();
    let rtl_layout = LineLayout {
        font_size: px(16.),
        width: px(x),
        ascent: px(12.),
        descent: px(4.),
        len: rtl_text.len(),
        runs: vec![ShapedRun { font_id: FontId(0), glyphs: rtl_glyphs }],
    };
    let rtl_starts: Vec<usize> = rtl_text.grapheme_indices(true).map(|(i, _)| i).collect();
    let rtl_bounds = rtl_layout.compute_wrap_boundaries(&rtl_text, px(80.), None);
    let cluster_of = |ix: usize| rtl_starts[rtl_starts.partition_point(|&s| s <= ix).saturating_sub(1)];
    assert!(!rtl_bounds.is_empty());
    for b in &rtl_bounds {
        if b.glyph_ix > 0 {
            let gs = &rtl_layout.runs[b.run_ix].glyphs;
            assert_ne!(cluster_of(gs[b.glyph_ix].index), cluster_of(gs[b.glyph_ix - 1].index));
        }
    }

    let layout = mock_layout(30., 12., 4., 6, &[(1, &[g(3, 0., 4), g(2, 10., 2)]), (2, &[g(1, 20., 0)])]);
    for (ix, wx) in [(0, 30.), (1, 20.), (2, 20.), (4, 10.), (6, 0.)] {
        assert_eq!(layout.x_for_index(ix), px(wx));
    }
    for (ix, wf) in [(0, Some(FontId(2))), (2, Some(FontId(1))), (4, Some(FontId(1))), (6, None)] {
        assert_eq!(layout.font_id_for_index(ix), wf);
    }
}
