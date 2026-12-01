// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system/line_wrapper.rs (tests),
// crates/gpui/src/elements/text.rs (folo_truncation_tests)
//! `LineWrapper` wrapping, truncation, run preservation, grapheme safety and pool tests.

use super::{MockPlatform, dummy_font, mono, runs, text_system};
use crate::text::line_wrapper::runs_after_truncation;
use crate::{Boundary, LineFragment, LineWrapper, SharedString, TextRun, TextSystem, px};
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation;

fn build_wrapper() -> crate::LineWrapperHandle {
    text_system().line_wrapper(mono(), px(16.))
}

fn wrap(w: &mut LineWrapper, frags: &[LineFragment], width: f32) -> Vec<Boundary> {
    w.wrap_line(frags, px(width)).collect()
}

fn assert_covers(text: &str, runs: &[TextRun]) {
    let mut at = 0;
    for r in runs {
        at += r.len;
        assert!(text.is_char_boundary(at), "run ends inside char of {text:?} at {at}");
    }
    assert_eq!(at, text.len());
}

#[test]
fn wrap_line_cases() {
    let mut w = build_wrapper();
    let b = Boundary::new;
    let t = LineFragment::text;
    let el = |px_w| LineFragment::element(px(px_w), 1);

    let cases: &[(&[LineFragment], f32, &[Boundary])] = &[
        (&[t("aa bbb cccc ddddd eeee")], 72., &[b(7, 0), b(12, 0), b(18, 0)]),
        (&[t("aaa aaaaaaaaaaaaaaaaaa")], 72., &[b(4, 0), b(11, 0), b(18, 0)]),
        (&[t("     aaaaaaa")], 72., &[b(7, 5), b(9, 5), b(11, 5)]),
        (&[t("                            ")], 72., &[b(7, 0), b(14, 0), b(21, 0)]),
        (&[t("          aaaaaaaaaaaaaa")], 72., &[b(7, 0), b(14, 3), b(18, 3), b(22, 3)]),
        (&[t("aa bbb "), t("cccc ddddd eeee")], 72., &[b(7, 0), b(12, 0), b(18, 0)]),
        (&[t("aa "), el(20.), t(" bbb "), el(30.), t(" cccc")], 72., &[b(5, 0), b(9, 0), b(11, 0)]),
        (&[el(50.), t(" aaaa bbbb cccc dddd")], 72., &[b(2, 0), b(7, 0), b(12, 0), b(17, 0)]),
        (&[t("short text "), el(100.), t(" more text")], 72., &[b(6, 0), b(11, 0), b(12, 0), b(18, 0)]),
        // Prev char reset on wrap & avoiding whitespace-only lines.
        (&[t("ab cdefg")], 30., &[b(3, 0), b(6, 0)]),
        (&[t("abc def")], 30., &[b(3, 0), b(6, 0)]),
        (&[t("abc 你好世")], 30., &[b(3, 0), b(10, 0)]),
    ];
    for &(frags, width, want) in cases {
        assert_eq!(wrap(&mut w, frags, width), want);
    }
}

#[test]
fn truncation_runs_and_cow_borrowing() {
    let mut w = build_wrapper();
    for (suffix, want) in [
        ("", "aa bbb cccc ddddd eeee"),
        ("…", "aa bbb cccc ddddd eee…"),
        ("......", "aa bbb cccc dddd......"),
    ] {
        let src = "aa bbb cccc ddddd eeee ffff gggg";
        let orig = runs(&[src.len()]);
        let (cut, cut_runs) = w.truncate_line(src.into(), px(220.), suffix, &orig);
        assert_eq!((cut.as_ref(), cut_runs[0].len, orig[0].len), (want, want.len(), src.len()));
    }

    for (want, run_lens, want_lens, width) in [
        ("abcd…", &[12][..], &[7][..], 50.),
        ("abcdef…", &[4, 4, 4], &[4, 5], 70.),
        ("abcdefgh…", &[4, 4, 4], &[4, 4, 3], 90.),
    ] {
        let orig = runs(run_lens);
        let (cut, cut_runs) = w.truncate_line("abcdefghijkl".into(), px(width), "…", &orig);
        assert_eq!(cut, want);
        assert_eq!(cut_runs.iter().map(|r| r.len).collect::<Vec<_>>(), want_lens);
        let direct = runs_after_truncation(want, "…", &orig);
        assert_eq!(direct.iter().map(|r| r.len).collect::<Vec<_>>(), want_lens);
    }

    // Exact run boundary extends the last run with the ellipsis.
    let exact = runs_after_truncation("abcd…", "…", &runs(&[4]));
    assert_covers("abcd…", &exact);
    assert_eq!(exact.iter().map(|r| r.len).collect::<Vec<_>>(), vec![7]);

    // No truncation returns copy or Cow::Borrowed; truncating returns Cow::Owned matching truncate_line.
    let orig = runs(&[3, 2]);
    assert_eq!(w.truncate_line("abcde".into(), px(200.), "…", &orig), ("abcde".into(), orig.clone()));
    let (ct, cr) = w.truncate_line_cow("abcde".into(), px(200.), "…", &orig);
    assert!(ct == "abcde" && matches!(cr, std::borrow::Cow::Borrowed(_)) && cr.as_ref() == orig.as_slice());
    let (tt, tr) = w.truncate_line_cow("abcde".into(), px(20.), "…", &orig);
    let (et, er) = w.truncate_line("abcde".into(), px(20.), "…", &orig);
    assert!(matches!(tr, std::borrow::Cow::Owned(_)) && tt == et && tr.as_ref() == er.as_slice());

    // Multibyte text: narrow truncation never corrupts caller runs.
    for text in [
        "best F1 · conf 0.412 · val",
        "1024 × 640 · simulated",
        "café crème · résumé",
        "epochs 91–100 · last…",
        "漢字のラベル · 数据集",
    ] {
        let text = SharedString::from(text);
        let split = text.char_indices().nth(5).map_or(text.len(), |(i, _)| i);
        for orig in [runs(&[text.len()]), runs(&[split, text.len() - split])] {
            for width in [40., 80., 120., 200.] {
                let (cut, cut_runs) = w.truncate_line(text.clone(), px(width), "…", &orig);
                assert_covers(&cut, &cut_runs);
                assert_covers(&text, &orig);
            }
        }
    }
}

#[test]
fn is_word_char_classification() {
    for word in [
        "Hello123",
        "non-English",
        "var_name",
        "123456",
        "3.1415",
        "10^2",
        "1~2",
        "100%",
        "@mention",
        "#hashtag",
        "$variable",
        "a=1",
        "Self::is_word_char",
        "more⋯",
        "github.com",
        "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ",
        "ĀāĂăĄąĆćĈĉĊċČčĎď",
        "ƀƁƂƃƄƅƆƇƈƉƊƋƌƍƎƏ",
        "АБВГДЕЖЗИЙКЛМНОП",
        "×",
    ] {
        assert!(word.chars().all(LineWrapper::is_word_char), "expected word chars in {word:?}");
    }
    for non_word in [
        "foo bar",
        "zed-industries/zed",
        "zed-industries\\zed",
        "a=1&b=2",
        "foo?b=2",
        "你好",
        "안녕하세요",
        "こんにちは",
        "😀😁😂",
        "()[]{}<>",
        "·",
        "–",
        "…",
    ] {
        assert!(non_word.chars().any(|c| !LineWrapper::is_word_char(c)), "expected non-word in {non_word:?}");
    }
}

#[test]
fn wrapper_pool_caches_widths_and_invalidates_on_add_fonts() {
    let platform = Arc::new(MockPlatform::default());
    let ts = Arc::new(TextSystem::new(platform.clone()));
    {
        let mut w = ts.line_wrapper(mono(), px(16.));
        assert_eq!(
            wrap(&mut w, &[LineFragment::text("ab ab ab")], 30.),
            [Boundary::new(3, 0), Boundary::new(6, 0)]
        );
    }
    let shaped = platform.layout_calls();
    assert_eq!(shaped, 3);
    let _ = wrap(&mut ts.line_wrapper(mono(), px(16.)), &[LineFragment::text("ba ba")], 30.);
    assert_eq!(platform.layout_calls(), shaped);
    let _ = wrap(&mut ts.line_wrapper(mono(), px(12.)), &[LineFragment::text("a")], 30.);
    assert_eq!(platform.layout_calls(), shaped + 1);

    let make_ts = |added: bool| {
        let ts = Arc::new(TextSystem::new(Arc::new(MockPlatform::widening())));
        if added {
            ts.add_fonts(Vec::new()).unwrap();
        }
        ts
    };
    let trunc = |w: &mut LineWrapper| w.truncate_line("abcdefghij".into(), px(60.), "…", &runs(&[10])).0;
    let want = trunc(&mut make_ts(true).line_wrapper(dummy_font(), px(10.)));
    assert_eq!(want, "abc…");

    let ts = make_ts(false);
    let (mut pooled, mut held) =
        (ts.line_wrapper(dummy_font(), px(10.)), ts.line_wrapper(dummy_font(), px(10.)));
    assert_eq!((trunc(&mut pooled), trunc(&mut held)), ("abcdefghij".into(), "abcdefghij".into()));
    drop(pooled);
    ts.add_fonts(Vec::new()).unwrap();
    drop(held);
    let (mut first, mut second) =
        (ts.line_wrapper(dummy_font(), px(10.)), ts.line_wrapper(dummy_font(), px(10.)));
    assert_eq!((trunc(&mut first), trunc(&mut second)), (want.clone(), want));
}

#[test]
fn wrap_and_truncate_never_split_grapheme_clusters() {
    let mut w = build_wrapper();
    assert_eq!(wrap(&mut w, &[LineFragment::text("aa cafe\u{0301}s")], 72.), [Boundary::new(3, 0)]);

    for sample in ["aaaae\u{0301}bbbb", "cafe\u{0301} cre\u{0300}me", "o\u{0302}\u{0323}abc", "😀\u{FE0F}xyz"]
    {
        let starts: Vec<usize> = sample.grapheme_indices(true).map(|(i, _)| i).collect();
        for width in [10., 20., 35., 48., 50., 55., 60., 72.] {
            for b in wrap(&mut w, &[LineFragment::text(sample)], width) {
                assert!(starts.contains(&b.ix), "wrap split grapheme in {sample:?} at {width}: {}", b.ix);
            }
            let (cut, cut_runs) = w.truncate_line(sample.into(), px(width), "…", &runs(&[sample.len()]));
            assert_covers(&cut, &cut_runs);
            if let Some(prefix) = cut.strip_suffix('…') {
                assert!(prefix.len() == sample.len() || starts.contains(&prefix.len()));
            }
        }
    }

    assert_eq!(
        wrap(&mut w, &[LineFragment::text("ae"), LineFragment::text("\u{0301}b")], 20.),
        [Boundary::new(1, 0), Boundary::new(4, 0)]
    );
    assert_eq!(
        wrap(&mut w, &[LineFragment::text("a\r"), LineFragment::text("\nb")], 100.),
        wrap(&mut w, &[LineFragment::text("a\r\nb")], 100.)
    );
    let crlf = "ab\r\ncd";
    for width in [10., 20., 25., 30., 40.] {
        let (cut, cut_runs) = w.truncate_line(crlf.into(), px(width), "…", &runs(&[crlf.len()]));
        assert_covers(&cut, &cut_runs);
        if let Some(prefix) = cut.strip_suffix('…') {
            assert!(!prefix.ends_with('\r'));
        }
    }
}
