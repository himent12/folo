// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system/line_wrapper.rs (tests),
// crates/gpui/src/elements/text.rs (folo_truncation_tests)
//! `LineWrapper` wrapping, truncation, run preservation, grapheme safety and pool tests.

use super::{MockPlatform, dummy_font, mono, runs, text_system};
use crate::text::line_wrapper::runs_after_truncation;
use crate::{Boundary, LineFragment, LineWrapper, SharedString, TextRun, TextSystem, px};
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation;

crate::impl_fns! {
    fn build_wrapper() -> crate::LineWrapperHandle => text_system().line_wrapper(mono(), px(16.));
    fn wrap(w: &mut LineWrapper, frags: &[LineFragment], width: f32) -> Vec<Boundary> => w.wrap_line(frags, px(width)).collect();
}

fn assert_covers(text: &str, runs: &[TextRun]) {
    let mut at = 0;
    for r in runs {
        at += r.len;
        assert!(text.is_char_boundary(at), "{text:?} at {at}");
    }
    assert_eq!(at, text.len());
}

#[test]
fn wrap_truncation_word_chars_graphemes_and_pool() {
    let mut w = build_wrapper();
    let (b, t, el) = (Boundary::new, LineFragment::text, |px_w| LineFragment::element(px(px_w), 1));
    #[rustfmt::skip]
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
        (&[t("ab cdefg")], 30., &[b(3, 0), b(6, 0)]),
        (&[t("abc def")], 30., &[b(3, 0), b(6, 0)]),
        (&[t("abc 你好世")], 30., &[b(3, 0), b(10, 0)]),
    ];
    for &(frags, width, want) in cases {
        assert_eq!(wrap(&mut w, frags, width), want);
    }

    // Truncation suffixes, run splitting, Cow borrowing, multibyte safety.
    let src = "aa bbb cccc ddddd eeee ffff gggg";
    for (suffix, want) in [
        ("", "aa bbb cccc ddddd eeee"),
        ("…", "aa bbb cccc ddddd eee…"),
        ("......", "aa bbb cccc dddd......"),
    ] {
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
        assert_eq!(
            (cut.as_ref(), cut_runs.iter().map(|r| r.len).collect::<Vec<_>>()),
            (want, want_lens.to_vec())
        );
        assert_eq!(
            runs_after_truncation(want, "…", &orig).iter().map(|r| r.len).collect::<Vec<_>>(),
            want_lens
        );
    }
    let exact = runs_after_truncation("abcd…", "…", &runs(&[4]));
    assert_covers("abcd…", &exact);
    assert_eq!(exact.iter().map(|r| r.len).collect::<Vec<_>>(), [7]);

    let orig = runs(&[3, 2]);
    assert_eq!(w.truncate_line("abcde".into(), px(200.), "…", &orig), ("abcde".into(), orig.clone()));
    let (ct, cr) = w.truncate_line_cow("abcde".into(), px(200.), "…", &orig);
    assert!(ct == "abcde" && matches!(cr, std::borrow::Cow::Borrowed(_)) && cr.as_ref() == orig.as_slice());
    let ((tt, tr), (et, er)) = (
        w.truncate_line_cow("abcde".into(), px(20.), "…", &orig),
        w.truncate_line("abcde".into(), px(20.), "…", &orig),
    );
    assert!(matches!(tr, std::borrow::Cow::Owned(_)) && tt == et && tr.as_ref() == er.as_slice());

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

    // Word-char classification.
    #[rustfmt::skip]
    let words = ["Hello123", "non-English", "var_name", "3.1415", "10^2", "1~2", "100%", "@mention", "#tag", "$var", "a=1", "Self::x", "more⋯", "ÀÁÂ", "Āā", "ƀƁ", "АБВ", "×"];
    assert!(words.iter().all(|s| s.chars().all(LineWrapper::is_word_char)));
    #[rustfmt::skip]
    let non_words = ["foo bar", "a/b", "a\\b", "a&b", "a?b", "你好", "안녕", "こん", "😀", "()[]{}<>", "·", "–", "…"];
    assert!(non_words.iter().all(|s| s.chars().any(|c| !LineWrapper::is_word_char(c))));

    // Grapheme safety across wrap, truncate, fragment boundaries, and CRLF.
    assert_eq!(wrap(&mut w, &[t("aa cafe\u{0301}s")], 72.), [b(3, 0)]);
    for sample in ["aaaae\u{0301}bbbb", "cafe\u{0301} cre\u{0300}me", "o\u{0302}\u{0323}abc", "😀\u{FE0F}xyz"]
    {
        let starts: Vec<usize> = sample.grapheme_indices(true).map(|(i, _)| i).collect();
        for width in [10., 20., 35., 48., 50., 55., 60., 72.] {
            assert!(wrap(&mut w, &[t(sample)], width).iter().all(|bd| starts.contains(&bd.ix)));
            let (cut, cut_runs) = w.truncate_line(sample.into(), px(width), "…", &runs(&[sample.len()]));
            assert_covers(&cut, &cut_runs);
            if let Some(p) = cut.strip_suffix('…') {
                assert!(p.len() == sample.len() || starts.contains(&p.len()));
            }
        }
    }
    assert_eq!(wrap(&mut w, &[t("ae"), t("\u{0301}b")], 20.), [b(1, 0), b(4, 0)]);
    assert_eq!(wrap(&mut w, &[t("a\r"), t("\nb")], 100.), wrap(&mut w, &[t("a\r\nb")], 100.));
    for width in [10., 20., 25., 30., 40.] {
        let (cut, cut_runs) = w.truncate_line("ab\r\ncd".into(), px(width), "…", &runs(&[6]));
        assert_covers(&cut, &cut_runs);
        assert!(cut.strip_suffix('…').is_none_or(|p| !p.ends_with('\r')));
    }

    // Pool width cache & font-add invalidation.
    let platform = Arc::new(MockPlatform::default());
    let ts = Arc::new(TextSystem::new(platform.clone()));
    assert_eq!(wrap(&mut ts.line_wrapper(mono(), px(16.)), &[t("ab ab ab")], 30.), [b(3, 0), b(6, 0)]);
    let shaped = platform.layout_calls();
    assert_eq!(shaped, 3);
    let _ = wrap(&mut ts.line_wrapper(mono(), px(16.)), &[t("ba ba")], 30.);
    assert_eq!(platform.layout_calls(), shaped);
    let _ = wrap(&mut ts.line_wrapper(mono(), px(12.)), &[t("a")], 30.);
    assert_eq!(platform.layout_calls(), shaped + 1);

    let trunc = |w: &mut LineWrapper| w.truncate_line("abcdefghij".into(), px(60.), "…", &runs(&[10])).0;
    let ts = Arc::new(TextSystem::new(Arc::new(MockPlatform::widening())));
    let (mut pooled, mut held) =
        (ts.line_wrapper(dummy_font(), px(10.)), ts.line_wrapper(dummy_font(), px(10.)));
    assert_eq!((trunc(&mut pooled), trunc(&mut held)), ("abcdefghij".into(), "abcdefghij".into()));
    drop(pooled);
    ts.add_fonts(Vec::new()).unwrap();
    drop(held);
    let (mut f1, mut f2) = (ts.line_wrapper(dummy_font(), px(10.)), ts.line_wrapper(dummy_font(), px(10.)));
    assert_eq!((trunc(&mut f1), trunc(&mut f2)), ("abc…".into(), "abc…".into()));
}
