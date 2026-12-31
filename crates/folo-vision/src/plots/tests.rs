//! Unit tests of the drawing primitives, the axes and what each plot shows. `tests/detect/plots.rs` covers whole
//! evaluations and the files.

use folo_api::Loss;
use folo_data::{BBox, Image};
use folo_test_support::TestDir;

use super::axes::{Axis, grouped, short_count, value};
use super::canvas::{Align, Canvas, Rect, Stroke, TextStyle};
use super::font::Font;
use super::palette::{INK, SURFACE, class_color, heat, ink_on, luminance};
use super::*;
use crate::boxes::Xyxy;
use crate::metrics::Evaluator;

const BLACK: Rgb = [0; 3];
const WHITE: Rgb = [255; 3];

/// Positions of the pixels that differ from white, with their red value.
fn drawn(img: &Image) -> Vec<(u32, u32, u8)> {
    let at = |i: usize| (i as u32 % img.width, i as u32 / img.width);
    let pixels = img.data.as_chunks::<3>().0.iter().enumerate().filter(|(_, p)| **p != WHITE);
    pixels.map(|(i, p)| (at(i).0, at(i).1, p[0])).collect()
}

fn lines(size: u32, clip: Rect, points: &[(f32, f32)], stroke: Stroke) -> Image {
    let mut c = Canvas::new(size, size, WHITE);
    c.polylines(clip, &[points], stroke);
    c.into_image()
}

#[test]
fn fonts_have_every_ascii_glyph() {
    for font in [Font::Small, Font::Regular] {
        let glyphs: Vec<_> = (' '..='~').map(|c| font.glyph(c)).collect();
        for (i, (width, rows)) in glyphs.iter().enumerate() {
            let c = char::from(b' ' + i as u8);
            assert_eq!(rows.iter().all(|r| *r == 0), c == ' ', "{font:?} {c:?} is blank");
            let used = rows.iter().fold(0, |all, r| all | r);
            assert!(
                (1..=7).contains(width) && used.trailing_zeros() >= 8 - u32::from(*width),
                "{font:?} {c:?}"
            );
            assert_eq!(rows.len() as i32, font.line_height());
            assert_eq!(
                glyphs.iter().position(|g| g == &glyphs[i]),
                Some(i),
                "{font:?} {c:?} repeats a glyph"
            );
        }
        assert!(('0'..='9').all(|d| font.glyph(d).0 == font.glyph('0').0), "{font:?} digits differ in width");
        // Accents fold to the letter, line breaks to a space, and other scripts to a box.
        assert_eq!(
            [font.glyph('é'), font.glyph('Ñ'), font.glyph('\n')],
            ['e', 'N', ' '].map(|c| font.glyph(c))
        );
        assert_eq!(font.glyph('犬'), font.glyph('\u{fffd}'));
    }
}

#[test]
fn text_is_cut_to_fit() {
    let font = Font::Regular;
    assert_eq!(font.width("", true), 0);
    assert_eq!(font.fit("person", false, font.width("person", false)), "person");
    for room in 0..font.width("traffic light", true) {
        let cut = font.fit("traffic light", true, room);
        assert!(cut.ends_with('\u{2026}'), "{cut}");
        assert!(font.width(&cut, true) <= room.max(font.width("\u{2026}", true)), "{cut} in {room}");
    }
    // The cut falls between characters, not inside one.
    assert!(font.fit("ééééééééé", false, 30).starts_with("éé"));
}

#[test]
fn upright_text_is_the_same_text_turned() {
    let style = TextStyle::new(Font::Regular, BLACK).bold();
    let (mut flat, mut up) = (Canvas::new(60, 60, WHITE), Canvas::new(60, 60, WHITE));
    let width = flat.text(10, 20, "Fg5", style);
    assert_eq!(width, Font::Regular.width("Fg5", true));
    up.text_up(20, 50, "Fg5", style);
    let mut turned: Vec<_> = drawn(&flat.into_image()).iter().map(|&(x, y, v)| (y, 59 - x, v)).collect();
    turned.sort_by_key(|p| (p.1, p.0));
    assert_eq!(drawn(&up.into_image()), turned);

    let columns = |align: Align| {
        let mut c = Canvas::new(80, 20, WHITE);
        c.text(40, 4, "HH", TextStyle::new(Font::Regular, BLACK).align(align));
        let xs: Vec<u32> = drawn(&c.into_image()).iter().map(|p| p.0).collect();
        (*xs.iter().min().unwrap(), *xs.iter().max().unwrap())
    };
    let [start, middle, end] = [Align::Start, Align::Middle, Align::End].map(columns);
    assert_eq!((start.0, end.1), (40, 39));
    assert!(middle.0.abs_diff(80 - middle.1 - 1) <= 1, "{middle:?}");
}

#[test]
fn lines_cover_their_width_and_nothing_else() {
    let all = Rect::new(0, 0, 20, 20);
    let solid = Stroke::solid(BLACK, 2.0);
    // Two pixels wide on a pixel edge: exactly two full rows, and round ends.
    let img = lines(20, all, &[(4.0, 10.0), (16.0, 10.0)], solid);
    for x in 5..15 {
        let column: Vec<u8> = (8..12).map(|y| img.pixel(x, y)[0]).collect();
        assert_eq!(column, [255, 0, 0, 255], "column {x}");
    }
    assert!(drawn(&img).iter().all(|p| (3..17).contains(&p.0) && (9..11).contains(&p.1)));

    // Every direction has the same total ink per length, so steep and flat lines look alike.
    let ink = |to: (f32, f32)| {
        let img = lines(60, Rect::new(0, 0, 60, 60), &[(30.0, 30.0), to], solid);
        drawn(&img).iter().map(|p| f64::from(255 - p.2) / 255.0).sum::<f64>()
    };
    let flat = ink((50.0, 30.0));
    for degrees in (0..360).step_by(15) {
        let (sin, cos) = (degrees as f32).to_radians().sin_cos();
        let total = ink((30.0 + 20.0 * cos, 30.0 + 20.0 * sin));
        assert!((total - flat).abs() < 0.06 * flat, "{degrees} degrees: {total} against {flat}");
    }

    // The ink also follows the width below one pixel.
    let thin = |width: f32| {
        let img =
            lines(60, Rect::new(0, 0, 60, 60), &[(20.0, 30.3), (40.0, 30.3)], Stroke::solid(BLACK, width));
        drawn(&img).iter().map(|p| f64::from(255 - p.2) / 255.0).sum::<f64>()
    };
    assert!((20.0..21.5).contains(&thin(1.0)), "{}", thin(1.0));
    for width in [0.75, 0.5, 0.25, 0.1] {
        let share = thin(width) / thin(1.0);
        assert!((share - f64::from(width)).abs() < 0.02, "width {width}: {share}");
    }

    // Clipped at the rectangle, whatever the coordinates.
    let clip = Rect::new(5, 5, 12, 15);
    let far = [(-1e30, -1e30), (1e30, 1e30), (6.0, f32::MAX), (8.0, -50.0), (8.0, 50.0)];
    for stroke in [solid, Stroke::dashed(BLACK, 2.0, 5.0, 3.0)] {
        let img = lines(20, clip, &far, stroke);
        let inside = |p: &(u32, u32, u8)| (5..12).contains(&p.0) && (5..15).contains(&p.1);
        assert!(!drawn(&img).is_empty() && drawn(&img).iter().all(inside));
    }
    assert!(drawn(&lines(20, Rect::new(30, 30, 40, 40), &far, solid)).is_empty());
}

/// The largest difference between two images of the same size.
fn difference(a: &Image, b: &Image) -> u8 {
    a.data.iter().zip(&b.data).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

#[test]
fn far_ends_do_not_change_what_is_visible() {
    let all = Rect::new(0, 0, 20, 20);
    let solid = Stroke::solid(BLACK, 2.0);
    // Through the top left corner in several directions. Scaled by a power of two, the ends stay on the same line.
    for (dx, dy) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0), (1.0, 0.5), (-0.25, 1.0)] {
        let line = |size: f32| lines(20, all, &[(-dx * size, -dy * size), (dx * size, dy * size)], solid);
        let near = line(64.0);
        let count = drawn(&near).len();
        // At most five pixels a row, some of them faint. Falling lines only touch the corner.
        assert!((if dx * dy < 0.0 { 1 } else { 20 }..=100).contains(&count), "({dx}, {dy}): {count}");
        for power in [10, 24, 27, 34, 64, 100, 126] {
            assert!(difference(&line(2f32.powi(power)), &near) <= 1, "({dx}, {dy}) to 2^{power}");
        }
    }
    // One end near and the other far, not through the origin.
    for stroke in [solid, Stroke::dashed(BLACK, 1.0, 4.0, 4.0), Stroke::dashed(BLACK, 2.0, 5.0, 3.0)] {
        let near = lines(20, all, &[(0.0, 4.5), (64.0, 4.5)], stroke);
        assert!(!drawn(&near).is_empty());
        for x in [1_000_001.0, 1e10, 1e30, f32::MAX] {
            assert!(difference(&lines(20, all, &[(0.0, 4.5), (x, 4.5)], stroke), &near) <= 1, "to {x}");
        }
    }
    // The pattern counts the part before the canvas: 2^20 is a whole number of periods of 8.
    let dash = Stroke::dashed(BLACK, 1.0, 4.0, 4.0);
    let from = |x: f32| lines(20, all, &[(x, 4.5), (64.0, 4.5)], dash);
    assert!(difference(&from(-(2f32.powi(20))), &from(-64.0)) <= 1);
    assert_ne!(from(-(2f32.powi(20))), from(-60.0));
}

#[test]
fn any_dash_pattern_ends() {
    let all = Rect::new(0, 0, 32, 10);
    for (width, on, off) in [
        (0.005, 0.015, 0.005),
        (1e-3, 0.01, 0.01),
        (1.0, f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        (1.0, f32::MAX, f32::MAX),
        (1.0, f32::INFINITY, 1.0),
        (1.0, 1.0, f32::INFINITY),
        (f32::MAX, 1.0, 1.0),
    ] {
        for x in [32.0, 3e5, 1e6, 1e20, f32::MAX] {
            let img =
                lines(32, all, &[(0.0, 4.5), (x, 4.5), (0.0, 4.5)], Stroke::dashed(BLACK, width, on, off));
            // The thinnest line is too faint to show.
            assert!(width < 0.005 || !drawn(&img).is_empty(), "width {width}, dashes {on} and {off}, to {x}");
        }
    }
}

#[test]
fn dashes_without_a_positive_length_are_a_solid_line() {
    let line = |stroke| lines(32, Rect::new(0, 0, 32, 32), &[(0.0, 4.5), (3e5, 4.5)], stroke);
    let solid = line(Stroke::solid(BLACK, 1.0));
    for (on, off) in [(4.0, -10.0), (4.0, 0.0), (-4.0, 2.0), (0.0, 2.0), (4.0, f32::NAN), (f32::NAN, 4.0)] {
        assert_eq!(line(Stroke::dashed(BLACK, 1.0, on, off)), solid, "dashes {on} and {off}");
    }
}

#[test]
fn nothing_is_drawn_without_a_size() {
    let mut c = Canvas::new(20, 20, WHITE);
    for v in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        c.line(c.bounds(), (2.0, 2.0), (18.0, 9.0), Stroke::solid(BLACK, v));
        c.line(c.bounds(), (2.0, 2.0), (18.0, 9.0), Stroke::dashed(BLACK, v, 2.0, 2.0));
        c.disc((9.0, 9.0), v, BLACK);
    }
    for r in [Rect::new(5, 10, 10, 5), Rect::new(10, 5, 5, 10), Rect::new(5, 5, 5, 9)] {
        c.stroke_rect(r, 2, BLACK, 1.0);
    }
    c.stroke_rect(Rect::new(2, 2, 9, 9), 0, BLACK, 1.0);
    c.stroke_rect(Rect::new(2, 2, 9, 9), -3, BLACK, 1.0);
    assert!(drawn(&c.into_image()).is_empty());
}

#[test]
fn far_rectangles_and_texts_are_cut_off() {
    let (min, max) = (i32::MIN, i32::MAX);
    let columns = |r: Rect| {
        let mut c = Canvas::new(32, 10, WHITE);
        c.stroke_rect(r, 1, BLACK, 1.0);
        let on = drawn(&c.into_image());
        (on.iter().filter(|p| p.1 == 3).map(|p| p.0).collect::<Vec<_>>(), on.len())
    };
    // Only the edges on the canvas show: top, bottom and one side.
    assert_eq!(columns(Rect::new(min, 0, 20, 7)), (vec![19], 20 + 20 + 5));
    assert_eq!(columns(Rect::new(4, 0, max, 7)), (vec![4], 28 + 28 + 5));
    assert_eq!(columns(Rect::new(min, min, max, max)), (vec![], 0));
    assert_eq!((Rect::new(min, 0, max, 9).width(), Rect::new(0, max, 9, min).height()), (max, min));

    let mut c = Canvas::new(32, 10, WHITE);
    for at in [min, max] {
        for align in [Align::Start, Align::Middle, Align::End] {
            let style = TextStyle::new(Font::Regular, BLACK).align(align);
            c.text(at, 2, "far", style);
            c.text(2, at, "far", style);
            c.text_up(at, 8, "far", style);
            c.text_up(2, at, "far", style);
        }
    }
    assert!(drawn(&c.into_image()).is_empty());
}

#[test]
fn a_missing_value_leaves_a_gap() {
    let points = [(2.0, 5.5), (8.0, 5.5), (f32::NAN, 5.5), (14.0, 5.5), (18.0, 5.5), (19.0, f32::INFINITY)];
    let img = lines(20, Rect::new(0, 0, 20, 20), &points, Stroke::solid(BLACK, 1.0));
    let row: Vec<bool> = (0..20).map(|x| img.pixel(x, 5)[0] < 128).collect();
    // The round ends reach half a pixel past the points.
    assert!(row[2..8].iter().chain(&row[14..18]).all(|on| *on), "{row:?}");
    assert!(!row[9..13].iter().any(|on| *on), "{row:?}");
}

#[test]
fn dashes_continue_through_corners() {
    let dash = Stroke::dashed(BLACK, 2.0, 8.0, 4.0);
    let straight = lines(100, Rect::new(0, 0, 100, 100), &[(2.0, 50.0), (98.0, 50.0)], dash);
    let row: String = (2..98).map(|x| if straight.pixel(x, 49)[0] < 128 { '#' } else { '.' }).collect();
    let lengths: Vec<usize> = row.trim_end_matches('.').split('.').map(str::len).filter(|n| *n > 0).collect();
    assert_eq!(lengths.len(), 8, "{row}");
    assert!(lengths[1..7].iter().all(|n| n.abs_diff(8) <= 1), "{row}");
    // Extra points on the line do not restart the pattern.
    let many: Vec<_> = (0..=32).map(|i| (2.0 + 3.0 * i as f32, 50.0)).collect();
    let cut = lines(100, Rect::new(0, 0, 100, 100), &many, dash);
    let differing = drawn(&cut).len().abs_diff(drawn(&straight).len());
    assert!(differing <= 8, "{differing} pixels differ");
}

#[test]
fn borders_blend_each_pixel_once() {
    for (w, h) in [(1, 1), (2, 1), (2, 5), (3, 3), (4, 4), (9, 6)] {
        let mut c = Canvas::new(14, 14, WHITE);
        c.stroke_rect(Rect::new(2, 2, 2 + w, 2 + h), 2, BLACK, 0.5);
        let img = c.into_image();
        assert!(drawn(&img).iter().all(|p| p.2 == 127), "{w}x{h}: {:?}", drawn(&img));
        let hole = (w - 4).max(0) * (h - 4).max(0);
        assert_eq!(drawn(&img).len() as i32, w * h - hole, "{w}x{h}");
    }
}

#[test]
fn paste_clips_at_every_side() {
    let src = Image::new(4, 3, BLACK);
    for (x, y, pixels) in [
        (1, 1, 12),
        (-2, 1, 6),
        (4, 4, 4),
        (-1, -1, 6),
        (6, 0, 0),
        (0, -3, 0),
        (i32::MAX, i32::MAX, 0),
        (0, i32::MAX, 0),
    ] {
        let mut c = Canvas::new(6, 6, WHITE);
        c.paste(x, y, &src);
        assert_eq!(drawn(&c.into_image()).len(), pixels, "at {x}, {y}");
    }
}

#[test]
fn heat_gets_darker_and_text_stays_readable() {
    let shades: Vec<f32> = (0..=100).map(|i| luminance(heat(i as f32 / 100.0))).collect();
    assert!(shades.is_sorted_by(|a, b| a >= b) && shades[0] > 0.9 && shades[100] < 0.05);
    assert_eq!([heat(f32::NAN), heat(-1.0), heat(9.0)], [heat(0.0), heat(0.0), heat(1.0)]);
    for i in 0..=100 {
        let fill = heat(i as f32 / 100.0);
        let (a, b) = (luminance(fill), luminance(ink_on(fill)));
        let contrast = (a.max(b) + 0.05) / (a.min(b) + 0.05);
        assert!(contrast >= 4.5, "text on {fill:?} has contrast {contrast}");
    }
}

#[test]
fn axes_have_round_ticks() {
    let ticks = |a: Axis| a.ticks().map(|t| a.label(t)).collect::<Vec<_>>();
    assert_eq!(ticks(Axis::unit()), ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]);
    assert_eq!(ticks(Axis::around(0.61, 1.87, 4)), ["0.5", "1.0", "1.5", "2.0"]);
    assert_eq!(ticks(Axis::around(-3.0, 4.0, 4)), ["-4", "-2", "0", "2", "4"]);
    assert_eq!(ticks(Axis::whole(1, 5, 6)), ["1", "2", "3", "4", "5"]);
    assert_eq!(ticks(Axis::whole(7, 7, 6)), ["7"]);
    assert_eq!(ticks(Axis::whole(1, 300, 6)), ["50", "100", "150", "200", "250", "300"]);
    assert_eq!(ticks(Axis::share(0.973)).last().unwrap(), "1.0");
    assert_eq!(ticks(Axis::share(0.0)), ticks(Axis::unit()));
    assert_eq!(ticks(Axis::count(0)), ["0", "1"]);
    assert_eq!(ticks(Axis::count(3)), ["0", "1", "2", "3"]);
    assert_eq!(ticks(Axis::count(48_000)), ["0", "10k", "20k", "30k", "40k", "50k"]);
    // One value, or values next to nothing apart, still give an axis around them; so do extreme ones.
    let f32_max = f64::from(f32::MAX);
    for (lo, hi) in
        [(0.0, 0.0), (5.0, 5.0), (-2.0, -2.0), (0.3, 0.3 + 1e-9), (0.0, 1e-45), (-f32_max, f32_max)]
    {
        let a = Axis::around(lo, hi, 4);
        let n = ticks(a).len();
        assert!(
            a.lo <= lo && a.hi >= hi && a.lo < a.hi && (2..=9).contains(&n),
            "{lo}..{hi}: {a:?}, {n} ticks"
        );
        assert!(ticks(a).iter().all(|t| t.len() <= 8), "{:?}", ticks(a));
    }
}

#[test]
fn numbers_are_short() {
    let counts = [0, 9_999, 10_000, 12_345, 999_999, 1_000_000, 1_260_000, 48_000_000, 3_000_000_000];
    assert_eq!(counts.map(short_count), ["0", "9999", "10k", "12k", "999k", "1M", "1.2M", "48M", "3G"]);
    assert_eq!([0, 999, 1_000, 1_234_567].map(grouped), ["0", "999", "1,000", "1,234,567"]);
    assert_eq!(
        [0.0, 0.51234, 17.4, 250.0, 2e-5, 3e7].map(value),
        ["0.000", "0.512", "17.400", "250.0", "2.00e-5", "3.00e7"]
    );
}

fn epoch(epoch: u32, loss: f32, metric: f32) -> EpochRecord {
    let train_loss = Loss { box_: loss, cls: loss, dfl: loss, total: loss };
    EpochRecord { epoch, train_loss, precision: metric, recall: metric, map50: metric, map50_95: metric }
}

/// The middle of the ring in the panel at `(column, row)` of the training results.
fn ring_at(img: &Image, column: u32, row: u32) -> (u32, u32) {
    let (w, h) = (img.width / 4, img.height / 2);
    let mut found = (u32::MAX, 0, u32::MAX, 0);
    // Below the title, which is in ink too.
    for y in row * h + 40..(row + 1) * h {
        for x in column * w..(column + 1) * w {
            if img.pixel(x, y) == INK {
                found = (found.0.min(x), found.1.max(x), found.2.min(y), found.3.max(y));
            }
        }
    }
    ((found.0 + found.1) / 2, (found.2 + found.3) / 2)
}

#[test]
fn the_best_epoch_is_marked() {
    // Lowest loss at epoch 3, highest metric at epoch 5.
    let run = [(1, 4.0, 0.1), (2, 3.0, 0.2), (3, 1.0, 0.3), (4, 2.0, 0.4), (5, 2.5, 0.6), (6, 2.6, 0.5)];
    let run: Vec<EpochRecord> = run.iter().map(|&(e, l, m)| epoch(e, l, m)).collect();
    let img = plot_training_results(&run);
    let (loss, metric) = (ring_at(&img, 0, 0), ring_at(&img, 2, 1));
    // The plot spans x 64 to 400 of a panel, epochs 1 to 6.
    let x = |panel: u32, epoch: u32| panel * 420 + 64 + (epoch - 1) * 336 / 5;
    assert!(loss.0.abs_diff(x(0, 3)) <= 1, "{loss:?}");
    assert!(metric.0.abs_diff(x(2, 5)) <= 1, "{metric:?}");
    // The loss axis starts at 1.0, its lowest value, so the ring is on the bottom line.
    assert!(loss.1.abs_diff(340 - 44) <= 1, "{loss:?}");

    // Records out of order, and an epoch written again after a resume, give the same plot.
    let mut resumed = run.clone();
    resumed.swap(0, 4);
    resumed.insert(0, epoch(3, 9.0, 0.9));
    assert_eq!(plot_training_results(&resumed), img);
}

#[test]
fn training_results_take_any_values() {
    let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e-40, 0.0, -1.0, 7.0];
    let run: Vec<EpochRecord> = (0..).zip(odd).map(|(i, v)| epoch(u32::MAX - i, v, v)).collect();
    let blank = Image::new(4 * 420, 2 * 340, SURFACE);
    for n in 0..=run.len() {
        let img = plot_training_results(&run[..n]);
        assert!(img != blank && (img.width, img.height) == (blank.width, blank.height));
    }
    // A value no axis reaches stays out of the other panels. Precision is the first panel of the second row.
    let [usual, high, low] = [0.5, 7.0, -1.0].map(|precision| {
        plot_training_results(&[epoch(1, 2.0, 0.5), EpochRecord { precision, ..epoch(2, 1.0, 0.5) }])
    });
    for odd in [high, low] {
        let outside = |x: u32, y: u32| x >= 420 || y < 340;
        assert_ne!(odd, usual);
        assert!(
            (0..680).all(|y| { (0..1680).all(|x| !outside(x, y) || odd.pixel(x, y) == usual.pixel(x, y)) })
        );
    }
    // A run without validation shows its losses.
    let losses = plot_training_results(&[epoch(1, 2.0, f32::NAN), epoch(2, 1.0, f32::NAN)]);
    assert_ne!(losses, plot_training_results(&[epoch(1, f32::NAN, f32::NAN), epoch(2, f32::NAN, f32::NAN)]));
}

fn box_at(class: u32, conf: Option<f32>, bbox: [f32; 4]) -> BoxOverlay {
    BoxOverlay { bbox: Xyxy::from_array(bbox), class, conf }
}

#[test]
fn mosaics_place_boxes_on_their_image() {
    let gray = [90; 3];
    let images = vec![Image::new(480, 240, gray), Image::new(480, 480, gray), Image::new(100, 50, gray)];
    // The first box starts at the middle of its image; the second reaches far outside.
    let boxes = vec![
        vec![box_at(1, None, [240.0, 120.0, 400.0, 200.0])],
        vec![box_at(2, Some(0.5), [-900.0, 40.0, 9e9, 99.0])],
    ];
    let img = plot_batch_mosaic(&images, &boxes, &["a", "b", "c"], 16);
    // Three images make two columns and two rows of 480 pixel tiles.
    assert_eq!((img.width, img.height), (2 * 484 + 4, 2 * 484 + 4));
    // The wide image is centred in its tile: 120 pixels of background above it.
    assert_eq!([img.pixel(10, 4 + 119), img.pixel(10, 4 + 120)], [SURFACE, gray]);
    assert_eq!(img.pixel(4 + 240, 4 + 120 + 120 + 40), class_color(1));
    assert_eq!(img.pixel(4 + 320, 4 + 120 + 120 + 40), gray, "inside the box");
    // The second box covers its image from side to side and nothing of the first image or the gap.
    assert_eq!(img.pixel(488 + 200, 4 + 40), class_color(2));
    assert_eq!([img.pixel(486, 44), img.pixel(970, 44)], [SURFACE; 2]);
    // The third image is scaled up and has no boxes.
    let last: Vec<_> = (4..484).map(|x| img.pixel(x, 488 + 240)).collect();
    assert!(last.iter().all(|p| *p == gray));
}

#[test]
fn boxes_off_the_image_leave_no_trace() {
    // At the size of its tile, enlarged, and shrunk by factors that `f32` cannot hold.
    for size in [480, 100, 533, 552, 640] {
        let (images, s) = ([Image::new(size, size, [90; 3])], size as f32);
        let draw = |b: [f32; 4]| plot_batch_mosaic(&images, &[vec![box_at(0, None, b)]], &["person"], 1);
        let none = plot_batch_mosaic(&images, &[], &["person"], 1);
        // Just past each side, where the box, its outline or its tag could still reach the image.
        for (gone, seen) in [
            ([-50.0, 20.0, 0.0, 80.0], [-50.0, 20.0, 1.0, 80.0]),
            ([s, 20.0, s + 50.0, 80.0], [s - 1.0, 20.0, s + 50.0, 80.0]),
            ([20.0, -50.0, 80.0, 0.0], [20.0, -50.0, 80.0, 1.0]),
            ([20.0, s, 80.0, s + 50.0], [20.0, s - 1.0, 80.0, s + 50.0]),
        ] {
            assert!(draw(gone) == none, "{size}: {gone:?}");
            assert!(draw(seen) != none, "{size}: {seen:?}");
        }
    }
}

#[test]
fn mosaics_take_any_batch() {
    let names: [&str; 0] = [];
    let image = Image::new(32, 32, [90; 3]);
    let odd = vec![
        box_at(u32::MAX, Some(f32::NAN), [1.0, 1.0, 30.0, 30.0]),
        box_at(0, None, [f32::NAN, 0.0, 5.0, 5.0]),
        box_at(0, None, [20.0, 20.0, 10.0, 10.0]),
        box_at(0, None, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]),
    ];
    let empty = Image { width: 0, height: 5, data: vec![] };
    let short = Image { width: 8, height: 8, data: vec![0; 5] };
    let huge = Image { width: u32::MAX, height: u32::MAX, data: vec![] };
    for images in [vec![], vec![empty], vec![short, huge, image.clone()], vec![image.clone(); 20]] {
        for max_tiles in [0, 1, 16, usize::MAX] {
            let img = plot_batch_mosaic(&images, std::slice::from_ref(&odd), &names, max_tiles);
            assert!(
                img.width <= 1920
                    && img.height <= 1920
                    && img.data.len() == img.stride() * img.height as usize
            );
        }
    }
    assert_eq!(plot_batch_mosaic(&vec![image; 20], &[], &names, 16).width, 4 * 479 + 4);
}

#[test]
fn labels_take_any_boxes() {
    let good = BBox::new(1, 0.5, 0.25, 0.2, 0.1);
    let bad = [
        BBox::new(0, f32::NAN, 0.5, 0.1, 0.1),
        BBox::new(0, 0.5, 0.5, 0.0, 0.1),
        BBox::new(0, 0.5, 0.5, f32::INFINITY, 0.1),
    ];
    let names = ["a", "b"];
    let one = plot_label_correlogram(&[vec![good]], &names);
    // The only box is in the bin around (0.5, 0.25), measured from the top of the image.
    assert_eq!(one.pixel(100 + 225 + 4, 580 + 56 + 112), heat(1.0));
    assert_eq!(one.pixel(100 + 225 + 4, 580 + 56 + 337), SURFACE);
    // Broken boxes change the title and nothing else.
    let mixed = plot_label_correlogram(&[[&bad[..], &[good]].concat()], &names);
    let title = 40 * one.stride();
    assert!(mixed.data[..title] != one.data[..title] && mixed.data[title..] == one.data[title..]);

    // Class ids far past the names, sizes past the image and no boxes at all.
    let far = [BBox::new(u32::MAX, -3.0, 9.0, 4.0, 1e30), BBox::new(7, 0.5, 0.5, 1.0, 1.0)];
    let none: [Vec<BBox>; 0] = [];
    for img in [
        plot_label_correlogram(&[&far[..], &[], &bad], &names),
        plot_label_correlogram(&none, &names),
        plot_label_correlogram(&none, &names[..0]),
        plot_label_correlogram(&[(0..2000).map(|c| BBox { class: c, ..good }).collect::<Vec<_>>()], &names),
    ] {
        assert!(drawn(&img).len() > 2000);
    }
}

#[test]
fn files_are_replaced_whole() {
    let dir = TestDir::new("plots-write");
    let img = Image::new(16, 8, [200, 30, 30]);
    for name in ["a.png", "a.jpg", "b.JPEG"] {
        let path = dir.path().join(name);
        std::fs::write(&path, b"old").unwrap();
        write_plot(&path, &img).unwrap();
        let read = folo_data::read_image(&path).unwrap();
        assert_eq!((read.width, read.height), (16, 8), "{name}");
        assert!(read.pixel(8, 4)[0].abs_diff(200) < 6, "{name}");
    }
    assert_eq!(folo_data::read_image(&dir.path().join("a.png")).unwrap(), img);
    let refused = write_plot(&dir.path().join("a.gif"), &img).unwrap_err();
    assert_eq!(refused.code(), "invalid_config");
    assert_eq!(write_plot(&dir.path().join("missing/a.png"), &img).unwrap_err().code(), "io_error");
    // A folder in the way: the error leaves no temporary file.
    std::fs::create_dir(dir.path().join("c.png")).unwrap();
    assert!(write_plot(&dir.path().join("c.png"), &img).is_err());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 4);
}

#[test]
fn unnamed_classes_are_numbered() {
    let names = ["cat", " "];
    assert_eq!([0, 1, 2].map(|c| class_name(&names, c)), ["cat", "class 1", "class 2"]);
    // Names the fonts cannot show would all look the same.
    let scripts = ["piéton", "行人", "汽车", "bus 🚌"];
    assert_eq!([0, 1, 2, 3].map(|c| class_name(&scripts, c)), ["piéton", "class 1", "class 2", "class 3"]);
    let report = Evaluator::new(3).compute();
    // Too few names, and none, still give a full matrix.
    assert!(plot_confusion_matrix(&report, &names, true).width >= 640);
    assert!(plot_confusion_matrix(&report, &names[..0], false).width >= 640);
}
