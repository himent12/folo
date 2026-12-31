//! Contact sheets for the tasks other than plain boxes: masks, skeletons, rotated boxes and image classes.

use folo_data::Image;
use folo_data::dataset::obb::{ObbBox, ObbTarget, quad_intersection_area};
use folo_data::dataset::pose::{STICK_LIMBS, Visibility};
use folo_data::dataset::seg::BitMask;

use super::canvas::{Align, Canvas, Rect, Stroke, TextStyle};
use super::class_name;
use super::font::Font;
use super::mosaic::{BoxOverlay, MIN_TAGGED, TILE, Tile, entry, fit, near, sheet};
use super::palette::{CHIP_TEXT, CONTEXT, DANGER, GRID, INK, INK_SOFT, SKY, SUCCESS, SURFACE, class_color};
use crate::classify::ClassificationResult;
use crate::obb::ObbDetection;
use crate::pose::{PoseDetection, PoseTruth};
use crate::segment::{SegDetection, SegTruth};

/// Share of the class colour in the pixels inside a mask.
const MASK_ALPHA: f32 = 0.45;
/// Predicted keypoints that are less likely to be there are not drawn.
const DRAWN_SCORE: f32 = 0.5;

/// The bones between COCO's 17 keypoints of a person.
const COCO_LIMBS: [[usize; 2]; 19] = [
    [15, 13],
    [13, 11],
    [16, 14],
    [14, 12],
    [11, 12],
    [5, 11],
    [6, 12],
    [5, 6],
    [5, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [1, 2],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
];

/// The sides of a tile of [`draw_classify_grid`], room for a class name and a percentage.
const CLASSIFY_TILE: [u32; 2] = [96, 240];
/// Height of the predicted class and the verdict under an image, and of each class with its bar.
const HEAD: u32 = 36;
const ROW: u32 = 17;

/// An object of [`draw_segment_mosaic`]: a labelled one, or a prediction.
#[derive(Clone, Copy, Debug)]
pub struct SegmentOverlay<'a> {
    /// Its box, class and confidence.
    pub object: BoxOverlay,
    /// Its pixels. The mask covers the whole image, at any resolution.
    pub mask: &'a BitMask,
}

impl<'a> From<&'a SegDetection> for SegmentOverlay<'a> {
    fn from(d: &'a SegDetection) -> Self {
        SegmentOverlay { object: (&d.detection).into(), mask: &d.mask }
    }
}

impl<'a> From<&'a SegTruth> for SegmentOverlay<'a> {
    fn from(t: &'a SegTruth) -> Self {
        SegmentOverlay { object: BoxOverlay { bbox: t.bbox, class: t.class, conf: None }, mask: &t.mask }
    }
}

/// The first `max_tiles` images in a grid as square as possible, with the masks of their objects as see-through
/// colour, and boxes and class names on top. `objects[i]` belongs to `images[i]`, the most confident first, and an
/// image without an entry is drawn alone.
pub fn draw_segment_mosaic<S: AsRef<str> + Sync>(
    images: &[Image],
    objects: &[Vec<SegmentOverlay<'_>>],
    class_names: &[S],
    max_tiles: usize,
) -> Image {
    sheet(images.len().min(max_tiles), TILE, 0, |i, side| {
        let (mut tile, objects) = (Tile::new(&images[i], side)?, entry(objects, i));
        // All masks first, so none hides a class name. The most confident object is on top.
        for o in objects.iter().rev() {
            tile.canvas.tint(o.mask, class_color(o.object.class), MASK_ALPHA);
        }
        for o in objects.iter().rev() {
            tile.draw_box(&o.object, class_names);
        }
        Some(tile.canvas.into_image())
    })
}

/// A keypoint of a [`PoseOverlay`], in pixels of its image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeypointOverlay {
    /// Horizontal position.
    pub x: f32,
    /// Vertical position.
    pub y: f32,
    /// Labelled as covered by something. It is drawn as a ring.
    pub hidden: bool,
}

/// An object of [`draw_pose_mosaic`]: a labelled one, or a prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseOverlay {
    /// Its box, class and confidence.
    pub object: BoxOverlay,
    /// Its keypoints in the order of the layout. `None` is not drawn, and neither are its limbs.
    pub keypoints: Vec<Option<KeypointOverlay>>,
}

impl From<&PoseDetection> for PoseOverlay {
    /// Keypoints with a score below 0.5 are left out.
    fn from(d: &PoseDetection) -> Self {
        let shown = |k: &crate::pose::Keypoint| {
            (k.score >= DRAWN_SCORE).then_some(KeypointOverlay { x: k.x, y: k.y, hidden: false })
        };
        PoseOverlay { object: (&d.detection).into(), keypoints: d.keypoints.iter().map(shown).collect() }
    }
}

impl From<&PoseTruth> for PoseOverlay {
    /// Keypoints without a label are left out.
    fn from(t: &PoseTruth) -> Self {
        let shown = |k: &folo_data::dataset::pose::KeypointLabel| {
            let hidden = k.visibility == Visibility::Hidden;
            k.is_labeled().then_some(KeypointOverlay { x: k.x, y: k.y, hidden })
        };
        PoseOverlay {
            object: BoxOverlay { bbox: t.bbox, class: t.class, conf: None },
            keypoints: t.keypoints.iter().map(shown).collect(),
        }
    }
}

/// The pairs of keypoints to join with a limb, by the number of keypoints of an object, since a dataset does not name
/// them: 17 are taken for COCO's person and 13 for the figures of FOLO's synthetic pose datasets. Other layouts have
/// no limbs.
pub fn skeleton_limbs(keypoints: usize) -> &'static [[usize; 2]] {
    match keypoints {
        17 => &COCO_LIMBS,
        13 => &STICK_LIMBS,
        _ => &[],
    }
}

/// The first `max_tiles` images in a grid as square as possible, with the boxes, limbs and keypoints of their objects.
/// `limbs` are pairs of keypoints, such as [`skeleton_limbs`]; each one has its own colour. `objects[i]` belongs to
/// `images[i]`, the most confident first, and an image without an entry is drawn alone.
pub fn draw_pose_mosaic<S: AsRef<str> + Sync>(
    images: &[Image],
    objects: &[Vec<PoseOverlay>],
    limbs: &[[usize; 2]],
    class_names: &[S],
    max_tiles: usize,
) -> Image {
    sheet(images.len().min(max_tiles), TILE, 0, |i, side| {
        let (mut tile, objects) = (Tile::new(&images[i], side)?, entry(objects, i));
        let outline = |o: &PoseOverlay| Some((o.object, tile.outline(&o.object)?));
        let outlined: Vec<_> = objects.iter().rev().filter_map(outline).collect();
        for o in objects.iter().rev() {
            draw_skeleton(&mut tile, o, limbs);
        }
        // All class names last, so no limb covers one.
        for (o, at) in outlined {
            tile.tag(at, o.class, o.conf, class_names);
        }
        Some(tile.canvas.into_image())
    })
}

fn draw_skeleton(tile: &mut Tile, o: &PoseOverlay, limbs: &[[usize; 2]]) {
    let [sx, sy] = tile.scale;
    let point = |k: usize| {
        let p = o.keypoints.get(k).copied().flatten()?;
        let at = (p.x * sx, p.y * sy);
        (at.0.is_finite() && at.1.is_finite()).then_some((at, p.hidden))
    };
    // Thinner on small objects, which full-size dots would cover.
    let b = o.object.bbox;
    let longest = ((b.x2 - b.x1) * sx).max((b.y2 - b.y1) * sy);
    let size = if longest.is_finite() { (longest / 120.0).clamp(0.4, 1.0) } else { 1.0 };
    let clip = tile.canvas.bounds();
    let ends = |&[a, b]: &[usize; 2]| Some([point(a)?.0, point(b)?.0]);
    let lines: Vec<Option<[(f32, f32); 2]>> = limbs.iter().map(ends).collect();
    // A dark line around the coloured one keeps it visible on any image.
    let drawn: Vec<_> = lines.iter().flatten().collect();
    tile.canvas.polylines(clip, &drawn, Stroke::solid(CHIP_TEXT, 4.5 * size));
    for (i, line) in (0..).zip(&lines) {
        if let Some([a, b]) = line {
            tile.canvas.line(clip, *a, *b, Stroke::solid(class_color(i), 2.5 * size));
        }
    }
    for k in 0..o.keypoints.len() {
        if let Some((at, hidden)) = point(k) {
            tile.canvas.disc(at, 4.0 * size, CHIP_TEXT);
            tile.canvas.disc(at, 3.0 * size, class_color(k as u32));
            if hidden {
                tile.canvas.disc(at, 1.5 * size, CHIP_TEXT);
            }
        }
    }
}

/// An object of [`draw_obb_mosaic`]: a labelled one, or a prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObbOverlay {
    /// The rotated box in pixels of its image.
    pub bbox: ObbBox,
    /// Class index.
    pub class: u32,
    /// Confidence shown after the class name.
    pub conf: Option<f32>,
}

impl From<&ObbDetection> for ObbOverlay {
    fn from(d: &ObbDetection) -> Self {
        ObbOverlay { bbox: d.bbox, class: d.class, conf: Some(d.score) }
    }
}

impl From<&ObbTarget> for ObbOverlay {
    fn from(t: &ObbTarget) -> Self {
        ObbOverlay { bbox: t.bbox, class: t.class, conf: None }
    }
}

/// The first `max_tiles` images in a grid as square as possible, with their rotated boxes and class names. `objects[i]`
/// belongs to `images[i]`, the most confident first, and an image without an entry is drawn alone.
pub fn draw_obb_mosaic<S: AsRef<str> + Sync>(
    images: &[Image],
    objects: &[Vec<ObbOverlay>],
    class_names: &[S],
    max_tiles: usize,
) -> Image {
    sheet(images.len().min(max_tiles), TILE, 0, |i, side| {
        let mut tile = Tile::new(&images[i], side)?;
        let outlined: Vec<_> =
            entry(objects, i).iter().rev().filter_map(|o| Some((o, draw_rotated(&mut tile, o)?))).collect();
        // All class names last, so no outline crosses one.
        for (o, at) in outlined {
            tile.tag(at, o.class, o.conf, class_names);
        }
        Some(tile.canvas.into_image())
    })
}

/// Draws the outline of a box. Returns where its class name goes, unless the box is outside the image or too small.
fn draw_rotated(tile: &mut Tile, o: &ObbOverlay) -> Option<(i32, i32)> {
    let (clip, [sx, sy]) = (tile.canvas.bounds(), tile.scale.map(f64::from));
    let (corners, [w, h]) = (o.bbox.corners_f64(), tile.size.map(f64::from));
    // Also false for a box with a value that is not finite.
    let shown = o.bbox.is_valid()
        && quad_intersection_area(&corners, &[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]) > 0.0;
    let outline = [0, 1, 2, 3, 0].map(|i: usize| ((corners[i][0] * sx) as f32, (corners[i][1] * sy) as f32));
    if !shown || outline.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
        return None;
    }
    // A dark line around the coloured one keeps it visible on any image.
    tile.canvas.polylines(clip, &[outline], Stroke::solid(CHIP_TEXT, 4.0));
    tile.canvas.polylines(clip, &[outline], Stroke::solid(class_color(o.class), 2.0));
    let long = f64::from(o.bbox.w).max(f64::from(o.bbox.h)) * sx.max(sy);
    // At the highest corner. Of two at the same height, the left one.
    let top = outline.iter().min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)))?;
    (long >= f64::from(MIN_TAGGED)).then(|| (near(top.0, clip.x1) - 1, near(top.1, clip.y1) - 1))
}

/// The first `max_tiles` images in a grid as square as possible, each with its predicted class, whether that is right,
/// and a bar for each of its `top_k` most likely classes, at most those in [`ClassificationResult::top5`].
///
/// `results[i]` and the true class `truths[i]` belong to `images[i]`. With a true class, the frame of the image and the
/// first bar are green for a right answer and red for a wrong one, and the bar of the true class is green. Without one,
/// nothing is judged. An image without a result is drawn alone.
pub fn draw_classify_grid(
    images: &[Image],
    results: &[ClassificationResult],
    truths: &[u32],
    top_k: usize,
    max_tiles: usize,
) -> Image {
    let count = images.len().min(max_tiles);
    let bars = results.iter().take(count).map(|r| r.top5.len()).max().unwrap_or(0).min(top_k) as u32;
    sheet(count, CLASSIFY_TILE, HEAD + bars * ROW, |i, side| {
        let mut c = Canvas::new(side, side + HEAD + bars * ROW, SURFACE);
        let result = results.get(i);
        // Whether the first class is the true one.
        let right = result.and_then(|r| Some(r.top1 == *truths.get(i)?));
        let verdict = right.map(|right| if right { SUCCESS } else { DANGER });
        if let Some(image) = fit(&images[i], side) {
            let [x, y] = [image.width, image.height].map(|v| ((side - v) / 2) as i32);
            c.paste(x, y, &image);
            if let Some(color) = verdict {
                let frame = Rect::new(x, y, x + image.width as i32, y + image.height as i32);
                c.stroke_rect(frame, 3, color, 1.0);
            }
        }
        if let Some(r) = result {
            describe(&mut c, side as i32, r, truths.get(i).copied(), verdict, bars as usize);
        }
        Some(c.into_image())
    })
}

/// The text and bars under the image of a tile that is `side` pixels wide.
fn describe(
    c: &mut Canvas,
    side: i32,
    r: &ClassificationResult,
    truth: Option<u32>,
    verdict: Option<[u8; 3]>,
    bars: usize,
) {
    let (font, small, name) = (Font::Regular, Font::Small, |class| class_name(&r.class_names, class));
    let mut y = side + 6;
    c.text(1, y, &font.fit(&name(r.top1), true, side - 2), TextStyle::new(font, INK).bold());
    y += 14;
    if let (Some(color), Some(truth)) = (verdict, truth) {
        c.fill_rect(Rect::new(1, y, 8, y + 7), color);
        let text = if truth == r.top1 { "correct".into() } else { format!("wrong, true: {}", name(truth)) };
        c.text(12, y, &small.fit(&text, false, side - 13), TextStyle::new(small, INK_SOFT));
    }
    y += 14;
    for (rank, &class) in r.top5.iter().take(bars).enumerate() {
        let p = r.probs.get(class as usize).copied().unwrap_or(f32::NAN);
        let percent = format!("{:.1}%", p * 100.0);
        let room = side - small.width(&percent, false) - 8;
        c.text(1, y, &small.fit(&name(class), false, room), TextStyle::new(small, INK_SOFT));
        c.text(side - 1, y, &percent, TextStyle::new(small, INK).align(Align::End));
        let color = match verdict {
            Some(_) if Some(class) == truth => SUCCESS,
            Some(color) if rank == 0 => color,
            None if rank == 0 => SKY,
            _ => CONTEXT,
        };
        let (left, full) = (1, side - 2);
        // `clamp` keeps NaN, which `as` turns into 0.
        let filled = (p.clamp(0.0, 1.0) * full as f32).round() as i32;
        c.fill_rect(Rect::new(left, y + 10, left + full, y + 14), GRID);
        c.fill_rect(Rect::new(left, y + 10, left + filled, y + 14), color);
        y += ROW as i32;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_data::dataset::pose::KeypointLabel;

    use super::super::palette::over;
    use super::*;
    use crate::boxes::Xyxy;
    use crate::nms::Detection;
    use crate::pose::Keypoint;

    const GRAY: [u8; 3] = [90; 3];
    /// Where the first tile of a sheet starts.
    const AT: u32 = 4;

    /// An image that fills its tile, so a pixel of the image is a pixel of the sheet, `AT` further.
    fn plain() -> Image {
        Image::new(480, 480, GRAY)
    }

    fn object(class: u32, bbox: [f32; 4]) -> BoxOverlay {
        BoxOverlay { bbox: Xyxy::from_array(bbox), class, conf: None }
    }

    fn block(size: usize, [x0, y0, x1, y1]: [usize; 4]) -> BitMask {
        let mut m = BitMask::new(size, size);
        (y0..y1).for_each(|y| m.fill_span(y, x0, x1));
        m
    }

    fn count(img: &Image, color: [u8; 3]) -> usize {
        img.data.as_chunks::<3>().0.iter().filter(|p| **p == color).count()
    }

    /// Pictures without pixels, or with fewer than their size says, and one good picture.
    fn odd_images() -> Vec<Image> {
        vec![
            Image { width: 0, height: 5, data: vec![] },
            Image { width: 8, height: 8, data: vec![0; 5] },
            Image { width: u32::MAX, height: u32::MAX, data: vec![] },
            plain(),
        ]
    }

    #[test]
    fn masks_tint_their_pixels_at_any_resolution() {
        // The box is outside the image, so only the mask shows.
        let away = object(1, [900.0, 900.0, 950.0, 950.0]);
        let draw = |mask: &BitMask| {
            draw_segment_mosaic(&[plain()], &[vec![SegmentOverlay { object: away, mask }]], &["a", "b"], 1)
        };
        let img = draw(&block(480, [100, 40, 200, 80]));
        let (color, inside) = (class_color(1), over(GRAY, class_color(1), 115));
        assert_eq!([img.pixel(AT + 100, AT + 60), img.pixel(AT + 199, AT + 60)], [color; 2], "the edge");
        assert_eq!([img.pixel(AT + 101, AT + 41), img.pixel(AT + 198, AT + 78)], [inside; 2]);
        assert_eq!([img.pixel(AT + 99, AT + 60), img.pixel(AT + 150, AT + 80)], [GRAY; 2], "outside");
        assert_eq!((count(&img, inside), count(&img, color)), (98 * 38, 100 * 40 - 98 * 38));
        // The same block in a mask of a quarter of the resolution, and one that covers everything.
        assert_eq!(draw(&block(120, [25, 10, 50, 20])), img);
        // At four times the resolution too, where a line of one pixel must not fall between those of the sheet.
        assert_eq!(draw(&block(1920, [400, 160, 800, 320])), img);
        for x in [1000, 1001, 1003] {
            let line = draw(&block(1920, [x, 0, x + 1, 1920]));
            assert_eq!((count(&line, color), line.pixel(AT + 250, AT + 7)), (480, color), "column {x}");
        }
        assert_eq!(count(&draw(&block(7, [0, 0, 7, 7])), GRAY), 0);
        let untouched = draw_segment_mosaic(&[plain()], &[], &["a"], 1);
        for empty in [BitMask::new(480, 480), BitMask::new(0, 0), BitMask::new(0, usize::MAX)] {
            assert_eq!(draw(&empty), untouched);
        }
        // The first object is the most confident one and covers the second.
        let (front, back) = (block(480, [0, 0, 60, 60]), block(480, [30, 30, 90, 90]));
        let two = [(2, &front), (3, &back)]
            .map(|(class, mask)| SegmentOverlay { object: BoxOverlay { class, ..away }, mask });
        let img = draw_segment_mosaic(&[plain()], &[two.to_vec()], &["a"], 1);
        assert_eq!(img.pixel(AT + 59, AT + 40), class_color(2));
        assert_eq!(img.pixel(AT + 40, AT + 40), over(over(GRAY, class_color(3), 115), class_color(2), 115));
    }

    fn pose(points: &[Option<(f32, f32, bool)>]) -> PoseOverlay {
        let point = |p: &Option<(f32, f32, bool)>| p.map(|(x, y, hidden)| KeypointOverlay { x, y, hidden });
        // Tall enough for full-size limbs, and off the image.
        PoseOverlay {
            object: object(0, [900.0, 0.0, 950.0, 400.0]),
            keypoints: points.iter().map(point).collect(),
        }
    }

    #[test]
    fn limbs_need_both_ends() {
        let draw = |points: &[Option<(f32, f32, bool)>], limbs: &[[usize; 2]]| {
            draw_pose_mosaic(&[plain()], &[vec![pose(points)]], limbs, &["person"], 1)
        };
        let (a, b) = (Some((100.5, 50.5, false)), Some((300.5, 50.5, true)));
        let img = draw(&[a, b, None], &[[0, 1]]);
        assert_eq!(img.pixel(AT + 200, AT + 50), class_color(0), "the first limb");
        assert!(img.pixel(AT + 200, AT + 48)[0] < 40, "the dark line beside it");
        assert_eq!(img.pixel(AT + 100, AT + 50), class_color(0), "a visible point");
        assert_eq!(
            [img.pixel(AT + 300, AT + 50), img.pixel(AT + 302, AT + 50)],
            [CHIP_TEXT, class_color(1)],
            "a hidden point is a ring"
        );
        // A missing point, one that is not finite, and one that the layout does not have.
        let dots = draw(&[a, b, None], &[]);
        assert_eq!(dots.pixel(AT + 200, AT + 50), GRAY);
        assert_eq!(draw(&[a, b, None], &[[0, 2], [2, 1], [1, 7]]), dots);
        assert_eq!(draw(&[a, b, Some((f32::NAN, 5.0, false))], &[[0, 2]]), dots);
        // A limb that leaves the image is cut at its side.
        let cut = draw(&[a, Some((3e38, 50.5, false))], &[[0, 1]]);
        assert_eq!([cut.pixel(AT + 479, AT + 50), cut.pixel(AT + 480, AT + 50)], [class_color(0), SURFACE]);
    }

    #[test]
    fn no_limb_covers_a_class_name() {
        // An arm of each person runs through both names.
        let lefts = [50, 250];
        let draw = |points: &[Option<(f32, f32, bool)>]| {
            let person = |x: i32| PoseOverlay {
                object: object(0, [x as f32, 100.0, x as f32 + 150.0, 400.0]),
                ..pose(points)
            };
            draw_pose_mosaic(&[plain()], &[lefts.map(person).to_vec()], &[[0, 1]], &["person"], 1)
        };
        let (bare, arms) = (draw(&[]), draw(&[Some((10.5, 93.5, false)), Some((470.5, 93.5, false))]));
        assert_eq!([220, 440].map(|x| arms.pixel(AT + x, AT + 93)), [class_color(0); 2], "beside the names");
        let (w, h) = (Font::Small.width("person", false) + 6, Font::Small.line_height() + 4);
        for (x, y) in
            lefts.iter().flat_map(|x| (x - 1..x - 1 + w).flat_map(|x| (100 - h..100).map(move |y| (x, y))))
        {
            let at = |img: &Image| img.pixel(AT + x as u32, AT + y as u32);
            assert_eq!(at(&arms), at(&bare), "({x}, {y})");
        }
    }

    #[test]
    fn every_layout_has_limbs_inside_it() {
        for n in 0..20 {
            assert!(skeleton_limbs(n).iter().flatten().all(|&k| k < n), "{n}");
            assert_eq!(skeleton_limbs(n).is_empty(), n != 13 && n != 17, "{n}");
        }
    }

    #[test]
    fn labels_and_predictions_become_overlays() {
        let bbox = Xyxy::new(1.0, 2.0, 3.0, 4.0);
        let detection = Detection { bbox, score: 0.75, class: 2 };
        let (truth, found) =
            (BoxOverlay { bbox, class: 2, conf: None }, BoxOverlay { bbox, class: 2, conf: Some(0.75) });

        let mask = BitMask::new(5, 5);
        let d = SegDetection { detection, mask: mask.clone(), probs: None, polygons: None };
        assert_eq!(SegmentOverlay::from(&d).object, found);
        assert_eq!(SegmentOverlay::from(&SegTruth { class: 2, bbox, mask }).object, truth);

        let keypoints = [0.5, 0.49, f32::NAN].map(|score| Keypoint { x: 7.0, y: 8.0, score }).to_vec();
        let pose = PoseOverlay::from(&PoseDetection { detection, keypoints });
        let at = |hidden| Some(KeypointOverlay { x: 7.0, y: 8.0, hidden });
        assert_eq!((pose.object, pose.keypoints), (found, vec![at(false), None, None]));
        let keypoints = [Visibility::Visible, Visibility::Hidden, Visibility::Unlabeled]
            .map(|v| KeypointLabel::new(7.0, 8.0, v))
            .to_vec();
        let pose = PoseOverlay::from(&PoseTruth { class: 2, bbox, area: 4.0, keypoints, crowd: false });
        assert_eq!((pose.object, pose.keypoints), (truth, vec![at(false), at(true), None]));

        let bbox = ObbBox { cx: 1.0, cy: 2.0, w: 3.0, h: 4.0, angle: 0.5 };
        let (class, score) = (2, 0.75);
        assert_eq!(
            ObbOverlay::from(&ObbDetection { bbox, score, class }),
            ObbOverlay { bbox, class, conf: Some(0.75) }
        );
        assert_eq!(ObbOverlay::from(&ObbTarget { class, bbox }), ObbOverlay { bbox, class, conf: None });
    }

    fn obb(class: u32, cx: f32, cy: f32, w: f32, h: f32, degrees: f32) -> ObbOverlay {
        ObbOverlay { bbox: ObbBox { cx, cy, w, h, angle: degrees.to_radians() }, class, conf: None }
    }

    fn draw_obb(o: ObbOverlay) -> Image {
        draw_obb_mosaic(&[plain()], &[vec![o]], &["a", "b"], 1)
    }

    #[test]
    fn rotated_boxes_follow_their_angle() {
        // A square of diagonal 200 on its corner: the outline passes half-way between two corners.
        let side = 200.0 / 2f32.sqrt();
        let img = draw_obb(obb(1, 240.0, 240.0, side, side, 45.0));
        let color = class_color(1);
        for (x, y) in [(190, 290), (289, 290), (290, 190)] {
            assert_eq!(img.pixel(AT + x, AT + y), color, "{x} {y}");
        }
        assert_eq!([img.pixel(AT + 240, AT + 240), img.pixel(AT + 160, AT + 160)], [GRAY; 2]);
        // Unrotated, its edges are straight, and the class name stands on the top left corner.
        let img = draw_obb(obb(1, 240.0, 240.0, 200.0, 100.0, 0.0));
        assert!((150..330).all(|x| [img.pixel(AT + x, AT + 189), img.pixel(AT + x, AT + 190)] == [color; 2]));
        assert_eq!([img.pixel(AT + 140, AT + 180), img.pixel(AT + 200, AT + 180)], [color, GRAY]);
        // The outline of a more confident box does not cross the class name.
        let (front, back) = (obb(0, 145.0, 240.0, 6.0, 300.0, 0.0), obb(1, 240.0, 240.0, 200.0, 100.0, 0.0));
        let both = draw_obb_mosaic(&[plain()], &[vec![front, back]], &["a", "b"], 1);
        assert!((139..148).all(|x| both.pixel(AT + x, AT + 178) == color));
        // A quarter turn swaps the sides.
        let turned = draw_obb(obb(1, 240.0, 240.0, 100.0, 200.0, 90.0));
        assert_eq!(turned.pixel(AT + 300, AT + 190), color);
    }

    #[test]
    fn rotated_boxes_off_the_image_show_nothing() {
        let blank = draw_obb_mosaic(&[plain()], &[], &["a"], 1);
        for o in [
            obb(0, -100.0, 200.0, 50.0, 50.0, 30.0),
            // Its bounds reach the image but the box does not.
            obb(0, -60.0, -60.0, 300.0, 20.0, -45.0),
            obb(0, 1e30, 1e30, 50.0, 50.0, 0.0),
            obb(0, 200.0, 200.0, 0.0, 50.0, 0.0),
            obb(0, 200.0, 200.0, -5.0, 50.0, 0.0),
            obb(0, f32::NAN, 200.0, 50.0, 50.0, 0.0),
            obb(0, 200.0, 200.0, 50.0, f32::INFINITY, 0.0),
            obb(0, 200.0, 200.0, 50.0, 50.0, f32::NAN),
        ] {
            assert!(draw_obb(o) == blank, "{o:?}");
        }
        // Just outside images that are scaled, and one pixel inside them.
        for size in [100, 533, 552, 640] {
            let image = [Image::new(size, size, GRAY)];
            let draw = |o: ObbOverlay| draw_obb_mosaic(&image, &[vec![o]], &["a"], 1);
            let (blank, s) = (draw_obb_mosaic(&image, &[], &["a"], 1), size as f32);
            for (x, y) in [(s + 25.0, 50.0), (50.0, s + 25.0)] {
                assert!(draw(obb(0, x, y, 50.0, 50.0, 0.0)) == blank, "{size}: {x}, {y}");
                assert!(draw(obb(0, x - 1.0, y - 1.0, 50.0, 50.0, 0.0)) != blank, "{size}: {x}, {y}");
            }
        }
        // Around the whole image: no side is visible, but the class name is.
        let around = draw_obb(obb(1, 240.0, 240.0, 1e6, 1e6, 10.0));
        assert_ne!(around, blank);
        assert!(count(&around, GRAY) > 479 * 479);
    }

    fn result(probs: &[f32]) -> ClassificationResult {
        let names = ["cat", "dog", "owl", "fox", "bee", "ant"];
        ClassificationResult::new(
            probs.to_vec(),
            Arc::from(names[..probs.len()].iter().map(|n| n.to_string()).collect::<Vec<_>>()),
        )
    }

    #[test]
    fn classes_are_judged_by_colour_and_word() {
        let image = Image::new(240, 120, GRAY);
        let r = [result(&[0.25, 0.5, 0.125, 0.0625, 0.0625, 0.0])];
        let draw =
            |truths: &[u32], top_k| draw_classify_grid(std::slice::from_ref(&image), &r, truths, top_k, 1);
        let (right, wrong, open) = (draw(&[1], 5), draw(&[0], 5), draw(&[], 5));
        assert_eq!((right.width, right.height), (248, 8 + 240 + HEAD + 5 * ROW));
        // The wide image is centred in a square, 60 pixels below its top, and framed by the verdict.
        for (img, frame) in [(&right, SUCCESS), (&wrong, DANGER), (&open, GRAY)] {
            assert_eq!([img.pixel(AT, AT + 60), img.pixel(AT + 239, AT + 179)], [frame; 2]);
            assert_eq!([img.pixel(AT, AT + 59), img.pixel(AT + 120, AT + 120)], [SURFACE, GRAY]);
        }
        // Bars are as long as the probability: 238 pixels for 100%.
        let bar = |img: &Image, rank: u32, color| {
            let y = AT + 240 + 34 + rank * ROW + 12;
            (AT..AT + 240).filter(|&x| img.pixel(x, y) == color).count()
        };
        assert_eq!(
            [bar(&right, 0, SUCCESS), bar(&right, 1, CONTEXT), bar(&right, 2, CONTEXT)],
            [119, 60, 30]
        );
        assert_eq!([bar(&wrong, 0, DANGER), bar(&wrong, 1, SUCCESS), bar(&wrong, 2, CONTEXT)], [119, 60, 30]);
        assert_eq!([bar(&open, 0, SKY), bar(&open, 1, CONTEXT)], [119, 60]);
        assert_eq!([count(&open, SUCCESS), count(&open, DANGER), count(&right, DANGER)], [0; 3]);
        // The word tells right from wrong without the colour.
        let words = |img: &Image| {
            let at = |x, y| img.pixel(AT + x, AT + y) == INK_SOFT;
            (260..270)
                .flat_map(|y| (12..120).map(move |x| (x, y)))
                .filter(|&(x, y)| at(x, y))
                .collect::<Vec<_>>()
        };
        assert!(words(&right).len() > 40 && words(&right) != words(&wrong) && words(&open).is_empty());
        // Fewer bars make a lower tile. More than five are not known.
        assert_eq!((draw(&[1], 1).height, draw(&[1], 0).height), (8 + 240 + HEAD + ROW, 8 + 240 + HEAD));
        assert_eq!(draw(&[1], 99), right);
    }

    #[test]
    fn sheets_take_any_batch() {
        let names: [&str; 0] = [];
        let odd = object(u32::MAX, [f32::NAN, 0.0, 5.0, 5.0]);
        let mask = block(9, [0, 0, 9, 2]);
        let masks = vec![vec![SegmentOverlay { object: odd, mask: &mask }]; 3];
        let points = vec![Some(KeypointOverlay { x: 1.0, y: f32::MAX, hidden: true }); 3];
        let poses = vec![vec![PoseOverlay { object: odd, keypoints: points }]; 3];
        let boxes = vec![vec![obb(u32::MAX, 3.0, 3.0, 1e38, 1.0, 1e9)]; 3];
        // A result whose fields do not belong together, and one that is not a number.
        let broken =
            ClassificationResult { top1: 9, top5: vec![9, 0, 0], probs: vec![], class_names: Arc::from([]) };
        let results = [broken, result(&[f32::NAN, 7.0]), result(&[1.0])];
        for (w, h) in [(0, 0), (0, 3), (3, 0), (1, 1)] {
            Canvas::new(w, h, [0; 3]).tint(&mask, INK, 0.5);
        }
        for images in [vec![], odd_images(), vec![plain(); 7]] {
            for max_tiles in [0, 1, usize::MAX] {
                let sheets = [
                    draw_segment_mosaic(&images, &masks, &names, max_tiles),
                    draw_pose_mosaic(&images, &poses, &[[0, 1], [usize::MAX, 0]], &names, max_tiles),
                    draw_obb_mosaic(&images, &boxes, &names, max_tiles),
                    draw_classify_grid(&images, &results, &[0, u32::MAX], 5, max_tiles),
                ];
                for (i, img) in sheets.iter().enumerate() {
                    assert_eq!(img.data.len(), img.stride() * img.height as usize, "sheet {i}");
                    let blank = images.is_empty() || max_tiles == 0;
                    assert!(img.width >= 68 && (count(img, INK_SOFT) > 100) >= blank, "sheet {i}");
                }
            }
        }
    }
}
