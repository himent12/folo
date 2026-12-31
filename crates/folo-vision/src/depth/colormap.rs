//! Depth maps as pictures.

use std::sync::OnceLock;

use folo_data::Image;
use folo_data::dataset::depth::DepthMap;
use serde::{Deserialize, Serialize};

/// Colours of a depth picture, from low values to high ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Colormap {
    /// Google's Turbo: dark blue over green to dark red. It separates close values best.
    #[default]
    Turbo,
    /// Matplotlib's Inferno: black over red to light yellow. Its lightness rises evenly, so it also works in print.
    Inferno,
}

/// Table entries between two anchors.
const SPACING: usize = 15;

/// Every 15th colour of Turbo, by Anton Mikhailov (Google).
const TURBO: [[u8; 3]; 18] = [
    [48, 18, 59],
    [63, 62, 156],
    [70, 102, 221],
    [69, 140, 253],
    [47, 178, 244],
    [26, 212, 208],
    [34, 235, 170],
    [82, 250, 122],
    [139, 255, 75],
    [183, 247, 53],
    [219, 226, 54],
    [245, 197, 58],
    [254, 161, 48],
    [249, 117, 29],
    [232, 75, 12],
    [206, 45, 4],
    [169, 22, 1],
    [122, 4, 3],
];
/// Every 15th colour of Inferno, by Nathaniel Smith and Stefan van der Walt (CC0).
const INFERNO: [[u8; 3]; 18] = [
    [0, 0, 4],
    [10, 7, 34],
    [30, 12, 69],
    [56, 9, 98],
    [81, 14, 108],
    [105, 22, 110],
    [128, 31, 108],
    [152, 39, 102],
    [176, 49, 91],
    [198, 61, 77],
    [217, 77, 61],
    [233, 97, 43],
    [244, 121, 24],
    [250, 148, 7],
    [252, 176, 20],
    [248, 205, 55],
    [242, 234, 105],
    [252, 255, 164],
];

/// Catmull-Rom splines through the anchors. Every channel is within 3 of the original table.
fn table(anchors: &[[u8; 3]; 18]) -> [[u8; 3]; 256] {
    let last = anchors.len() - 1;
    std::array::from_fn(|i| {
        let segment = (i / SPACING).min(last - 1);
        let t = (i - segment * SPACING) as f32 / SPACING as f32;
        std::array::from_fn(|channel| {
            let at = |k: usize| f32::from(anchors[k][channel]);
            let (b, c) = (at(segment), at(segment + 1));
            // Straight on past the ends.
            let a = if segment == 0 { 2.0 * b - c } else { at(segment - 1) };
            let d = if segment + 1 == last { 2.0 * c - b } else { at(segment + 2) };
            let cubic = 2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a);
            (b + 0.5 * t * (c - a + t * cubic)).round().clamp(0.0, 255.0) as u8
        })
    })
}

impl Colormap {
    /// The 256 colours.
    pub fn table(self) -> &'static [[u8; 3]; 256] {
        static TABLES: OnceLock<[[[u8; 3]; 256]; 2]> = OnceLock::new();
        let [turbo, inferno] = TABLES.get_or_init(|| [table(&TURBO), table(&INFERNO)]);
        match self {
            Colormap::Turbo => turbo,
            Colormap::Inferno => inferno,
        }
    }

    /// The colour of `t`, clipped to `0..=1`. A NaN gets the first colour.
    pub fn rgb(self, t: f32) -> [u8; 3] {
        self.table()[(t.clamp(0.0, 1.0) * 255.0).round() as usize]
    }
}

/// Paints a depth map. The nearest pixels get the last colour, the farthest the first, and pixels without a depth are
/// black.
///
/// `range` gives the depths of both ends, for example to paint the frames of a video alike. Without it they are the
/// smallest and the largest depth of the map.
pub fn colorize(depth: &DepthMap, colormap: Colormap, range: Option<[f32; 2]>) -> Image {
    let valid = depth.data.iter().copied().filter(|&d| DepthMap::is_valid(d));
    let [near, far] =
        range.unwrap_or_else(|| valid.fold([f32::INFINITY, 0.0], |[lo, hi], d| [lo.min(d), hi.max(d)]));
    let span = far - near;
    let mut image = Image::new(depth.width, depth.height, [0; 3]);
    for (rgb, &d) in image.data.as_chunks_mut::<3>().0.iter_mut().zip(&depth.data) {
        if DepthMap::is_valid(d) {
            // A map with one depth everywhere is all near.
            let t = if span > 0.0 { (far - d) / span } else { 1.0 };
            *rgb = colormap.rgb(t);
        }
    }
    image
}
