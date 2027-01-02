//! How large the training objects are after the letterbox scaled the images to the run's `imgsz`: for the start value
//! of `tiny_box_prior`, and for the note about classes that are only a few pixels in size.

use folo_data::{Dataset, Letterbox, LetterboxOptions};

use super::TrainConfig;
use crate::assign::is_pseudo_ignore;

/// A class gets the note if the median size of its boxes is below this. It is a choice and no measured limit: after 100
/// epochs at 640 px, folo-n had 0.1 to 15.6 AP on four classes of 3.0 to 4.3 px, and 74.8 and 53.0 AP on the next
/// larger ones of 9.5 and 11.5 px. All of them are from two related datasets, and nothing in between was measured.
const SMALL_PX: f64 = 5.0;

/// A class with fewer boxes gets no note, because a few odd ones would decide.
const MIN_BOXES: usize = 10;

crate::short_fns!(
    fn scaled_size(train: &dyn Dataset, i: usize, imgsz: u32) -> Option<[f64; 2]> => { let (w, h) = train.image_size(i).filter(|&(w, h)| w > 0 && h > 0)?; Some(Letterbox::compute(w, h, imgsz, imgsz, &LetterboxOptions::default()).resized.map(f64::from)) } => "Width and height of image `i` in pixels after scaling. `None` if the dataset does not know its size.";
);

/// The mean area of the training boxes in cells of `stride` pixels, if it is at most one cell. Reads annotations only,
/// without decoding images or changing the sampler.
pub(super) fn tiny_box_area(train: &dyn Dataset, imgsz: u32, stride: u32) -> Option<f64> {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..train.len() {
        // Datasets without image headers use square normalized coordinates.
        let size = scaled_size(train, i, imgsz).unwrap_or([f64::from(imgsz); 2]);
        let [width, height] = size.map(|v| v / f64::from(stride));
        for b in train.boxes(i) {
            let area = (f64::from(b.w) * width) * (f64::from(b.h) * height);
            if area.is_finite() && area > 0.0 {
                sum += area;
                count += 1;
            }
        }
    }
    (count > 0 && sum <= count as f64).then_some(sum / count as f64)
}

crate::short_fns!(
    fn median(values: &mut [f64]) -> f64 => { let n = values.len(); let (below, &mut upper, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp); if n.is_multiple_of(2) { (below.iter().copied().fold(f64::NEG_INFINITY, f64::max) + upper) / 2.0 } else { upper } } => "The median of `values`, of which there is at least one. For an even number of them it is the mean of the two in the\nmiddle.";
);

/// The note about the class with the smallest objects, if the median size of its boxes is below [`SMALL_PX`]. Images of
/// unknown size are left out, because a guess would show a wrong number.
pub(super) fn small_class_note(train: &dyn Dataset, classes: &[String], cfg: &TrainConfig) -> Option<String> {
    let imgsz = cfg.imgsz;
    let mut sizes = vec![Vec::new(); classes.len()];
    for i in 0..train.len() {
        let Some([width, height]) = scaled_size(train, i, imgsz) else { continue };
        let scores = train.weights(i).unwrap_or_default();
        for (k, b) in train.boxes(i).iter().enumerate() {
            // The loss does not learn from these.
            if scores.get(k).is_some_and(|&s| is_pseudo_ignore(s, cfg.loss.pseudo_ignore_below)) {
                continue;
            }
            let px = (f64::from(b.w) * width * f64::from(b.h) * height).sqrt();
            if b.w > 0.0
                && b.h > 0.0
                && px.is_finite()
                && let Some(of_class) = sizes.get_mut(b.class as usize)
            {
                of_class.push(px);
            }
        }
    }
    let mut small: Vec<(f64, usize, &String)> = sizes
        .iter_mut()
        .zip(classes)
        .filter(|(px, _)| px.len() >= MIN_BOXES)
        .map(|(px, class)| (median(px), px.len(), class))
        .filter(|&(px, ..)| px < SMALL_PX)
        .collect();
    small.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (&(px, boxes, class), others) = small.split_first()?;
    let more = match others.len() {
        0 => String::new(),
        1 => format!("One more class is below {SMALL_PX} px. "),
        n => format!("{n} more classes are below {SMALL_PX} px. "),
    };
    Some(format!(
        "note: the objects of class `{class}` are only about {px:.1} px in size at --imgsz {imgsz} (median of {boxes} \
         training boxes, root of width times height). {more}Objects this small can be hard to detect. A larger --imgsz \
         may help, but training then takes longer and needs more memory"
    ))
}
