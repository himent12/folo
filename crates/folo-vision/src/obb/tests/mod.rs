mod fit;
mod loss;
mod math;
mod model;

use folo_core::rng::Rng;

use super::ObbBox;

crate::short_fns!(
    fn random_boxes(n: usize, size: f32, rng: &mut Rng) -> Vec<ObbBox> => { let mut r = |lo: f32, hi: f32| lo + (hi - lo) * rng.next_f32(); (0..n).map(|_| ObbBox::new(r(0.0, size), r(0.0, size), r(4.0, 60.0), r(4.0, 60.0), r(-3.2, 3.2))).collect() } => "Random valid boxes around a `size x size` image.";
);
