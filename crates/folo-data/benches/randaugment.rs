//! Time per image of each RandAugment operation at magnitude 9, and of the whole augmentation with its defaults.
//!
//! `cargo bench -p folo-data --bench randaugment [-- --size 224] [--rounds 300]`. One thread, as in a loader worker.

use folo_data::augment::randaugment::{RandAugment, RandAugmentConfig, RandAugmentOp, RandAugmentStep};
use folo_data::{Image, Rng};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let rounds: usize = value("--rounds").map_or(300, |v| v.parse().expect("--rounds"));
    let sizes = value("--size").map_or(vec![224, 640], |v| vec![v.parse().expect("--size")]);
    println!("| operation |{}", sizes.iter().map(|s| format!(" {s} x {s} |")).collect::<String>());
    println!("|---|{}", "---|".repeat(sizes.len()));

    let pictures: Vec<Image> = sizes
        .iter()
        .map(|&side: &u32| {
            let mut rng = Rng::new(1);
            let data =
                (0..side * side * 3).map(|i| (40 + i / 3 % side * 150 / side) as u8 + rng.below(40) as u8);
            Image { width: side, height: side, data: data.collect() }
        })
        .collect();
    let row = |name: &str, apply: &mut dyn FnMut(&mut Image)| {
        let mut line = format!("| {name} |");
        for picture in &pictures {
            let mut times: Vec<f64> = (0..rounds)
                .map(|_| {
                    let mut image = picture.clone();
                    let start = Instant::now();
                    apply(black_box(&mut image));
                    let time = start.elapsed().as_secs_f64() * 1e3;
                    black_box(image);
                    time
                })
                .collect();
            times.sort_by(f64::total_cmp);
            line += &format!(" {:.3} ms |", times[rounds / 2]);
        }
        println!("{line}");
    };
    folo_data::par::serial(|| {
        for op in RandAugmentOp::ALL {
            let step = RandAugmentStep { op, magnitude: 9, negative: false, center: [0.5; 2] };
            row(&format!("{op:?}"), &mut |image| step.apply(image, [114; 3]));
        }
        let augment = RandAugment::new(RandAugmentConfig::default()).unwrap();
        let mut rng = Rng::new(7);
        row("2 random ones", &mut |image| augment.apply(image, &mut rng));
    });
}
