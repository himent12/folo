//! `rect_train`: a run on rectangular batches trains, resumes to the same bits and shares a RAM cache between the
//! workers of a local swarm.

use folo_data::{CacheMode, Image, InMemoryDataset, Sample};

use super::*;

fn cfg() -> TrainConfig {
    TrainConfig { imgsz: 128, rect_train: true, ..small_cfg(OptimizerChoice::Adamw) }
}

/// Wide and tall images in turn, each with a bright box in its middle.
fn data() -> TrainData {
    let sample = |i: u32| {
        let (w, h) = if i.is_multiple_of(2) { (96, 36 + i) } else { (34 + i, 90) };
        let inside = |x: u32, y: u32| (w / 4..3 * w / 4).contains(&x) && (h / 4..3 * h / 4).contains(&y);
        let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
        let data =
            pixels.flat_map(|(x, y)| if inside(x, y) { [250, 40 * (i % 4) as u8, 90] } else { [30; 3] });
        let image = Image { width: w, height: h, data: data.collect() };
        let boxes = vec![folo_data::BBox::new(i % 2, 0.5, 0.5, 0.5, 0.5)];
        Sample { image, boxes, weights: None }
    };
    let classes: Vec<String> = vec!["wide".into(), "tall".into()];
    let split = |range: std::ops::Range<u32>, split| -> Arc<dyn Dataset> {
        Arc::new(InMemoryDataset { samples: range.map(sample).collect(), classes: classes.clone(), split })
    };
    TrainData {
        train: split(0..7, folo_data::Split::Train),
        val: split(7..9, folo_data::Split::Val),
        classes: classes.clone(),
    }
}

#[test]
fn rectangular_batches_train_and_resume_to_the_same_bits() {
    let t = assert_bit_exact_resume(cfg(), data(), "rect-resume", |t| {
        let shapes: Vec<_> = t.loader.epoch(1).map(|b| b.unwrap().shape).collect();
        assert_eq!(shapes.len(), 4);
        assert!(shapes.contains(&[2, 3, 64, 128]) && shapes.contains(&[2, 3, 128, 64]), "{shapes:?}");
        let ckpt = folo_nn::io::ModelFile::open(t.last_saved.as_ref().unwrap().0.clone()).unwrap();
        assert_eq!(ckpt.checkpoint().unwrap().train["rect_train"], true);
    });
    let mut square =
        Trainer::new(TrainConfig { rect_train: false, ..cfg() }, data(), TrainOptions::default()).unwrap();
    square.run().unwrap();
    assert!(snap_bytes(t.detector(), "") != snap_bytes(square.detector(), ""));
}

#[test]
fn a_local_swarm_trains_on_rectangles_from_one_ram_cache() {
    let run = |cache| {
        let opts = TrainOptions { cache, ..TrainOptions::default() };
        let cfg = TrainConfig { epochs: 1, ..cfg() };
        let mut swarm = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; 2], data(), opts).unwrap();
        swarm.run().unwrap();
        snap_bytes(swarm.trainers[0].detector(), "")
    };
    assert!(run(CacheMode::Ram) == run(CacheMode::None));
}

#[test]
fn the_default_leaves_no_trace_in_the_config() {
    let json = serde_json::to_value(TrainConfig { rect_train: false, ..cfg() }).unwrap();
    assert!(json.get("rect_train").is_none());
    assert!(!serde_json::from_value::<TrainConfig>(json).unwrap().rect_train);
}
