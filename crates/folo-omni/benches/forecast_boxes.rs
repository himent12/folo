//! Replay an OMNI_BOXES JSONL dump from the color_feedback benchmark on the host.
//! Set OMNI_FILTERED to a fresh path to save the adjusted boxes for scoring.
//! OMNI_BOX_CONF raises the 0.001 cutoff before and after the filter.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_omni::ForecastBoxFilter;
    use folo_vision::nms::Detection;
    use serde::{Deserialize, Serialize};
    use std::hint::black_box;
    use std::io::{BufRead, BufReader, BufWriter, Write};
    use std::time::Instant;

    #[derive(Deserialize, Serialize)]
    struct Step {
        feedback: bool,
        box_conf: Option<f32>,
        seed: u64,
        frame: usize,
        step: usize,
        detections: Vec<Detection>,
    }

    let Some(path) = std::env::var_os("OMNI_BOXES") else {
        eprintln!("Set OMNI_BOXES to a JSONL file from the color_feedback benchmark.");
        return;
    };
    let conf = std::env::var("OMNI_BOX_CONF").map_or(0.001, |v| v.parse::<f32>().unwrap());
    assert!((0.001..=1.).contains(&conf));
    let file = std::fs::File::open(path).unwrap();
    let mut out = std::env::var_os("OMNI_FILTERED")
        .map(|p| BufWriter::new(std::fs::File::create_new(p).expect("choose a new OMNI_FILTERED path")));
    let mut data = Vec::new();
    let mut previous = None;
    let mut filter = ForecastBoxFilter::default();
    for line in BufReader::new(file).lines() {
        let mut row: Step = serde_json::from_str(&line.unwrap()).unwrap();
        if row.step == 1 {
            filter.reset();
        } else {
            assert_eq!(previous, Some((row.seed, row.feedback, row.frame, row.step)));
        }
        previous = Some((row.seed, row.feedback, row.frame + 1, row.step + 1));
        row.detections.retain(|d| d.score > conf && d.bbox.x1 < d.bbox.x2 && d.bbox.y1 < d.bbox.y2);
        data.push((row.step, row.detections.clone()));
        filter.update(&mut row.detections).unwrap();
        if let Some(out) = &mut out {
            row.box_conf = Some(conf);
            row.detections.retain(|d| d.score > conf);
            serde_json::to_writer(&mut *out, &row).unwrap();
            writeln!(out).unwrap();
        }
    }
    assert!(!data.is_empty());
    if let Some(out) = &mut out {
        out.flush().unwrap();
    }

    // Keep parsing, serialization and the copies needed to restore inputs
    // outside the timed region. Include resets, association, and sorting.
    let mut scratch = data.clone();
    let mut times = Vec::new();
    for trial in 0..32 {
        scratch.clone_from(&data);
        let start = Instant::now();
        for (step, detections) in &mut scratch {
            if *step == 1 {
                filter.reset();
            }
            filter.update(black_box(&mut *detections)).unwrap();
            black_box(&*detections);
        }
        if trial > 0 {
            times.push(start.elapsed().as_secs_f64() * 1e6 / data.len() as f64);
        }
    }
    times.sort_by(f64::total_cmp);
    let boxes = data.iter().map(|(_, d)| d.len()).sum::<usize>();
    eprintln!("{} frames, {boxes} input boxes, median {:.3} us/frame over 31 passes", data.len(), times[15]);
}
