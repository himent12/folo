//! Export the production 3×3 descriptors and separate targets for an offline fit.
//! See the accompanying README for the two little-endian input layouts.
#[path = "../../crates/folo-world/src/sampler/motion/stencil.rs"]
mod stencil;

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

struct Samples {
    out: BufWriter<File>,
    h: usize,
    w: usize,
    rng: u64,
    rows: usize,
}

impl Samples {
    fn write_frame(&mut self, frames: [&[f32]; 3], gt: &[f32], previous_gt: &[f32], lead: usize, id: usize) {
        let [pred, prev, _] = frames;
        let hw = self.h * self.w;
        let rgb = |a: &[f32], i: usize| [a[i], a[i + hw], a[i + 2 * hw]];
        let delta = |a: &[f32], b: &[f32], i| {
            let (u, v) = (rgb(a, i), rgb(b, i));
            [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
        };
        let energy = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / 3.;
        let mse = (0..hw).map(|i| f64::from(energy(delta(gt, pred, i)))).sum::<f64>() / hw as f64;
        for i in 0..hw {
            // Oversample changing pixels. Save the inverse selection probability.
            let change = energy(delta(pred, prev, i));
            let factor = if change > 0.0009 {
                1
            } else if change > 0.0001 {
                4
            } else {
                32
            };
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            if !(self.rng >> 16).is_multiple_of((hw / 4096 * factor) as u64) {
                continue;
            }
            let p = stencil::patch(frames, self.h, self.w, i);
            let moving = delta(gt, previous_gt, i).iter().any(|v| v.abs() > 0.1);
            let mut row = [0f32; 70];
            row[..32].copy_from_slice(&p.features);
            row[32..56].copy_from_slice(p.directions.as_flattened());
            row[56..59].copy_from_slice(&delta(gt, pred, i));
            row[59..62].copy_from_slice(&p.prior);
            row[62..65].copy_from_slice(&delta(prev, previous_gt, i));
            row[65..].copy_from_slice(&[
                mse as f32,
                factor as f32,
                lead as f32,
                id as f32,
                f32::from(moving),
            ]);
            assert_eq!(p.proposal, rgb(pred, i));
            assert!(row.iter().all(|x| x.is_finite()));
            self.out.write_all(row.map(f32::to_le_bytes).as_flattened()).unwrap();
            self.rows += 1;
        }
    }
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let (h, w, modes) = match args.get(1).map(String::as_str) {
        Some("court") => (96, 320, vec![]),
        Some("widefit") => (192, 640, vec![]),
        Some("world") => {
            let available = ["raw", "rawmean", "zero", "raw-f", "rawmean-f"];
            let mut indices = Vec::new();
            for name in args[4].split(',') {
                let pos = available.iter().position(|&s| s == name).expect("unknown export block");
                assert!(!indices.contains(&pos), "repeated export block");
                indices.push(pos);
            }
            (64, 64, indices)
        }
        _ => panic!("rows world|court|widefit input.bin output.bin [modes]"),
    };
    let mut r = BufReader::new(File::open(&args[2]).unwrap());
    let mut ds =
        Samples { out: BufWriter::new(File::create_new(&args[3]).unwrap()), h, w, rng: 20261216, rows: 0 };
    let n = h * w * 3;
    let block = if w == 64 { 4 } else { 14 };
    let mut bytes = vec![0u8; block * n * 4];
    let mut prev_gt = vec![0f32; n];
    const STEPS: usize = 48 * 16;
    let count = if w == 64 { STEPS * modes.len() } else { 20 };
    for seq in 0..count {
        // Keep consecutive training IDs and RNG draws even when the selected
        // histories occupy nonadjacent blocks of the canonical export.
        if w == 64 && seq.is_multiple_of(STEPS) {
            let offset = modes[seq / STEPS] * STEPS * bytes.len();
            r.seek(SeekFrom::Start(offset as u64)).unwrap();
        }
        r.read_exact(&mut bytes).unwrap();
        let nums = bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect::<Vec<_>>();
        let f = nums.chunks_exact(n).collect::<Vec<_>>();
        if w == 64 {
            let j = seq % 16;
            ds.write_frame([f[2], f[1], f[0]], f[3], if j == 0 { f[1] } else { &prev_gt }, j, seq / 16);
            prev_gt.copy_from_slice(f[3]);
        } else {
            for j in 0..6 {
                let current = f[2 * j + 2];
                let last = if j == 0 { f[1] } else { f[2 * j] };
                let older = if j < 2 { f[j] } else { f[2 * j - 2] };
                let truth = f[2 * j + 3];
                ds.write_frame([current, last, older], truth, if j == 0 { last } else { &prev_gt }, j, seq);
                prev_gt.copy_from_slice(truth);
            }
        }
    }
    ds.out.flush().unwrap();
    println!("{} rows", ds.rows);
}
