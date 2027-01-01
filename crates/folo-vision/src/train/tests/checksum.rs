//! The checksum in a checkpoint: what a resume refuses because of it, and what it says then.

use folo_nn::io::ModelFile;
use folo_test_support::TestDir;

use super::*;

fn data() -> TrainData {
    synthetic_data(8, &["circle"], 5, 0.25)
}

/// Trains one more epoch in `dir` and returns its `last.folo`.
fn one_epoch(dir: &Path) -> Vec<u8> {
    let last = dir.join("weights/last.folo");
    let opts = TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() };
    // A time limit that is over at once ends the run after the epoch.
    let mut t = if last.is_file() {
        Trainer::resume(&last, data(), opts, ResumeOverrides::default()).unwrap()
    } else {
        let cfg = TrainConfig { epochs: 3, max_time_secs: Some(1e-9), ..small_cfg(OptimizerChoice::Adamw) };
        Trainer::new(cfg, data(), opts).unwrap()
    };
    t.run().unwrap();
    std::fs::read(last).unwrap()
}

/// The message of a resume on one device. One on two devices has to say the same.
fn refused(path: &Path) -> String {
    let (opts, over) = (TrainOptions::default, ResumeOverrides::default);
    let one = Trainer::resume(path, data(), opts(), over()).err().expect("refused");
    let two = LocalSwarmTrainer::resume(path, vec![Device::Cpu; 2], data(), opts(), over()).err().unwrap();
    assert_eq!((one.code(), one.summary()), ("invalid_weights", two.summary()));
    one.summary()
}

#[test]
fn a_checkpoint_with_other_tensors_than_it_was_written_with_is_refused() {
    let dir = TestDir::new("train-checksum");
    let (first, second) = (one_epoch(&dir), one_epoch(&dir));
    let file = ModelFile::from_bytes(second.clone()).unwrap();
    let c = file.checkpoint().unwrap();
    assert_eq!((c.epoch, &c.train[DATA_CRC_KEY]), (2, &serde_json::json!(file.data_crc32())));
    assert_eq!(c.train[EMA_CRC_KEY], serde_json::json!(file.ema_crc32().unwrap()));

    let start = 8 + u64::from_le_bytes(second[..8].try_into().unwrap()) as usize;
    let middle = start + (second.len() - start) / 2;
    let ema = file.tensor_infos().iter().filter(|t| t.name.starts_with("ema."));
    let ema_end = start + ema.map(|t| t.offsets.1).max().unwrap();
    assert!(ema_end < middle);
    // Everything after the averaged weights, which starts with trained weights.
    let mut zeros = second.clone();
    zeros[ema_end..].fill(0);
    let mut mixed = second.clone();
    mixed[middle..].copy_from_slice(&first[first.len() - (second.len() - middle)..]);
    // In the last averaged weight.
    let mut one_bit = second.clone();
    one_bit[ema_end - 1] ^= 1;

    let moved = dir.join("moved");
    std::fs::create_dir(&moved).unwrap();
    let (last, best) = (moved.join("last.folo"), moved.join("best.folo"));
    // Only the flipped bit is in the averaged weights.
    for (bad, ema_whole) in [(&zeros, true), (&mixed, true), (&one_bit, false)] {
        std::fs::write(&last, bad).unwrap();
        let message = refused(&last);
        let averaged = "with --weights and --set transfer_load_ema=true";
        assert_eq!(message.contains(averaged), ema_whole, "{message}");
        for part in [folo_api::json::path(&last).as_str(), "copy it again. ", "with --weights"] {
            assert!(message.contains(part), "{message}");
        }
    }

    // Without a value for the averaged weights nothing is said about them.
    let rename = |bytes: &[u8], key: &str| {
        let at = bytes.windows(key.len()).position(|w| w == key.as_bytes()).unwrap();
        let mut renamed = bytes.to_vec();
        renamed[at..at + key.len()].copy_from_slice(&b"other_name_"[..key.len()]);
        renamed
    };
    std::fs::write(&last, rename(&zeros, EMA_CRC_KEY)).unwrap();
    let message = refused(&last);
    assert!(!message.contains("averaged weights") && message.contains("changed on purpose"), "{message}");

    // best.folo is named if it is whole, and not if it is damaged too or has no checksum.
    let without = rename(&zeros, DATA_CRC_KEY);
    for (content, named) in [(&first, true), (&one_bit, false), (&without, false)] {
        std::fs::write(&best, content).unwrap();
        let message = refused(&last);
        assert_eq!(message.contains("best.folo next to it, which is intact and ends with epoch 1"), named);
    }

    // A file of an older FOLO has no checksum, so nothing is checked.
    std::fs::write(&last, &without).unwrap();
    Trainer::resume(&last, data(), TrainOptions::default(), ResumeOverrides::default()).unwrap();
}
