//! The checksum in a checkpoint: what a resume refuses because of it, and what it says then.

use std::sync::Mutex;

use folo_data::{BBox, CacheMode, Sample, Split};
use folo_nn::io::{DATA_CRC_KEY, EMA_CRC_KEY, ModelFile};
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
    let averaged = "--set transfer_load_ema=true with --weights";
    let shown = folo_api::json::path(&last);
    for (bad, ema_whole) in [(&zeros, true), (&mixed, true), (&one_bit, false)] {
        std::fs::write(&last, bad).unwrap();
        let message = refused(&last);
        assert_eq!(message.contains(averaged), ema_whole, "{message}");
        let on_purpose = "If it was changed on purpose, update or remove its checksums (docs/FORMAT.md)";
        assert_eq!(message.contains(on_purpose), !ema_whole, "{message}");
        for part in [shown.as_str(), "Copy it again if it was copied here. "] {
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
        let advice = "best.folo next to it if that is from the same run (whole, epoch 1)";
        assert_eq!(message.contains(advice), named, "{message}");
    }

    // The longest message leaves room for a path of 160 characters. A longer one cuts off `--weights` before the setting.
    std::fs::write(&last, &zeros).unwrap();
    std::fs::write(&best, &first).unwrap();
    let message = refused(&last);
    let without_path = message.chars().count() - shown.chars().count();
    assert!(without_path + 160 <= folo_api::codes::MAX_MESSAGE_CHARS, "{without_path}: {message}");
    assert!(message.contains("same run") && message.contains(averaged), "{message}");

    // A file of an older FOLO has no checksum, so nothing is checked.
    std::fs::write(&last, &without).unwrap();
    Trainer::resume(&last, data(), TrainOptions::default(), ResumeOverrides::default()).unwrap();
}

/// Training images whose first size lookup puts the file `from` in the place of `to`.
struct Replaces {
    images: Arc<dyn Dataset>,
    files: Mutex<Option<(PathBuf, PathBuf)>>,
}

impl Dataset for Replaces {
    fn len(&self) -> usize {
        self.images.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        self.images.get(index)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.images.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.images.class_names()
    }
    fn split(&self) -> Split {
        self.images.split()
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        if let Some((from, to)) = self.files.lock().unwrap().take() {
            std::fs::rename(from, to).unwrap();
        }
        self.images.image_size(index)
    }
}

/// A local swarm reads the checkpoint, prepares the RAM cache, and builds its workers only then.
#[test]
fn a_checkpoint_replaced_before_the_workers_load_it_is_refused() {
    let dir = TestDir::new("train-checksum-replaced");
    let (last, new) = (dir.join("last.folo"), dir.join("new.folo"));
    let workers = || vec![Device::Cpu; 2];
    let cfg = TrainConfig { epochs: 3, max_time_secs: Some(1e-9), ..small_cfg(OptimizerChoice::Adamw) };
    let mut swarm = LocalSwarmTrainer::new(cfg, workers(), data(), TrainOptions::default()).unwrap();
    swarm.trainers()[0].save_checkpoint(&last).unwrap();
    let start = std::fs::read(&last).unwrap();
    swarm.run().unwrap();
    swarm.trainers()[0].save_checkpoint(&last).unwrap();
    let first = std::fs::read(&last).unwrap();
    let mut zeros = first.clone();
    zeros[first.len() / 2..].fill(0);

    for (content, says) in [
        (&zeros, Some("does not match its checksum")),
        (&start, Some("changed while the run was prepared")),
        (&first, None),
    ] {
        std::fs::write(&last, &first).unwrap();
        std::fs::write(&new, content).unwrap();
        let data = data();
        let files = Mutex::new(Some((new.clone(), last.clone())));
        let data = TrainData { train: Arc::new(Replaces { images: data.train, files }), ..data };
        let opts = TrainOptions { cache: CacheMode::Ram, ..TrainOptions::default() };
        let resumed = LocalSwarmTrainer::resume(&last, workers(), data, opts, ResumeOverrides::default());
        assert!(!new.exists(), "the file was not replaced");
        match says {
            Some(why) => {
                let message = resumed.err().expect("refused").summary();
                assert!(message.contains(why), "{message}");
            }
            None => assert!(resumed.unwrap().trainers().iter().all(|t| t.epochs_completed() == 1)),
        }
    }
}
