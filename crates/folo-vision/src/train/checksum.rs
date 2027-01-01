//! Whether the bytes that somebody reads from a checkpoint are the ones that were written (docs/FORMAT.md, Checksum of
//! a checkpoint).

use std::path::Path;

pub use folo_nn::io::Reads;
use folo_nn::io::{FoloFile, ModelFile};

use super::checkpoint::open_named;
use crate::error::Result;
use crate::loss::DistillConfig;

/// [`folo_nn::io::check_weights`], with `path` as FOLO shows it.
pub fn check_weights(path: &Path, file: &FoloFile, reads: Reads) -> Result<()> {
    Ok(folo_nn::io::check_weights(file, reads, folo_api::json::path(path))?)
}

/// [`folo_nn::io::check_start`], with `path` as FOLO shows it.
pub fn check_start(path: &Path, file: &FoloFile, averaged: &str) -> Result<()> {
    Ok(folo_nn::io::check_start(file, folo_api::json::path(path), averaged)?)
}

/// Opens the weights that a new run starts from, and refuses a damaged checkpoint. `load_ema` is
/// [`TrainConfig::transfer_load_ema`](super::TrainConfig::transfer_load_ema): the averaged weights are read then, if the
/// file has them.
pub(super) fn open_start(path: &Path, load_ema: bool) -> Result<ModelFile> {
    let file = open_named(path, "a .folo file")?;
    if load_ema {
        check_weights(path, file.as_folo_file(), Reads::Averaged)?;
    } else {
        check_start(path, file.as_folo_file(), "--set transfer_load_ema=true starts from those")?;
    }
    Ok(file)
}

/// Opens a teacher, and refuses a damaged checkpoint: the student would learn from the damage.
pub(super) fn open_teacher(path: &Path) -> Result<ModelFile> {
    let file = open_named(path, "a .folo file")?;
    check_weights(path, file.as_folo_file(), Reads::Averaged)?;
    Ok(file)
}

/// Refuses a run with a damaged teacher before its images are cached. The teacher is opened and compared again when its
/// model is made.
pub(super) fn check_teachers(distill: Option<&DistillConfig>) -> Result<()> {
    let Some(distill) = distill.filter(|d| d.has_teacher()) else { return Ok(()) };
    super::resolve_teachers(&distill.teacher)?.iter().try_for_each(|path| open_teacher(path).map(drop))
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_nn::io::{
        BestState, CheckpointParts, DATA_CRC_KEY, EMA_CRC_KEY, FileKind, ModelConfig, RngState,
        checkpoint_contents, intact, write_checkpoint,
    };
    use folo_nn::optim::{Sgd, StandardGroups};
    use folo_nn::{DecayKind, EmaState, LrSchedule, ModelEma};
    use folo_test_support::TestDir;
    use serde_json::json;

    use super::*;
    use crate::FoloModel;

    const TRAINED: &str = "backbone.stem.conv.weight";
    const AVERAGED: &str = "ema.backbone.stem.conv.weight";
    /// Integers, which no average holds.
    const INDEX: &str = "backbone.index";

    fn model(seed: u64) -> FoloModel {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 1).unwrap(), &mut Rng::seed(seed)).unwrap();
        m.set_classes(vec!["cat".into()]).unwrap();
        m.set_imgsz(64);
        m
    }

    /// The bytes of a checkpoint, as training writes it to `path`.
    fn checkpoint(path: &Path, averaged: bool, index: bool) -> Vec<u8> {
        let live = model(1);
        let ema = averaged.then(|| ModelEma::new(model(2), &model(2)).unwrap());
        let mut meta = live.metadata().unwrap();
        meta.kind = FileKind::Checkpoint;
        let parts = CheckpointParts {
            model: &live,
            ema: ema.as_ref().map(|e| e as &dyn EmaState),
            optimizer: &Sgd::new(StandardGroups::from_module(&live).into_groups(0.01, 0.9, 0.0)).unwrap(),
            schedule: &LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap(),
            rng: &RngState::default(),
            epoch: 1,
            best: BestState::default(),
            train_config: &json!({"epochs": 1}),
        };
        let mut contents = checkpoint_contents(&meta, &parts).unwrap();
        if index {
            contents.1.push((INDEX.into(), Tensor::from_vec(vec![1i64, 2, 3], [3]).unwrap()));
        }
        write_checkpoint(path, &contents.0, &contents.1).unwrap();
        std::fs::read(path).unwrap()
    }

    /// What [`intact`] says about `bytes` with one bit of the tensor `name` flipped, for the averaged weights and for all.
    fn flipped(bytes: &[u8], name: &str) -> [Option<bool>; 2] {
        let at = FoloFile::from_bytes(bytes.to_vec()).unwrap().info(name).unwrap().offsets.0;
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let mut bytes = bytes.to_vec();
        bytes[data + at] ^= 1;
        answers(bytes)
    }

    fn answers(bytes: Vec<u8>) -> [Option<bool>; 2] {
        let file = FoloFile::from_bytes(bytes).unwrap();
        [Reads::Averaged, Reads::All].map(|reads| intact(&file, reads))
    }

    /// The same file with the first `old` in its header replaced by `new`, which is as long.
    fn replaced(bytes: &[u8], old: &str, new: &str) -> Vec<u8> {
        let at = bytes.windows(old.len()).position(|w| w == old.as_bytes()).unwrap();
        let mut bytes = bytes.to_vec();
        bytes[at..at + old.len()].copy_from_slice(new.as_bytes());
        bytes
    }

    /// The same file without the checksum `key`.
    fn without(bytes: &[u8], key: &str) -> Vec<u8> {
        replaced(bytes, &format!("{key}\\\""), &format!("x{}\\\"", &key[1..]))
    }

    #[test]
    fn the_averaged_weights_count_alone_if_nothing_else_is_read() {
        let (good, bad) = (Some(true), Some(false));
        let dir = TestDir::new("checksum-rule");
        let path = dir.join("last.folo");

        let plain = checkpoint(&path, true, false);
        assert_eq!(answers(plain.clone()), [good, good]);
        assert_eq!(flipped(&plain, TRAINED), [good, bad]);
        assert_eq!(flipped(&plain, AVERAGED), [bad, bad]);
        // Without the value of the averaged weights the one of the whole file answers, and without that nothing does.
        let old = without(&plain, EMA_CRC_KEY);
        assert_eq!(answers(old.clone()), [good, good]);
        assert_eq!(flipped(&old, TRAINED), [bad, bad]);
        assert_eq!(flipped(&without(&old, DATA_CRC_KEY), AVERAGED), [None, None]);
        assert_eq!(flipped(&without(&plain, DATA_CRC_KEY), AVERAGED), [bad, None]);

        // An export takes the integers from the trained weights.
        let index = checkpoint(&path, true, true);
        assert_eq!(answers(index.clone()), [good, good]);
        // The same with floating numbers that no average holds, because training averages F32 and F16 only.
        let kind = |kind| format!(r#""dtype":"{kind}","shape":[3]"#);
        let wide = replaced(&index, &kind("I64"), &kind("F64"));
        assert_eq!(FoloFile::from_bytes(wide.clone()).unwrap().info(INDEX).unwrap().dtype.as_str(), "F64");
        assert_eq!(answers(wide.clone()), [good, good]);
        for (name, bytes) in [INDEX, TRAINED, AVERAGED].into_iter().flat_map(|n| [(n, &index), (n, &wide)]) {
            assert_eq!(flipped(bytes, name), [bad, bad], "{name}");
        }

        let no_average = checkpoint(&path, false, false);
        assert_eq!(answers(no_average.clone()), [good, good]);
        assert_eq!(flipped(&no_average, TRAINED), [bad, bad]);
    }

    #[test]
    fn a_weights_file_passes() {
        let dir = TestDir::new("checksum-weights-file");
        let path = dir.join("step.folo");
        model(1).save(&path).unwrap();
        let file = FoloFile::open(&path).unwrap();
        for reads in [Reads::Averaged, Reads::All] {
            assert_eq!(intact(&file, reads), None);
            check_weights(&path, &file, reads).unwrap();
        }
    }
}
