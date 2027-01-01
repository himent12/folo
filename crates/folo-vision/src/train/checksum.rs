//! Whether the bytes that somebody reads from a checkpoint are the ones that were written (docs/FORMAT.md, Checksum of
//! a checkpoint).

use std::path::Path;

use folo_nn::io::safetensors::FileDType;
use folo_nn::io::{DATA_CRC_KEY, EMA_CRC_KEY, FoloFile, ModelFile, Namespace};

use super::checkpoint::open_named;
use crate::error::{Error, Result};

/// The part of a checkpoint that somebody reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reads {
    /// What an export or a teacher takes: the averaged weights, or the trained ones of a checkpoint without them.
    Averaged,
    /// Anything more, such as the trained weights of a checkpoint that has averaged ones too.
    All,
}

/// Whether what `reads` needs of `file` is what was written. `None` if the file has no checksum.
fn intact(file: &FoloFile, reads: Reads) -> Option<bool> {
    let train = &file.checkpoint()?.train;
    let written = |key: &str| train.get(key)?.as_u64();
    // An average exists only of floating tensors, so an export takes the others from the trained weights.
    let averaged = reads == Reads::Averaged
        && file.has_ema()
        && !file.tensor_infos().iter().any(|t| {
            let floating =
                matches!(t.dtype, FileDType::F64 | FileDType::F32 | FileDType::F16 | FileDType::BF16);
            !floating && Namespace::of(&t.name) == Namespace::Model
        });
    if averaged && let Some(ema) = written(EMA_CRC_KEY) {
        return Some(file.ema_crc32().map(u64::from) == Some(ema));
    }
    Some(written(DATA_CRC_KEY)? == u64::from(file.data_crc32()))
}

/// Refuses a damaged checkpoint before its weights go into a new file or another model. The damage would go along, and
/// nothing would show it later: a weights file has no checksum, and inference does not compare the one of a checkpoint. A
/// file without one passes.
pub fn check_weights(path: &Path, file: &FoloFile, reads: Reads) -> Result<()> {
    check(path, file, reads, "")
}

/// Refuses a damaged checkpoint before a run starts from its trained weights. Such a start looks like a good one: every
/// tensor has the right name and shape. If the averaged weights are whole, the message has `averaged` too, which says how
/// to start from those. A file without a checksum passes.
pub fn check_start(path: &Path, file: &FoloFile, averaged: &str) -> Result<()> {
    check(path, file, Reads::All, averaged)
}

fn check(path: &Path, file: &FoloFile, reads: Reads, averaged: &str) -> Result<()> {
    if intact(file, reads) != Some(false) {
        return Ok(());
    }
    // `Error::summary` cuts off the end if the path is long, so the way out comes before the note about other tools.
    let way_out = if !averaged.is_empty() && intact(file, Reads::Averaged) == Some(true) {
        format!("Its averaged weights are whole: {averaged}. ")
    } else {
        String::new()
    };
    Err(Error::Nn(folo_nn::Error::Load(format!(
        "{} does not match its checksum: it is damaged, or another tool changed it. Copy it again if it was copied \
         here. {way_out}A tool that changes a checkpoint has to update or remove its checksums (docs/FORMAT.md)",
        folo_api::json::path(path)
    ))))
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

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_nn::io::{
        BestState, CheckpointParts, FileKind, ModelConfig, RngState, checkpoint_contents, write_checkpoint,
    };
    use folo_nn::optim::{Sgd, StandardGroups};
    use folo_nn::{DecayKind, EmaState, LrSchedule, ModelEma};
    use folo_test_support::TestDir;
    use serde_json::json;

    use super::*;
    use crate::FoloModel;

    const TRAINED: &str = "backbone.stem.conv.weight";
    const AVERAGED: &str = "ema.backbone.stem.conv.weight";
    const OPTIMIZER: &str = "optim.backbone.stem.conv.weight.momentum_buffer";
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

    /// `bytes` with one bit of the tensor `name` flipped.
    fn flip(bytes: &[u8], name: &str) -> Vec<u8> {
        let at = FoloFile::from_bytes(bytes.to_vec()).unwrap().info(name).unwrap().offsets.0;
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let mut bytes = bytes.to_vec();
        bytes[data + at] ^= 1;
        bytes
    }

    /// What [`intact`] says about such bytes, for the averaged weights and for all.
    fn flipped(bytes: &[u8], name: &str) -> [Option<bool>; 2] {
        answers(flip(bytes, name))
    }

    fn answers(bytes: Vec<u8>) -> [Option<bool>; 2] {
        let file = FoloFile::from_bytes(bytes).unwrap();
        [Reads::Averaged, Reads::All].map(|reads| intact(&file, reads))
    }

    /// The same file without the checksum `key`.
    fn without(bytes: &[u8], key: &str) -> Vec<u8> {
        let key = format!("{key}\\\"");
        let at = bytes.windows(key.len()).position(|w| w == key.as_bytes()).unwrap();
        let mut bytes = bytes.to_vec();
        bytes[at] = b'x';
        bytes
    }

    #[test]
    fn the_averaged_weights_count_alone_if_nothing_else_is_read() {
        let (good, bad) = (Some(true), Some(false));
        let dir = TestDir::new("checksum-rule");
        let path = dir.join("last.folo");

        let plain = checkpoint(&path, true, false);
        assert_eq!(answers(plain.clone()), [good, good]);
        assert_eq!(flipped(&plain, TRAINED), [good, bad]);
        assert_eq!(flipped(&plain, OPTIMIZER), [good, bad]);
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
        for name in [INDEX, TRAINED, AVERAGED] {
            assert_eq!(flipped(&index, name), [bad, bad], "{name}");
        }

        let no_average = checkpoint(&path, false, false);
        assert_eq!(answers(no_average.clone()), [good, good]);
        assert_eq!(flipped(&no_average, TRAINED), [bad, bad]);
        // The checksum of the whole file is the only one then. The message names the file, as the weights can be good.
        let damaged = FoloFile::from_bytes(flip(&no_average, OPTIMIZER)).unwrap();
        let error = check_weights(&path, &damaged, Reads::Averaged).unwrap_err().to_string();
        assert!(error.contains("last.folo does not match its checksum: it is damaged, or"), "{error}");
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
