//! What `folo train` says when a run in `f32` could use mixed precision (`--amp`).

use folo_vision::TrainConfig;

const NOTE: &str = "note: this GPU can also train in mixed precision (--amp). On an RTX 4080 SUPER, folo-n and folo-s at \
                    640 px used about 40% less memory with it and trained faster. --set amp=false turns this note off";

/// The smallest image size with a measured gain in time (docs/BENCHMARKS.md); at 320 px there was none.
const FASTER_FROM: u32 = 640;

/// [`NOTE`] for a new run that `cfg` trains in `f32` although `can_use` says that mixed precision works, unless
/// `--set amp=false` (`sets`) chose that.
pub(super) fn note(
    cfg: &TrainConfig,
    sets: &[String],
    can_use: impl FnOnce() -> bool,
) -> Option<&'static str> {
    let chosen = sets.iter().any(|s| s.split_once('=').is_some_and(|(key, _)| key.trim() == "amp"));
    (!cfg.amp && !chosen && cfg.imgsz >= FASTER_FROM && can_use()).then_some(NOTE)
}

#[cfg(test)]
mod tests {
    use folo_core::Device;
    use folo_vision::model::HeadMode;
    use folo_vision::train::amp_available;

    use super::super::config::{apply_sets, config_of};
    use super::super::tests::parse_train;
    use super::*;

    /// The note of `folo train` with `args`, on a device that can or cannot use mixed precision.
    fn note_of(args: &[&str], can_use: bool) -> Option<&'static str> {
        let args = parse_train(&[&["folo", "train", "--data", "d"][..], args].concat());
        let base = config_of(&args, "run".into(), "d".into(), args.model.clone(), HeadMode::O2m).unwrap();
        note(&apply_sets(base, &args.set).unwrap(), &args.set, || can_use)
    }

    #[test]
    fn the_note_appears_only_where_amp_works_and_helps() {
        let other: [&[&str]; 3] = [&[], &["--imgsz", "1280"], &["--set", "momentum=0.9"]];
        for shown in other {
            assert_eq!(note_of(shown, true), Some(NOTE), "{shown:?}");
        }
        for silent in [["--imgsz", "608"], ["--set", "amp=false"], ["--set", " amp = false"]] {
            assert_eq!(note_of(&silent, true), None, "{silent:?}");
        }
        assert_eq!(note_of(&["--amp"], true), None, "already on");
        assert_eq!(note_of(&[], amp_available(Device::Cpu).is_ok()), None, "the CPU");
    }
}
