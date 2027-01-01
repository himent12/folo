//! What `folo train` says when a run in `f32` could use mixed precision (`--amp`).

use folo_vision::TrainConfig;

const NOTE: &str = "note: this GPU can also train in mixed precision (--amp). On an RTX 4080 SUPER, folo-n and folo-s at \
                    640 px used about 40% less memory with it and trained faster. --set amp=false turns this note off";

/// The smallest image size with a measured gain in time (docs/BENCHMARKS.md); at 320 px there was none.
const FASTER_FROM: u32 = 640;

/// [`NOTE`] for a new run that `cfg` trains in `f32` although `can_use` says that mixed precision works, unless
/// `--set amp=...` (`sets`) chose that.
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
    use folo_vision::train::amp_available;

    use super::*;

    #[test]
    fn the_note_appears_only_where_amp_works_and_helps() {
        let cfg = |imgsz, amp| TrainConfig { imgsz, amp, ..TrainConfig::default() };
        let other = ["momentum=0.9".to_string()];
        for size in [640, 1280] {
            assert_eq!(note(&cfg(size, false), &other, || true), Some(NOTE), "{size}");
        }
        assert_eq!(note(&cfg(640, true), &[], || true), None, "already on");
        assert_eq!(note(&cfg(608, false), &[], || true), None, "no gain in time");
        for set in ["amp=false", " amp = false"] {
            assert_eq!(note(&cfg(640, false), &[set.to_string()], || true), None, "turned off: {set}");
        }
        assert_eq!(note(&cfg(640, false), &[], || amp_available(Device::Cpu).is_ok()), None, "the CPU");
    }
}
