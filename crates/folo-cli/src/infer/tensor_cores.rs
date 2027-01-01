//! Whether an inference command needs the GPU's tensor cores, and what it says when `f16` runs without them.

use folo_gpu::context::{TENSOR_CORES_NOT_REQUESTED, TENSOR_CORES_TURNED_OFF};

/// What a command needs of the tensor cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Need {
    /// The user asked for them.
    Asked,
    /// Whatever is the default on this GPU, or what `FOLO_GPU_TENSOR_CORES` says.
    Default,
    /// Nothing: `f32` never uses them, so skip enabling them and running their self-test.
    Nothing,
}

impl Need {
    /// Tells the engine, for the GPU it opens next.
    pub(super) fn tell(self) {
        match self {
            Need::Asked => folo_gpu::context::request_tensor_cores(),
            Need::Default => true,
            Need::Nothing => folo_gpu::context::leave_out_tensor_cores(),
        };
    }
}

/// What a run needs with `--tensor-cores` (`asked`), with `f16` asked for (`half`, also where it then falls back to
/// `f32`) and with this value of `FOLO_GPU_TENSOR_CORES`. Any non-blank value counts (blank or whitespace-only counts
/// as unset, matching `folo_gpu::context::parse_switch`), so a misspelled one still gets its note.
pub(super) fn need(asked: bool, half: bool, variable: Option<&str>) -> Need {
    let set = variable.is_some_and(|v| !v.trim().is_empty());
    match (asked, half || set) {
        (true, _) => Need::Asked,
        (false, true) => Need::Default,
        (false, false) => Need::Nothing,
    }
}

/// Opens the device with `open` after `tell` has said what the run needs. A GPU keeps what it was opened with.
pub(super) fn open<T>(need: Need, tell: impl FnOnce(Need), open: impl FnOnce() -> T) -> T {
    tell(need);
    open()
}

/// The stderr note for `f16` inference without tensor cores: the reason where the user asked for them (`asked`), and
/// otherwise only where they should run on this GPU (`can_run`) but did not start, which makes `f16` slower.
pub(super) fn note(asked: bool, status: &str, can_run: impl FnOnce() -> bool) -> Option<String> {
    if asked {
        return Some(format!("note: --tensor-cores: {status}"));
    }
    let chosen = matches!(status, TENSOR_CORES_NOT_REQUESTED | TENSOR_CORES_TURNED_OFF);
    (!chosen && can_run()).then(|| format!("note: f16 runs slower than it could; tensor cores are {status}"))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[test]
    fn only_plain_f32_needs_no_tensor_cores() {
        for blank in [None, Some(""), Some("  "), Some("\t\n")] {
            assert_eq!(need(false, false, blank), Need::Nothing, "{blank:?}");
            assert_eq!(need(false, true, blank), Need::Default, "{blank:?}");
            assert_eq!(need(true, false, blank), Need::Asked, "{blank:?}");
            assert_eq!(need(true, true, blank), Need::Asked, "{blank:?}");
        }
        for set in ["0", "1", "off", "ture", " 0 ", " 1 "] {
            assert_eq!(need(false, false, Some(set)), Need::Default, "{set}");
            assert_eq!(need(false, true, Some(set)), Need::Default, "{set}");
            assert_eq!(need(true, false, Some(set)), Need::Asked, "{set}");
            assert_eq!(need(true, true, Some(set)), Need::Asked, "{set}");
        }
    }

    #[test]
    fn the_engine_is_told_before_the_gpu_opens() {
        for choice in [Need::Nothing, Need::Default, Need::Asked] {
            let steps = RefCell::new(Vec::new());
            let step = |s: String| steps.borrow_mut().push(s);
            let got = open(
                choice,
                |n| step(format!("{n:?}")),
                || {
                    step("open".into());
                    7
                },
            );
            assert_eq!((got, steps.into_inner()), (7, vec![format!("{choice:?}"), "open".to_string()]));
        }
    }

    #[test]
    fn a_failed_start_is_told_from_a_choice() {
        let failed = "off: the tensor-core self-test failed (out of memory)";
        let left_out = folo_gpu::context::TENSOR_CORES_LEFT_OUT;
        for status in [failed, left_out] {
            let text = note(false, status, || true).unwrap();
            assert!(text.starts_with("note: f16 runs slower") && text.ends_with(status), "{text}");
            assert_eq!(note(false, status, || false), None);
        }
        // A GPU without tensor cores is as fast as it gets, and these two were chosen.
        assert_eq!(note(false, "off: the GPU has no cooperative matrices", || false), None);
        for chosen in [TENSOR_CORES_NOT_REQUESTED, TENSOR_CORES_TURNED_OFF] {
            assert_eq!(note(false, chosen, || true), None);
        }
        for status in [failed, TENSOR_CORES_TURNED_OFF, left_out] {
            let asked = note(true, status, || false);
            assert_eq!(asked, Some(format!("note: --tensor-cores: {status}")));
        }
    }
}
