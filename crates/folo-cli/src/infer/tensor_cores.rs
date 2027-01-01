//! What `folo` says when `f16` inference runs without the GPU's tensor cores.

use folo_gpu::context::{TENSOR_CORES_NOT_REQUESTED, TENSOR_CORES_TURNED_OFF};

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
    use super::*;

    #[test]
    fn a_failed_start_is_told_from_a_choice() {
        let failed = "off: the tensor-core self-test failed (out of memory)";
        let text = note(false, failed, || true).unwrap();
        assert!(text.starts_with("note: f16 runs slower") && text.ends_with(failed), "{text}");
        // A GPU without tensor cores is as fast as it gets, and these two were chosen.
        assert_eq!(note(false, "off: the GPU has no cooperative matrices", || false), None);
        for chosen in [TENSOR_CORES_NOT_REQUESTED, TENSOR_CORES_TURNED_OFF] {
            assert_eq!(note(false, chosen, || true), None);
        }
        for status in [failed, TENSOR_CORES_TURNED_OFF] {
            let asked = note(true, status, || false);
            assert_eq!(asked, Some(format!("note: --tensor-cores: {status}")));
        }
    }
}
