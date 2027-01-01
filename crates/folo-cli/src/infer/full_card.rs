//! What `folo predict` and `folo val` suggest when the graphics card has no memory left. Unlike the hint of
//! [`engine_error`](crate::engine::engine_error), it fits the settings of the run.

use folo_vision::predict::f16_unavailable;
use folo_vision::train::resolve_device;

use crate::cli::{InferRuntimeArgs, PrecisionArg};
use crate::output::CliError;

/// The hint for a run in `f32`, taken from its arguments before it starts.
pub(super) struct FullCard {
    device: String,
    /// `None` for a run in `f16` or `int8`.
    hint: Option<String>,
}

impl FullCard {
    pub(super) fn new(rt: &InferRuntimeArgs, batch: u32) -> Self {
        // `--half` and `--precision` exclude each other.
        let half = match rt.precision {
            None if !rt.half => Some("add --half"),
            Some(PrecisionArg::F32) => Some("pass --precision f16"),
            _ => None,
        };
        // A smaller batch comes first, because the run stays in `f32`.
        let batch = if batch > 1 { "lower --batch, " } else { "" };
        let hint = half
            .map(|half| format!("{batch}{half}, lower --imgsz, or use a smaller --model (folo-n, folo-s)"));
        FullCard { device: rt.device.clone(), hint }
    }

    /// Gives the error of a full card this hint, if the card can calculate in `f16`. Other errors stay as they are.
    pub(super) fn explain(self, e: CliError) -> CliError {
        self.explain_if(e, |device| resolve_device(device).is_ok_and(|d| f16_unavailable(d).is_none()))
    }

    fn explain_if(self, e: CliError, computes_f16: impl FnOnce(&str) -> bool) -> CliError {
        match self.hint {
            Some(hint) if e.code == "gpu_out_of_memory" && computes_f16(&self.device) => e.hint(hint),
            _ => e,
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_gpu::GpuError;

    use super::*;
    use crate::cli::{Cli, Command};
    use crate::engine::engine_error;

    const GENERAL: &str = "lower --batch or --imgsz, or use a smaller --model (folo-n, folo-s)";

    /// What the command line of a run sets.
    fn of(command: &str) -> FullCard {
        match Cli::try_parse_from(command.split_whitespace()).unwrap().command {
            Command::Predict(p) => FullCard::new(&p.runtime, p.batch),
            Command::Val(v) => FullCard::new(&v.runtime, v.batch),
            _ => unreachable!(),
        }
    }

    fn error(command: &str, e: GpuError) -> CliError {
        engine_error(command, folo_vision::Error::Core(e.into()))
    }

    fn full(command: &str) -> CliError {
        error(command, GpuError::OutOfMemory("a buffer of 512 MiB".into()))
    }

    #[test]
    fn a_full_card_gets_the_hint_that_fits_the_run() {
        let (predict, val) = ("folo predict --model folo-n a.jpg", "folo val --model folo-n --data d");
        for (command, flags, start) in [
            // One picture at a time: there is no batch to lower.
            (predict, "", "add --half, lower --imgsz, "),
            (predict, "--precision f32", "pass --precision f16, lower --imgsz, "),
            (predict, "--batch 8", "lower --batch, add --half, lower --imgsz, "),
            (val, "", "lower --batch, add --half, lower --imgsz, "),
            (val, "--precision f32 --device gpu:1", "lower --batch, pass --precision f16, lower --imgsz, "),
            (val, "--batch 1", "add --half, lower --imgsz, "),
        ] {
            let run = || of(&format!("{command} {flags}"));
            let e = run().explain_if(full("val"), |_| true);
            let want = format!("{start}or use a smaller --model (folo-n, folo-s)");
            assert_eq!((e.code.as_str(), e.hint), ("gpu_out_of_memory", Some(want)), "{command} {flags}");
            // A card that would run it in f32 all the same.
            let e = run().explain_if(full("val"), |_| false);
            assert_eq!(e.hint.as_deref(), Some(GENERAL), "{command} {flags}");
        }
        for (command, flags) in [
            (predict, "--half"),
            (predict, "--batch 8 --precision f16"),
            (val, "--half"),
            (val, "--precision int8"),
        ] {
            let e = of(&format!("{command} {flags}")).explain_if(full("val"), |_| true);
            assert_eq!(e.hint.as_deref(), Some(GENERAL), "{command} {flags}");
        }
    }

    #[test]
    fn one_buffer_over_the_limit_counts_and_other_errors_stay() {
        let run = || of("folo predict --model folo-n a.jpg --device gpu:1");
        let limit = GpuError::Limit("buffer of 9000 bytes exceeds the device limit (4000 bytes)".into());
        let asked = |device: &str| device == "gpu:1";
        let e = run().explain_if(error("predict", limit), asked);
        assert_eq!(e.code, "gpu_out_of_memory");
        assert!(e.hint.unwrap().starts_with("add --half, "));

        for e in [
            error("predict", GpuError::DeviceLost("driver reset".into())),
            engine_error("predict", folo_vision::Error::Config("--conf must be in 0..=1".into())),
            CliError::new(crate::output::ExitCode::NotFound, "path_not_found", "a.jpg does not exist"),
        ] {
            let (code, message, hint) = (e.code.clone(), e.message.clone(), e.hint.clone());
            let e = run().explain_if(e, |_| panic!("the card does not matter"));
            assert_eq!((e.code, e.message, e.hint), (code, message, hint));
        }
    }

    #[test]
    fn without_a_card_that_runs_f16_the_hint_is_that_of_every_command() {
        for device in ["cpu", "gpu:4000"] {
            let run = of(&format!("folo val --model folo-n --data d --device {device}"));
            assert_eq!(run.explain(full("val")).hint.as_deref(), Some(GENERAL), "{device}");
        }
        for command in ["train", "export", "profile"] {
            assert_eq!(full(command).hint.as_deref(), Some(GENERAL), "{command}");
        }
    }
}
