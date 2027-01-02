//! Diagnostic plots of a training run and an evaluation, drawn in Rust without a plotting library.
//!
//! | Function | File | Shows |
//! |---|---|---|
//! | [`plot_training_results`] | [`RESULTS_FILE`] | losses and validation metrics per epoch |
//! | [`plot_pr_curve`] | [`PR_CURVE_FILE`] | precision against recall, per class and mean |
//! | [`plot_f1_curve`] | [`F1_CURVE_FILE`] | F1 against confidence, with the best threshold |
//! | [`plot_confusion_matrix`] | [`CONFUSION_FILE`], [`CONFUSION_NORMALIZED_FILE`] | predicted against true classes |
//! | [`plot_label_correlogram`] | [`LABELS_FILE`] | classes, box shapes, positions and sizes of a dataset |
//! | [`plot_batch_mosaic`] | `train_batch0.jpg`, `val_batch0_pred.jpg` | images with their boxes |
//! | [`draw_segment_mosaic`] | any | images with masks and boxes |
//! | [`draw_pose_mosaic`] | any | images with skeletons and boxes |
//! | [`draw_obb_mosaic`] | any | images with rotated boxes |
//! | [`draw_classify_grid`] | any | images with their most likely classes, right or wrong |
//!
//! Every function returns an [`Image`]; [`write_plot`] saves one as PNG or JPEG. [`write_eval_plots`] writes the
//! plots of an [`EvalReport`] into a folder and [`write_run_plots`] adds the training results. Nothing here fails on
//! empty or non-finite input: the plot then says what is missing.
//!
//! ```no_run
//! # fn main() -> folo_vision::Result<()> {
//! use folo_vision::{Evaluator, plots};
//!
//! let names = ["person", "car"];
//! let evaluator = Evaluator::new(names.len());
//! // ... evaluator.add_image(&predictions, &truths) for every image ...
//! plots::write_eval_plots("runs/val".as_ref(), &evaluator.compute(), &names)?;
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use folo_data::{Image, ImageFormat};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::metrics::EvalReport;

mod axes;
mod canvas;
mod confusion;
mod curves;
mod font;
mod labels;
mod mosaic;
mod palette;
mod task_mosaic;
#[cfg(test)]
mod tests;

pub use canvas::{Align, Canvas, Rect, Stroke, TextStyle};
pub use confusion::plot_confusion_matrix;
pub use curves::{plot_f1_curve, plot_pr_curve, plot_training_results};
pub use font::Font;
pub use labels::plot_label_correlogram;
pub use mosaic::{BoxOverlay, plot_batch_mosaic};
pub use palette::{Rgb, class_color};
pub use task_mosaic::{
    KeypointOverlay, ObbOverlay, PoseOverlay, SegmentOverlay, draw_classify_grid, draw_obb_mosaic,
    draw_pose_mosaic, draw_segment_mosaic, skeleton_limbs,
};

/// File name of [`plot_training_results`].
pub const RESULTS_FILE: &str = "results.png";
/// File name of [`plot_pr_curve`].
pub const PR_CURVE_FILE: &str = "PR_curve.png";
/// File name of [`plot_f1_curve`].
pub const F1_CURVE_FILE: &str = "F1_curve.png";
/// File name of [`plot_confusion_matrix`] with counts.
pub const CONFUSION_FILE: &str = "confusion_matrix.png";
/// File name of [`plot_confusion_matrix`] with shares of each true class.
pub const CONFUSION_NORMALIZED_FILE: &str = "confusion_matrix_normalized.png";
/// File name of [`plot_label_correlogram`].
pub const LABELS_FILE: &str = "labels.png";

/// JPEG quality of [`write_plot`].
const JPEG_QUALITY: u8 = 92;

pub_structs! {
    /// One epoch of a run, for [`plot_training_results`]. A run's `epoch` events convert into it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct EpochRecord {
        pub epoch: u32 => "Epoch number.",
        pub train_loss: folo_api::Loss => "Mean training losses.",
        pub precision: f32 => "Validation precision.",
        pub recall: f32 => "Validation recall.",
        pub map50: f32 => "Validation mAP at IoU 0.5.",
        pub map50_95: f32 => "Validation mAP over IoU 0.5 to 0.95.",
    }
}

impl From<&folo_api::Epoch> for EpochRecord {
    fn from(e: &folo_api::Epoch) -> Self {
        EpochRecord {
            epoch: e.epoch,
            train_loss: e.train_loss,
            precision: e.val.precision,
            recall: e.val.recall,
            map50: e.val.map50,
            map50_95: e.val.map50_95,
        }
    }
}

/// Saves a plot, replacing `path` in one step so a reader never sees half a file. The extension picks the format:
/// `png`, `jpg` or `jpeg`.
pub fn write_plot(path: &Path, plot: &Image) -> Result<()> {
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    let format = match extension.as_str() {
        "png" => ImageFormat::Png,
        "jpg" | "jpeg" => ImageFormat::Jpeg(JPEG_QUALITY),
        _ => {
            return Err(Error::Config(format!("a plot is a .png or .jpg file, not {}", path.display())));
        }
    };
    let bytes = folo_data::encode(plot, format)?;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = folo_nn::io::temp_path(dir).map_err(|e| Error::io(path, e))?;
    let written = std::fs::write(&tmp, bytes).and_then(|()| folo_nn::io::rename_over(&tmp, path));
    written.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::io(path, e)
    })
}

/// Writes the precision-recall curve, the F1 curve and both confusion matrices of an evaluation into `dir`, which is
/// created if missing. Returns the files. Classes without a name, or with one the fonts cannot show, are
/// shown by index.
pub fn write_eval_plots<S: AsRef<str> + Sync>(
    dir: &Path,
    report: &EvalReport,
    class_names: &[S],
) -> Result<Vec<PathBuf>> {
    write_all(dir, &eval_plots(report, class_names))
}

/// [`write_eval_plots`] for the last evaluation of a run, if there is one, and [`plot_training_results`] for its
/// epochs.
pub fn write_run_plots<S: AsRef<str> + Sync>(
    dir: &Path,
    epochs: &[EpochRecord],
    report: Option<&EvalReport>,
    class_names: &[S],
) -> Result<Vec<PathBuf>> {
    let mut plots: Vec<Named> = vec![(RESULTS_FILE, Box::new(|| plot_training_results(epochs)))];
    plots.extend(report.into_iter().flat_map(|r| eval_plots(r, class_names)));
    write_all(dir, &plots)
}

/// A file name and what draws its plot.
type Named<'a> = (&'static str, Box<dyn Fn() -> Image + Send + Sync + 'a>);

fn eval_plots<'a, S: AsRef<str> + Sync>(report: &'a EvalReport, names: &'a [S]) -> Vec<Named<'a>> {
    vec![
        (PR_CURVE_FILE, Box::new(|| plot_pr_curve(report, names))),
        (F1_CURVE_FILE, Box::new(|| plot_f1_curve(report, names))),
        (CONFUSION_FILE, Box::new(|| plot_confusion_matrix(report, names, false))),
        (CONFUSION_NORMALIZED_FILE, Box::new(|| plot_confusion_matrix(report, names, true))),
    ]
}

/// Creates `dir` if it is missing and checks that [`write_eval_plots`] can write there: that a new file can be created
/// and that no folder has the name of a plot.
pub(crate) fn prepare_eval_dir(dir: &Path) -> Result<()> {
    let created = std::fs::create_dir_all(dir).and_then(|()| folo_nn::io::temp_path(dir));
    created.and_then(std::fs::remove_file).map_err(|e| Error::io(dir, e))?;
    let files =
        [PR_CURVE_FILE, F1_CURVE_FILE, CONFUSION_FILE, CONFUSION_NORMALIZED_FILE].map(|f| dir.join(f));
    match files.into_iter().find(|f| f.is_dir()) {
        Some(taken) => Err(Error::io(taken, std::io::ErrorKind::IsADirectory.into())),
        None => Ok(()),
    }
}

fn write_all(dir: &Path, plots: &[Named]) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
    let write = |(name, draw): &Named| {
        let path = dir.join(name);
        write_plot(&path, &draw()).map(|()| path)
    };
    plots.par_iter().map(write).collect()
}

/// The name of a class, or `class N` when it has none or one the fonts cannot show: two names in another script would
/// look the same.
fn class_name<S: AsRef<str>>(names: &[S], class: u32) -> Cow<'_, str> {
    match names.get(class as usize).map(AsRef::as_ref) {
        Some(name) if !name.trim().is_empty() && font::has_glyphs(name) => Cow::Borrowed(name),
        _ => Cow::Owned(format!("class {class}")),
    }
}
