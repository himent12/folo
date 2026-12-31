//! The images of `folo predict` and their annotated copies, for models that are not detectors (`crate::task`): the
//! same sources, order, names and `--save` checks.

use std::ops::Range;
use std::path::{Path, PathBuf};

use folo_data::Image;

use super::images::{DecodedChunk, collect_images, decode_chunk};
use super::input::{PredictInput, classify_input, expand_globs, image_record_path};
use super::save::{self, Destination, copy_format};
use super::sidecar::ImageFiles;
use super::{check_pos, check_save_dir, check_save_outside, save_frame};
use crate::bench::usage_err;
use crate::cli::PredictArgs;
use crate::output::CliError;

pub(crate) struct Inputs {
    images: Vec<(PathBuf, PathBuf)>,
    copies: Option<Vec<Destination>>,
}

impl Inputs {
    /// Finds the images of `args.sources`, and names their copies for `--save`. `task` is the model's.
    pub(crate) fn open(args: &mut PredictArgs, task: &str) -> Result<Inputs, CliError> {
        check_pos("predict", "--vid-stride", args.vid_stride as u64)?;
        let limit = args.max_frames.unwrap_or(usize::MAX);
        check_pos("predict", "--max-frames", limit as u64)?;
        check_save_dir(args.save.as_deref())?;
        args.sources = expand_globs(std::mem::take(&mut args.sources))?;
        if !matches!(classify_input(args)?, PredictInput::Images) {
            return Err(usage_err(format!(
                "{task} models read images only, not videos, webcams or streams: those need a detector"
            ))
            .hint("write the frames to image files, or pass images, folders or glob patterns"));
        }
        check_save_outside(args.save.as_deref(), &args.sources)?;
        let found = collect_images(&args.sources)?;
        let plan = |dir| save::plan(dir, &found.paths, args.vid_stride, limit, found.may_have_dangling_links);
        let copies = args.save.as_deref().map(plan).transpose()?;
        let images = found.paths.into_iter().step_by(args.vid_stride).take(limit).collect();
        Ok(Inputs { images, copies })
    }

    pub(crate) fn len(&self) -> usize {
        self.images.len()
    }

    /// Reads some of the images, and says how many milliseconds that took.
    pub(crate) fn decode(&self, range: Range<usize>) -> DecodedChunk {
        decode_chunk(&self.images[range])
    }

    /// Image `i` as records and messages name it.
    pub(crate) fn record_path(&self, i: usize) -> String {
        image_record_path(&self.images[i].0)
    }

    /// With `--save`: draws on image `i`, writes the copy, and returns its path.
    pub(crate) fn save(
        &self,
        i: usize,
        mut image: Image,
        draw: impl FnOnce(&mut Image),
    ) -> Result<Option<&Path>, CliError> {
        let Some(copies) = &self.copies else { return Ok(None) };
        let path = copies[i].output()?;
        draw(&mut image);
        save_frame(&mut image, None, &[], Some((path, copy_format(path))), &ImageFiles::default(), None)?;
        Ok(Some(path))
    }
}
