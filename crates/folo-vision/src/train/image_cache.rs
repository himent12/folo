//! What a run says about its disk cache of training images ([`super::TrainOptions::cache`]).

use folo_api::LogLevel;
use folo_data::disk_cache::DISK_CACHE_SPARE;

use super::Trainer;

fn size(bytes: u64) -> String {
    match bytes as f64 / (1u64 << 20) as f64 {
        mib if mib < 1024.0 => format!("{mib:.0} MiB"),
        mib => format!("{:.1} GiB", mib / 1024.0),
    }
}

impl Trainer {
    /// Says where the cache is and what it will take, and warns when it cannot hold the training images.
    pub(super) fn log_disk_cache(&mut self) {
        let (Some(cache), Some(need)) = (self.loader.disk_cache(), self.loader.disk_cache_need()) else {
            return;
        };
        let side = cache.options().max_side;
        let kept = side.map_or("in full size".into(), |side| format!("at up to {side} px"));
        let images = format!("{} training images {kept}", need.images);
        let others = self.data.train.len() as u64 - need.images;
        let why = if side.is_some() {
            "not files"
        } else {
            "not files, or large JPEGs, which are faster to decode than to read in full size"
        };
        let mut level = LogLevel::Info;
        let mut state = if need.images == 0 {
            level = LogLevel::Warn;
            format!("keeps none of the training images: they are {why}")
        } else if let Some(limit) = need.limit.filter(|_| !need.fits()) {
            level = LogLevel::Warn;
            format!(
                "{images} need {}, but it can take only {} and leave {} of the drive free; the rest is decoded in every epoch",
                size(need.bytes),
                size(limit),
                size(DISK_CACHE_SPARE)
            )
        } else if need.missing_bytes == 0 {
            format!("holds all {images} ({})", size(need.bytes))
        } else {
            format!(
                "holds {} of {images}; this run adds the rest ({})",
                need.stored,
                size(need.missing_bytes)
            )
        };
        if need.images > 0 && others > 0 {
            state += &format!("; {others} others are decoded in every epoch, because they are {why}");
        }
        let line = format!("disk cache {}: {state}", cache.dir().display());
        self.emitter.log(level, line);
    }

    /// Warns once if images could not be written.
    pub(super) fn warn_of_disk_cache_errors(&mut self) {
        let Some(cache) = self.loader.disk_cache().filter(|_| !self.disk_cache_warned) else { return };
        let failed = cache.stats().write_errors;
        if failed > 0 {
            let line = format!(
                "disk cache {}: {failed} images could not be written so far, so they are decoded again; check the free \
                 space and the permissions of the folder",
                cache.dir().display()
            );
            self.emitter.log(LogLevel::Warn, line);
            self.disk_cache_warned = true;
        }
    }
}
