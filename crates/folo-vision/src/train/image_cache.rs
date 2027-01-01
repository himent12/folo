//! What a run says about its disk cache of training images ([`super::TrainOptions::cache`]).

use folo_api::LogLevel;
use folo_data::disk_cache::{DISK_CACHE_SPARE, DiskCacheStats};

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
            "not files, or too large: JPEGs that decode faster than they are read in full size, and images above 128 MiB"
        };
        let mut level = LogLevel::Info;
        let mut state = if need.images == 0 {
            level = LogLevel::Warn;
            format!("keeps none of the training images: they are {why}")
        } else if let Some(limit) = need.limit.filter(|_| !need.fits()) {
            level = LogLevel::Warn;
            self.disk_cache_warned.room = true;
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

    /// Warns, once each, if images could not be written and if there is no room for more.
    pub(super) fn check_disk_cache(&mut self) {
        let Some(cache) = self.loader.disk_cache() else { return };
        for problem in self.disk_cache_warned.news(cache.stats()) {
            let line = format!("disk cache {}: {problem}", cache.dir().display());
            self.emitter.log(LogLevel::Warn, line);
        }
    }

    /// The same once nothing loads images for the run any more, after the last of them is written.
    pub(super) fn finish_disk_cache(&mut self) {
        self.loader.flush_disk_cache();
        self.check_disk_cache();
    }
}

/// The problems that the log has told of.
#[derive(Default)]
pub(super) struct Warned {
    room: bool,
    write: bool,
}

impl Warned {
    fn news(&mut self, stats: DiskCacheStats) -> Vec<String> {
        let mut news = Vec::new();
        if stats.write_errors > 0 && !std::mem::replace(&mut self.write, true) {
            news.push(format!(
                "{} images could not be written so far, so they are decoded again; check the free space and the \
                 permissions of the folder",
                stats.write_errors
            ));
        }
        if stats.no_room > 0 && !std::mem::replace(&mut self.room, true) {
            news.push(format!(
                "there is no room for more images, because {} of the drive stay free; those it does not hold are decoded \
                 in every epoch",
                size(DISK_CACHE_SPARE)
            ));
        }
        news
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_problem_is_told_once() {
        let mut warned = Warned::default();
        let mut stats = DiskCacheStats::default();
        assert!(warned.news(stats).is_empty());
        stats.no_room = 3;
        let room = warned.news(stats);
        assert!(room.len() == 1 && room[0].contains("no room for more images, because 10.0 GiB"), "{room:?}");
        (stats.no_room, stats.write_errors) = (4, 2);
        let write = warned.news(stats);
        assert!(write.len() == 1 && write[0].starts_with("2 images could not be written"), "{write:?}");
        stats.write_errors = 5;
        assert!(warned.news(stats).is_empty());
    }
}
