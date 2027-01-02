//! A run's `log.jsonl`: which bytes hold which lines, so that a page of a long log is read without the rest of it.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use folo_api::{LogLevel, LogLine, RunLogs};
use serde::Deserialize;

use crate::store::LogsQuery;
use crate::util::lock_m;

use super::follow::{Follow, READ_BYTES, trim_line};

/// Most line positions kept per run (32 KiB). A longer log keeps every second one, and so on.
const MAX_MARKS: usize = 4096;
/// Lines from one kept position to the next, until a log has more than [`MAX_MARKS`] of them.
const FIRST_STRIDE: u64 = 64;

/// The parts of a [`LogLine`], checked without copying them.
#[derive(Deserialize)]
struct LogLineCheck<'a> {
    #[serde(borrow, rename = "t")]
    _t: Cow<'a, str>,
    #[serde(rename = "level")]
    _level: LogLevel,
    #[serde(borrow, rename = "message")]
    _message: Cow<'a, str>,
}

crate::util::delegate_methods! {
    fn is_log_line(line: &[u8]) -> bool => !line.is_empty() && serde_json::from_slice::<LogLineCheck<'_>>(line).is_ok();
}

/// The log lines of a file read so far: how many, and where every `stride`-th one starts. Lines that are not log lines
/// (blank, or torn by a crash) are not counted.
pub(super) struct LogIndex {
    follow: Follow,
    lines: u64,
    stride: u64,
    marks: Vec<u64>,
    #[cfg(test)]
    pub(super) full_reads: u64,
}

impl Default for LogIndex {
    fn default() -> LogIndex {
        LogIndex {
            follow: Follow::default(),
            lines: 0,
            stride: FIRST_STRIDE,
            marks: Vec::new(),
            #[cfg(test)]
            full_reads: 0,
        }
    }
}

/// Where the lines of an answer are.
struct Page {
    /// Position of the first line to look at, and how many log lines to pass over from there.
    from: u64,
    skip: u64,
    /// End of the complete lines the index knows.
    end: u64,
    /// Log lines to return before `end`.
    take: usize,
    /// The unfinished last line, when it belongs to the answer.
    last: Option<LogLine>,
    total: u64,
}

impl LogIndex {
    fn reset(&mut self) {
        (self.follow, self.lines, self.stride) = (Follow::default(), 0, FIRST_STRIDE);
        self.marks.clear();
    }

    fn count(&mut self, at: u64, line: &[u8]) {
        if !is_log_line(line) {
            return;
        }
        if self.lines.is_multiple_of(self.stride) {
            if self.marks.len() == MAX_MARKS {
                let mut i = 0;
                self.marks.retain(|_| {
                    i += 1;
                    i % 2 == 1
                });
                self.stride *= 2;
            }
            // The line after a full table starts a double stride too, so it gets a mark in either case.
            self.marks.push(at);
        }
        self.lines += 1;
    }

    /// Reads what `file` has new and finds the lines `q` asks for.
    fn page(&mut self, file: &mut File, q: &LogsQuery) -> std::io::Result<Page> {
        let meta = file.metadata()?;
        if !self.follow.holds(file, &meta) {
            self.reset();
            #[cfg(test)]
            {
                self.full_reads += 1;
            }
        }
        let mut follow = std::mem::take(&mut self.follow);
        let unfinished = follow.read_new(file, &meta, |at, line| self.count(at, line));
        self.follow = follow;
        // A complete line whose ending is missing counts, as it does in a file that ends without one.
        let last = unfinished.and_then(|line| serde_json::from_slice::<LogLine>(trim_line(&line)).ok());
        let total = self.lines + u64::from(last.is_some());
        let limit = q.limit as u64;
        let first = q.after.unwrap_or(total.saturating_sub(limit));
        let until = first.saturating_add(limit);
        let take = until.min(self.lines).saturating_sub(first);
        let from = if take > 0 { self.marks[(first / self.stride) as usize] } else { 0 };
        Ok(Page {
            from,
            skip: first % self.stride,
            end: self.follow.offset(),
            take: take as usize,
            last: last.filter(|_| first <= self.lines && self.lines < until),
            total,
        })
    }
}

/// The log lines of `path` that `q` asks for. `index` is locked while it catches up with the file, not while the answer
/// is read.
pub(super) fn read_logs(index: &Mutex<LogIndex>, path: &Path, q: &LogsQuery) -> RunLogs {
    let read = || -> std::io::Result<RunLogs> {
        let mut file = File::open(path)?;
        let page = lock_m(index).page(&mut file, q)?;
        let mut lines = Vec::with_capacity(page.take + usize::from(page.last.is_some()));
        if page.take > 0 {
            file.seek(SeekFrom::Start(page.from))?;
            let (mut reader, mut buf) = (BufReader::with_capacity(READ_BYTES, file), Vec::new());
            let (mut at, mut skip) = (page.from, page.skip);
            while at < page.end && lines.len() < page.take {
                buf.clear();
                let Ok(n @ 1..) = reader.read_until(b'\n', &mut buf) else { break };
                at += n as u64;
                let line = trim_line(&buf);
                if skip > 0 {
                    skip -= u64::from(is_log_line(line));
                } else if !line.is_empty()
                    && let Ok(line) = serde_json::from_slice(line)
                {
                    lines.push(line);
                }
            }
        }
        lines.extend(page.last);
        Ok(RunLogs { lines, total: page.total })
    };
    read().unwrap_or_else(|_| {
        lock_m(index).reset();
        RunLogs { lines: Vec::new(), total: 0 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::Rng;
    use folo_test_support::TestDir;
    use std::io::Write;

    crate::util::delegate_methods! {
        fn line(i: u64) -> String => format!(r#"{{"t":"2026-01-01T00:00:00Z","level":"info","message":"line \"{i}\""}}"#);
        fn append(path: &Path, text: &str) => std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap().write_all(text.as_bytes()).unwrap();
    }

    /// What `/logs` answers by its definition: parse the whole file, then select.
    fn whole_file(path: &Path, q: &LogsQuery) -> RunLogs {
        q.select(
            std::fs::read(path)
                .unwrap_or_default()
                .split(|b| *b == b'\n')
                .filter_map(|l| serde_json::from_slice(trim_line(l)).ok())
                .collect(),
        )
    }

    #[test]
    fn pages_match_a_full_read_while_the_log_grows() {
        let dir = TestDir::new("logs-index-model");
        let (path, index, mut rng) = (dir.join("log.jsonl"), Mutex::new(LogIndex::default()), Rng::new(7));
        let mut i = 0;
        append(&path, &(line(i) + "\n"));
        for round in 0..60 {
            let mut text = String::new();
            for _ in 0..rng.below(40) {
                i += 1;
                match rng.below(12) {
                    0 => text.push('\n'),
                    1 => text.push_str("{\"t\":\"torn\n"),
                    2 => text.push_str(&format!("{}\r\n", line(i))),
                    3 => text.push_str("{\"t\":1,\"level\":\"info\",\"message\":\"not a time\"}\n"),
                    _ => text.push_str(&format!("{}\n", line(i))),
                }
            }
            // A line still being written: half of it, all but its ending, then the rest.
            match round % 3 {
                0 => text.push_str(&line(i)[..20]),
                1 => text.push_str(&format!("\n{}", line(i))),
                _ => text.push('\n'),
            }
            append(&path, &text);
            for _ in 0..6 {
                let after = (rng.below(3) > 0).then(|| rng.below(i + 5));
                let q = LogsQuery { limit: [0, 1, 3, 64, 5000][rng.below(5) as usize], after };
                assert_eq!(read_logs(&index, &path, &q), whole_file(&path, &q), "round {round}: {q:?}");
            }
        }
        assert_eq!(lock_m(&index).full_reads, 1);
    }

    #[test]
    fn a_long_log_keeps_a_bounded_index() {
        let (mut index, text) = (LogIndex::default(), line(1));
        let lines = 5 * MAX_MARKS as u64 * FIRST_STRIDE / 2 + 1;
        for i in 0..lines {
            index.count(i * 100, text.as_bytes());
        }
        assert_eq!((index.lines, index.stride), (lines, 4 * FIRST_STRIDE));
        assert_eq!(index.marks.len() as u64, lines.div_ceil(index.stride));
        assert!(index.marks.len() <= MAX_MARKS && index.marks.capacity() <= MAX_MARKS);
        assert!(index.marks.iter().zip(0..).all(|(&at, i)| at == i * index.stride * 100));
    }

    #[test]
    fn pages_stay_right_after_a_full_index_keeps_every_second_position() {
        let dir = TestDir::new("logs-index-full");
        let (path, index) = (dir.join("log.jsonl"), Mutex::new(LogIndex::default()));
        let full = MAX_MARKS as u64 * FIRST_STRIDE;
        std::fs::write(&path, (0..full + 100).map(|i| line(i) + "\n").collect::<String>()).unwrap();
        for after in [0, 63, 64, 127, 128, full / 2 + 65, full - 1, full, full + 98] {
            let got = read_logs(&index, &path, &LogsQuery { limit: 2, after: Some(after) });
            let messages: Vec<_> = got.lines.iter().map(|l| &*l.message).collect();
            let want = [after, after + 1].map(|i| format!("line \"{i}\""));
            assert_eq!((got.total, messages), (full + 100, want.iter().map(|m| &**m).collect()), "{after}");
        }
        let index = lock_m(&index);
        assert_eq!((index.stride, index.full_reads), (2 * FIRST_STRIDE, 1));
    }

    #[test]
    fn a_replaced_or_missing_log_is_read_again_from_its_start() {
        let dir = TestDir::new("logs-index-replaced");
        let (path, index) = (dir.join("log.jsonl"), Mutex::new(LogIndex::default()));
        let last = |n| read_logs(&index, &path, &LogsQuery::last(n));
        assert_eq!(last(5).total, 0);
        for lines in [40u64, 300, 7] {
            // Longer, then shorter than before: neither may be taken for more of the same log.
            std::fs::write(&path, (0..lines).map(|i| line(i + lines * 1000) + "\n").collect::<String>())
                .unwrap();
            let got = last(1);
            assert_eq!(
                (got.total, &got.lines[0].message),
                (lines, &format!("line \"{}\"", lines * 1001 - 1))
            );
        }
        assert_eq!(lock_m(&index).full_reads, 3);
        // A longer file with the same first and last bytes, renamed over the log: line 30 takes the room of two.
        let mut lines: Vec<_> = (100..300).map(|i| line(i) + "\n").collect();
        std::fs::write(&path, lines.concat()).unwrap();
        let page = || read_logs(&index, &path, &LogsQuery { limit: 1, after: Some(64) });
        assert_eq!((page().total, &*page().lines[0].message), (200, "line \"164\""));
        let room = lines.remove(31).len();
        lines[30].insert_str(line(130).len(), &" ".repeat(room));
        lines.push(line(300) + "\n");
        let new = dir.join("new.jsonl");
        std::fs::write(&new, lines.concat()).unwrap();
        std::fs::rename(&new, &path).unwrap();
        assert_eq!((page().total, &*page().lines[0].message), (200, "line \"165\""));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(last(5).total, 0);
        append(&path, &(line(1) + "\n"));
        assert_eq!(last(5).total, 1);
    }
}
