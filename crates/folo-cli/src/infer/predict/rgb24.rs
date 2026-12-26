//! Raw RGB24 stdin frame source for `folo predict --stdin-rgb24 <W>x<H>` (with optional `--reset-tags`).

use std::io::{self, Read};
use std::time::Instant;

use folo_data::Image;

use crate::bench::rt_err;
use crate::output::CliError;

use super::stream::{FrameSource, RawFrame, RawFrameData};

/// Streaming frame reader for tightly packed RGB24 frames over stdin.
pub(super) struct Rgb24StdinSource {
    width: u32,
    height: u32,
    tagged: bool,
    frame_bytes: usize,
    source_frame: usize,
    started: Instant,
}

impl Rgb24StdinSource {
    pub(super) fn new(width: u32, height: u32, tagged: bool) -> Self {
        let frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .expect("RGB24 dimensions bounded by parser");
        Self { width, height, tagged, frame_bytes, source_frame: 0, started: Instant::now() }
    }
}

impl FrameSource for Rgb24StdinSource {
    fn next_frame(&mut self, mut pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
        let idx = self.source_frame;
        if pixels.len() != self.frame_bytes {
            pixels = vec![0; self.frame_bytes];
        }
        let Some(reset) = read_rgb24_record(&mut io::stdin().lock(), &mut pixels, self.tagged, idx)? else {
            return Ok(None);
        };
        self.source_frame += 1;
        let timestamp_ms = self.started.elapsed().as_secs_f64() * 1e3;
        let data = RawFrameData::Image(Image { width: self.width, height: self.height, data: pixels });
        Ok(Some(RawFrame { data, source_frame: idx, timestamp_ms, source: "stdin".into(), reset }))
    }
}

/// Reads one RGB24 frame record into `pixels`. Only clean EOF before the start of a record returns `Ok(None)`.
///
/// When `tagged` is true, each record is prefixed by a 1-byte clip reset tag (`0` = continue, `1` = reset).
pub(super) fn read_rgb24_record(
    input: &mut impl Read,
    pixels: &mut [u8],
    tagged: bool,
    source_frame: usize,
) -> Result<Option<bool>, CliError> {
    let read_error = |e| rt_err("io_error", format!("reading RGB24 frame {source_frame} from stdin: {e}"));
    let mut tag = [0u8];
    if tagged {
        loop {
            match input.read_exact(&mut tag) {
                Ok(()) if tag[0] > 1 => {
                    return Err(rt_err(
                        "image_decode_failed",
                        format!(
                            "invalid reset tag {} for RGB24 frame {source_frame}, expected 0 or 1",
                            tag[0]
                        ),
                    ));
                }
                Ok(()) => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(read_error(e)),
            }
        }
    }
    let mut filled = 0usize;
    while filled < pixels.len() {
        match input.read(&mut pixels[filled..]) {
            Ok(0) if filled == 0 && !tagged => return Ok(None),
            Ok(0) => {
                return Err(rt_err(
                    "image_decode_failed",
                    format!(
                        "truncated RGB24 frame {source_frame} on stdin: got {filled} of {} bytes",
                        pixels.len()
                    ),
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(read_error(e)),
        }
    }
    Ok(Some(tag[0] == 1))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::output::ExitCode;

    use super::*;

    #[test]
    fn untagged_and_tagged_rgb24_records_handle_eof_truncation_and_invalid_tags() {
        // Clean untagged two frames + EOF.
        let mut buf = [0u8; 6];
        let mut cur = Cursor::new(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, false, 0).unwrap(), Some(false));
        assert_eq!(buf, [1, 2, 3, 4, 5, 6]);
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, false, 1).unwrap(), Some(false));
        assert_eq!(buf, [7, 8, 9, 10, 11, 12]);
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, false, 2).unwrap(), None);

        // Truncated untagged frame.
        let mut cur = Cursor::new(vec![1, 2, 3, 4]);
        let e = read_rgb24_record(&mut cur, &mut buf, false, 3).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Runtime, "image_decode_failed"));
        assert!(e.message.contains("frame 3") && e.message.contains("4 of 6"), "{}", e.message);

        // Tagged continue + reset + clean EOF.
        let mut cur = Cursor::new(vec![0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]);
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, true, 0).unwrap(), Some(false));
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, true, 1).unwrap(), Some(true));
        assert_eq!(read_rgb24_record(&mut cur, &mut buf, true, 2).unwrap(), None);

        // Invalid reset tag.
        let mut cur = Cursor::new(vec![2, 0, 0, 0, 0, 0, 0]);
        let e = read_rgb24_record(&mut cur, &mut buf, true, 0).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Runtime, "image_decode_failed"));
        assert!(e.message.contains("invalid reset tag 2"), "{}", e.message);

        // EOF immediately after tag byte (0 payload bytes).
        let mut cur = Cursor::new(vec![1]);
        let e = read_rgb24_record(&mut cur, &mut buf, true, 0).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Runtime, "image_decode_failed"));
        assert!(e.message.contains("0 of 6"), "{}", e.message);
    }
}
