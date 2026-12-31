use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

use folo_api::{Epoch, LogLevel, Loss, StatusEvent, ValMetrics};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::super::tests::{StopAfter, micro};
use super::super::{ResumeOverrides, TrainOptions};
use super::webhook::Address;
use super::*;
use crate::error::Error;

fn run_info(completed: u32) -> RunInfo {
    RunInfo { name: "demo".into(), arch: "folo-n".into(), epochs: 5, completed_epochs: completed }
}

const NO_LOSS: Loss = Loss { box_: 0.0, cls: 0.0, dfl: 0.0, total: 0.0 };

fn no_metrics() -> ValMetrics {
    let per_class = Vec::new();
    ValMetrics { map50: 0.0, map50_95: 0.0, precision: 0.0, recall: 0.0, per_class, best_f1_conf: None }
}

/// Epoch `n` with a different value in every field.
fn feed(t: &mut dyn TrainTracker, n: u32, elapsed_s: f64) -> Result<()> {
    let v = n as f32;
    let train = Loss { box_: v + 0.1, cls: v + 0.2, dfl: v + 0.3, total: 0.0 };
    let val = ValMetrics { map50_95: 0.4, map50: 0.5, precision: 0.6, recall: 0.7, ..no_metrics() };
    t.epoch_ended(&EpochInfo { epoch: n, elapsed_s, train: &train, val: &val, lr: &[0.01, 0.002] })
}

const HEADER: &str = "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision,metrics/recall,\
                      metrics/mAP50,metrics/mAP50-95,lr/pg0,lr/pg1";

#[test]
fn csv_has_the_yolo_columns_and_continues_after_a_resume() {
    let dir = TestDir::new("tracker-csv");
    let path = dir.join("results.csv");
    let read = || std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, "left over from another run\n").unwrap();
    let mut t = CsvTracker::new(&path);
    t.run_started(&run_info(0)).unwrap();
    for n in 1..=3 {
        feed(&mut t, n, f64::from(n) * 1.5).unwrap();
    }
    let rows = [
        "1,1.5,1.1,1.2,1.3,0.6,0.7,0.5,0.4,0.01,0.002\n",
        "2,3,2.1,2.2,2.3,0.6,0.7,0.5,0.4,0.01,0.002\n",
        "3,4.5,3.1,3.2,3.3,0.6,0.7,0.5,0.4,0.01,0.002\n",
    ];
    assert_eq!(read(), format!("{HEADER}\n{}", rows.concat()));

    // A resume from epoch 2 drops the third row and one that was cut off. Its time continues.
    std::fs::write(&path, read() + "2,99").unwrap();
    let mut t = CsvTracker::new(&path);
    t.run_started(&run_info(2)).unwrap();
    assert_eq!(read(), format!("{HEADER}\n{}{}", rows[0], rows[1]));
    feed(&mut t, 3, 2.25).unwrap();
    assert_eq!(read(), format!("{HEADER}\n{}{}{}", rows[0], rows[1], rows[2].replace("4.5", "5.25")));

    // Other columns would make a broken table.
    std::fs::write(&path, "epoch,time,loss\n1,2,3\n").unwrap();
    let mut t = CsvTracker::new(&path);
    t.run_started(&run_info(1)).unwrap();
    assert!(feed(&mut t, 2, 1.0).unwrap_err().to_string().contains("other columns"));
    assert_eq!(read(), "epoch,time,loss\n1,2,3\n");
}

#[test]
fn csv_keeps_rows_it_could_not_write() {
    let dir = TestDir::new("tracker-csv-late");
    let path = dir.join("later/results.csv");
    let mut t = CsvTracker::new(&path);
    t.run_started(&run_info(0)).unwrap();
    assert!(feed(&mut t, 1, 1.0).is_err() && feed(&mut t, 2, 2.0).is_err());
    std::fs::create_dir(dir.join("later")).unwrap();
    feed(&mut t, 3, 3.0).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let first: Vec<&str> = text.lines().map(|l| l.split(',').next().unwrap()).collect();
    assert_eq!(first, ["epoch", "1", "2", "3"]);

    // The last epoch has no next one, so the end of the run tries again.
    std::fs::rename(dir.join("later"), dir.join("away")).unwrap();
    assert!(feed(&mut t, 4, 4.0).is_err());
    std::fs::rename(dir.join("away"), dir.join("later")).unwrap();
    t.run_ended(&DONE).unwrap();
    assert!(std::fs::read_to_string(&path).unwrap().lines().last().unwrap().starts_with("4,4,"));
}

/// Make `path` unreadable and unwritable, on every system: a directory is in its place. Returns the undo.
fn block(path: &Path) -> impl FnOnce() + use<> {
    let (path, away) = (path.to_path_buf(), path.with_extension("away"));
    let existed = std::fs::rename(&path, &away).is_ok();
    std::fs::create_dir(&path).unwrap();
    move || {
        std::fs::remove_dir(&path).unwrap();
        if existed {
            std::fs::rename(&away, &path).unwrap();
        }
    }
}

#[test]
fn csv_sorts_out_old_rows_later_if_it_cannot_at_the_start() {
    let dir = TestDir::new("tracker-csv-blocked");
    let path = dir.join("results.csv");
    let cells = |n: u32| format!("{n}.1,{n}.2,{n}.3,0.6,0.7,0.5,0.4,0.01,0.002\n");
    for (completed, kept, times) in
        [(1, format!("1,1.5,{}", cells(1)), ["2.5", "3.5"]), (0, String::new(), ["1", "2"])]
    {
        let mut t = CsvTracker::new(&path);
        t.run_started(&run_info(0)).unwrap();
        feed(&mut t, 1, 1.5).unwrap();
        feed(&mut t, 2, 3.0).unwrap();
        let old = std::fs::read_to_string(&path).unwrap();

        let unblock = block(&path);
        let mut t = CsvTracker::new(&path);
        assert!(t.run_started(&run_info(completed)).is_err());
        assert!(feed(&mut t, completed + 1, 1.0).is_err());
        unblock();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), old, "a failed start loses nothing");
        feed(&mut t, completed + 2, 2.0).unwrap();
        let new: String = (1..)
            .zip(times)
            .map(|(i, s)| format!("{},{s},{}", completed + i, cells(completed + i)))
            .collect();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{HEADER}\n{kept}{new}"));
    }
    assert_eq!(files(&dir), ["results.csv"], "no temporary file is left");
}

/// The same with a real lock, as a spreadsheet program holds it.
#[cfg(windows)]
#[test]
fn csv_waits_for_a_locked_file() {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = TestDir::new("tracker-csv-lock");
    let path = dir.join("results.csv");
    let mut t = CsvTracker::new(&path);
    t.run_started(&run_info(0)).unwrap();
    feed(&mut t, 1, 1.0).unwrap();
    feed(&mut t, 2, 2.0).unwrap();
    let lock = std::fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
    let mut t = CsvTracker::new(&path);
    assert!(t.run_started(&run_info(1)).is_err());
    drop(lock);
    feed(&mut t, 2, 5.0).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let start: Vec<String> =
        text.lines().map(|l| l.split(',').take(2).collect::<Vec<_>>().join(",")).collect();
    assert_eq!(start, ["epoch,time", "1,1", "2,6"]);
}

/// CRC-32C bit by bit, independent of the table in the tracker.
fn slow_crc32c(data: &[u8]) -> u32 {
    let mut c = u32::MAX;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0x82f6_3b78 } else { c >> 1 };
        }
    }
    !c
}

/// Split TFRecords, checking both checksums of each.
fn records(mut data: &[u8]) -> Vec<Vec<u8>> {
    let mut take = |n: usize| {
        let (head, rest) = data.split_at(n);
        data = rest;
        (head.to_vec(), rest.is_empty())
    };
    let check = |data: &[u8], crc: &[u8]| {
        let c = slow_crc32c(data);
        let masked = c.rotate_right(15).wrapping_add(0xa282_ead8);
        assert_eq!(masked.to_le_bytes(), crc);
    };
    let mut out = Vec::new();
    loop {
        let len = take(8).0;
        check(&len, &take(4).0);
        let body = take(u64::from_le_bytes(len.try_into().unwrap()) as usize).0;
        let (crc, end) = take(4);
        check(&body, &crc);
        out.push(body);
        if end {
            return out;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Wire {
    Int(u64),
    Double(f64),
    Bytes(Vec<u8>),
    Float(f32),
}

/// The fields of a protobuf message in file order.
fn fields(data: &[u8]) -> Vec<(u64, Wire)> {
    fn varint(data: &[u8], at: &mut usize) -> u64 {
        let (mut v, mut shift) = (0, 0);
        loop {
            let b = data[*at];
            *at += 1;
            v |= u64::from(b & 0x7f) << shift;
            shift += 7;
            if b < 0x80 {
                return v;
            }
        }
    }
    let (mut at, mut out) = (0, Vec::new());
    while at < data.len() {
        let key = varint(data, &mut at);
        let mut take = |n: usize| {
            at += n;
            &data[at - n..at]
        };
        let value = match key & 7 {
            1 => Wire::Double(f64::from_le_bytes(take(8).try_into().unwrap())),
            5 => Wire::Float(f32::from_le_bytes(take(4).try_into().unwrap())),
            0 => Wire::Int(varint(data, &mut at)),
            2 => {
                let n = varint(data, &mut at) as usize;
                at += n;
                Wire::Bytes(data[at - n..at].to_vec())
            }
            w => panic!("wire type {w}"),
        };
        out.push((key >> 3, value));
    }
    out
}

fn event_files(dir: &Path) -> Vec<PathBuf> {
    let files = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
    let mut files: Vec<_> = files
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("events.out.tfevents."))
        .collect();
    files.sort();
    files
}

/// `(step, tag, value)` of every scalar in an event file.
fn scalars(path: &Path) -> Vec<(u64, String, f32)> {
    let mut out = Vec::new();
    for r in records(&std::fs::read(path).unwrap()) {
        let event = fields(&r);
        let step =
            event.iter().find_map(|(f, v)| if let (2, Wire::Int(s)) = (f, v) { Some(*s) } else { None });
        for (_, summary) in event.iter().filter(|(f, _)| *f == 5) {
            let Wire::Bytes(summary) = summary else { panic!("{summary:?}") };
            for (field, value) in fields(summary) {
                let Wire::Bytes(value) = value else { panic!("{value:?}") };
                let [(1, Wire::Bytes(tag)), (2, Wire::Float(v))] = &fields(&value)[..] else {
                    panic!("not a scalar")
                };
                assert_eq!(field, 1);
                out.push((step.unwrap(), String::from_utf8(tag.clone()).unwrap(), *v));
            }
        }
    }
    out
}

#[test]
fn crc32c_matches_published_vectors() {
    // RFC 3720, appendix B.4, and the usual check value.
    let ascending: Vec<u8> = (0..32).collect();
    for (data, want) in [
        (&b"123456789"[..], 0xe306_9283u32),
        (&[0; 32], 0x8a91_36aa),
        (&[0xff; 32], 0x62a8_ab43),
        (&ascending, 0x46dd_794e),
        (b"", 0),
    ] {
        assert_eq!((tensorboard::crc32c(data), slow_crc32c(data)), (want, want));
    }
}

#[test]
fn tensorboard_files_decode_to_the_metrics() {
    let dir = TestDir::new("tracker-tb");
    let mut t = TensorBoardTracker::new(&*dir);
    t.run_started(&run_info(0)).unwrap();
    // Large enough for a step and a message length that need two varint bytes.
    for n in [1, 2, 300] {
        feed(&mut t, n, 1.0).unwrap();
    }
    let files = event_files(&dir);
    let events = records(&std::fs::read(&files[0]).unwrap());
    let first = fields(&events[0]);
    assert!(matches!(first[0], (1, Wire::Double(t)) if t > 1.7e9), "{first:?}");
    assert_eq!(first[1..], [(3, Wire::Bytes(b"brain.Event:2".to_vec()))]);
    assert_eq!(fields(&events[1])[1..], [(2, Wire::Int(1)), (7, Wire::Bytes(vec![8, 1]))]);
    let got = scalars(&files[0]);
    let names: Vec<&str> = HEADER.split(',').skip(2).collect();
    assert_eq!((events.len(), got.len()), (5, 3 * names.len()));
    for (epoch, chunk) in [1u64, 2, 300].into_iter().zip(got.chunks(names.len())) {
        let v = epoch as f32;
        let want = [v + 0.1, v + 0.2, v + 0.3, 0.6, 0.7, 0.5, 0.4, 0.01, 0.002];
        for ((step, tag, value), (name, want)) in chunk.iter().zip(names.iter().zip(want)) {
            assert_eq!((*step, tag.as_str(), *value), (epoch, *name, want));
        }
    }

    // A resumed run has its own file, which starts by discarding the steps after its checkpoint.
    let mut t = TensorBoardTracker::new(&*dir);
    t.run_started(&run_info(2)).unwrap();
    let files = event_files(&dir);
    assert_eq!(files.len(), 2);
    let starts: Vec<_> =
        files.iter().map(|f| fields(&records(&std::fs::read(f).unwrap())[1])[1].clone()).collect();
    assert!(starts.contains(&(2, Wire::Int(3))) && starts.contains(&(2, Wire::Int(1))), "{starts:?}");
}

#[test]
fn tensorboard_starts_another_file_after_a_failure() {
    let dir = TestDir::new("tracker-tb-late");
    let logs = dir.join("later");
    let mut t = TensorBoardTracker::new(&logs);
    assert!(t.run_started(&run_info(2)).is_err() && feed(&mut t, 3, 1.0).is_err());
    std::fs::create_dir(&logs).unwrap();
    feed(&mut t, 4, 2.0).unwrap();
    // A handle that cannot be written to stands for a disk that is full.
    let (path, _) = t.file.take().unwrap();
    let read_only = std::fs::File::open(&path).unwrap();
    t.file = Some((path, read_only));
    assert!(feed(&mut t, 5, 3.0).is_err());
    feed(&mut t, 6, 4.0).unwrap();

    // Every file is whole. Its first step is the one after the last that was written, so nothing old shows up again.
    let mut got: Vec<_> = event_files(&logs)
        .iter()
        .map(|f| {
            let start = fields(&records(&std::fs::read(f).unwrap())[1])[1].clone();
            let mut steps: Vec<u64> = scalars(f).iter().map(|s| s.0).collect();
            steps.dedup();
            (start, steps)
        })
        .collect();
    got.sort_by_key(|(_, steps)| steps.clone());
    assert_eq!(got, [((2, Wire::Int(3)), vec![4]), ((2, Wire::Int(5)), vec![6])]);
}

fn json_lines(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn json_lines_are_flat_records() {
    let dir = TestDir::new("tracker-jsonl");
    let path = dir.join("tracker.jsonl");
    let mut t = JsonlTracker::new(&path);
    t.run_started(&run_info(0)).unwrap();
    feed(&mut t, 1, 1.23456).unwrap();
    let nan = Loss { box_: f32::NAN, ..NO_LOSS };
    let info = EpochInfo { epoch: 2, elapsed_s: 2.0, train: &nan, val: &no_metrics(), lr: &[] };
    t.epoch_ended(&info).unwrap();
    t.run_ended(&RunEnd { status: RunStatus::Failed, error: Some("cannot read C:/private/data") }).unwrap();
    let got = json_lines(&path);
    assert_eq!(
        got[0],
        json!({ "type": "run_started", "name": "demo", "arch": "folo-n", "epochs": 5, "completed_epochs": 0 })
    );
    assert_eq!(
        got[1],
        json!({
            "type": "epoch", "epoch": 1, "time": 1.235, "train/box_loss": 1.1, "train/cls_loss": 1.2,
            "train/dfl_loss": 1.3, "metrics/precision": 0.6, "metrics/recall": 0.7, "metrics/mAP50": 0.5,
            "metrics/mAP50-95": 0.4, "lr/pg0": 0.01, "lr/pg1": 0.002,
        })
    );
    assert_eq!(got[2]["train/box_loss"], Value::Null);
    assert_eq!(got[3], json!({ "type": "run_ended", "status": "failed" }));

    // Records that could not be written come with the next one, after half a line of a process that was killed.
    std::fs::write(&path, std::fs::read_to_string(&path).unwrap() + r#"{"type":"epo"#).unwrap();
    let unblock = block(&path);
    let mut t = JsonlTracker::new(&path);
    assert!(t.run_started(&run_info(2)).is_err() && feed(&mut t, 3, 1.0).is_err());
    unblock();
    t.run_ended(&DONE).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let kinds: Vec<Value> =
        text.lines().skip(5).map(|l| serde_json::from_str::<Value>(l).unwrap()["type"].clone()).collect();
    assert_eq!(kinds, ["run_started", "epoch", "run_ended"]);
}

#[test]
fn webhook_addresses_cannot_hold_secrets() {
    let ok = |s: &str| Address::parse(s).unwrap();
    assert_eq!(ok("http://localhost:8080/hook"), ok("http://localhost:8080/hook"));
    assert_ne!(ok("http://localhost"), ok("http://localhost:81"));
    assert_eq!(ok("HTTP://localhost/A"), ok("http://localhost/A"));
    assert_eq!(ok("http://[::1]:80/"), ok("http://[::1]"));
    for (bad, why) in [
        ("https://example.com/hook", "http://"),
        ("example.com", "http://"),
        ("http://", "host"),
        ("http://:80/", "host"),
        ("http://[]/", "host"),
        ("http://a:0/", "port"),
        ("http://a:70000/", "port"),
        ("http://a:x/", "port"),
        ("http://me:s3cret@a/", "password"),
        ("http://a/hook?key=s3cret", "query"),
        ("http://a/hook#s3cret", "fragment"),
        ("http://a/s3cret\r\nX: y", "control"),
        ("http://a/s3cret b", "space"),
    ] {
        let e = Address::parse(bad).unwrap_err();
        assert!(e.contains(why) && !e.contains("s3cret"), "{bad}: {e}");
        let cfg = super::super::TrainConfig {
            trackers: TrackerConfig { webhook: Some(bad.into()), ..TrackerConfig::default() },
            ..super::super::TrainConfig::default()
        };
        assert!(cfg.validate().unwrap_err().to_string().contains(why));
    }
}

/// A server on a free port that hands each request to `answer`, and reports the requests.
fn server(answer: impl Fn(usize, TcpStream) + Send + 'static) -> (String, Receiver<(String, Value)>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/hook", listener.local_addr().unwrap());
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for (i, stream) in listener.incoming().enumerate() {
            let mut stream = stream.unwrap();
            let mut data = Vec::new();
            let (head, body) = loop {
                let mut part = [0; 512];
                let n = stream.read(&mut part).unwrap();
                assert!(n > 0, "the request was cut off");
                data.extend(&part[..n]);
                let text = String::from_utf8(data.clone()).unwrap();
                let Some((head, body)) = text.split_once("\r\n\r\n") else { continue };
                let len = head.lines().find_map(|l| l.strip_prefix("Content-Length: ")).unwrap();
                if body.len() == len.parse::<usize>().unwrap() {
                    break (head.to_string(), serde_json::from_str(body).unwrap());
                }
            };
            if tx.send((head, body)).is_err() {
                return;
            }
            answer(i, stream);
        }
    });
    (url, rx)
}

fn reply(mut stream: TcpStream, status: &str) {
    stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n").as_bytes()).unwrap();
}

const DONE: RunEnd<'static> = RunEnd { status: RunStatus::Completed, error: None };

#[test]
fn webhook_posts_the_records_in_order() {
    let (url, requests) = server(|_, s| reply(s, "204 No Content"));
    let mut t = WebhookTracker::new(&url).unwrap();
    t.run_started(&run_info(0)).unwrap();
    for n in 1..=3 {
        feed(&mut t, n, 1.0).unwrap();
    }
    // The end waits for everything that is queued.
    t.run_ended(&DONE).unwrap();
    let got: Vec<_> = requests.try_iter().collect();
    let kinds: Vec<_> = got.iter().map(|(_, v)| (v["type"].as_str().unwrap(), v["epoch"].as_u64())).collect();
    assert_eq!(
        kinds,
        [
            ("run_started", None),
            ("epoch", Some(1)),
            ("epoch", Some(2)),
            ("epoch", Some(3)),
            ("run_ended", None)
        ]
    );
    let head = &got[0].0;
    assert!(head.starts_with("POST /hook HTTP/1.1\r\nHost: 127.0.0.1:"), "{head}");
    assert!(head.contains("\r\nContent-Type: application/json\r\n"), "{head}");
}

#[test]
fn webhook_failures_are_reported_and_do_not_block() {
    // A server error, a redirect that must not be followed, and something that is not HTTP.
    let (url, requests) = server(|i, mut s| match i {
        0 => reply(s, "500 Oops"),
        1 => reply(s, "302 Found\r\nLocation: http://127.0.0.1:1/"),
        2 => s.write_all(b"220 mail server\r\n").unwrap(),
        3 => reply(s, "2xx OK"),
        4 => reply(s, "204"),
        _ => reply(s, "200 OK"),
    });
    for want in ["status 500", "status 302", "no HTTP answer", "no HTTP answer"] {
        let mut t = WebhookTracker::new(&url).unwrap();
        let e = t.run_ended(&DONE).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
    for _ in ["204 without a reason", "200 OK"] {
        WebhookTracker::new(&url).unwrap().run_ended(&DONE).unwrap();
    }
    assert_eq!(requests.try_iter().count(), 6);

    // A receiver that takes the connection and never answers holds up only its own thread.
    let (hold, held) = channel();
    let (url, _requests) = server(move |_, s| hold.send(s).unwrap());
    let mut t = WebhookTracker::new(&url).unwrap();
    let start = Instant::now();
    for n in 1..=20 {
        feed(&mut t, n, 1.0).unwrap();
    }
    assert!(start.elapsed().as_secs_f64() < 1.0);
    drop((t, held));
}

/// Fails on the epochs in `bad` and notes every call.
struct Flaky {
    bad: Vec<u32>,
    calls: Arc<Mutex<Vec<String>>>,
}
impl TrainTracker for Flaky {
    fn name(&self) -> &str {
        "flaky"
    }
    fn run_started(&mut self, run: &RunInfo) -> Result<()> {
        self.calls.lock().unwrap().push(format!("start {}/{}", run.completed_epochs, run.epochs));
        Ok(())
    }
    fn epoch_ended(&mut self, e: &EpochInfo<'_>) -> Result<()> {
        self.calls.lock().unwrap().push(format!("epoch {}", e.epoch));
        if self.bad.contains(&e.epoch) { Err(Error::Failed("no space".into())) } else { Ok(()) }
    }
    fn run_ended(&mut self, end: &RunEnd<'_>) -> Result<()> {
        self.calls.lock().unwrap().push(format!("{:?} {:?}", end.status, end.error));
        Ok(())
    }
}

fn epoch_event(n: u32) -> RunEvent {
    let (train_loss, val) = (NO_LOSS, no_metrics());
    RunEvent::Epoch(Epoch { epoch: n, train_loss, val, duration_s: 0.0 })
}

#[test]
fn a_failing_tracker_stays_on_but_does_not_fill_the_log() {
    let calls: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut set = TrackerSet::new();
    set.add(Box::new(Flaky { bad: vec![1, 2, 4, 5, 6, 7, 9], calls: calls.clone() }));
    let warnings: Vec<Vec<String>> = (1..=9).map(|n| set.observe(&epoch_event(n))).collect();
    assert_eq!(warnings.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 0, 1, 1, 1, 0, 0, 1]);
    assert!(warnings[5][0].ends_with("without more warnings"), "{warnings:?}");
    assert_eq!(calls.lock().unwrap().len(), 9);
}

#[test]
fn a_locked_csv_file_gets_every_row_in_the_end() {
    let dir = TestDir::new("tracker-csv-long");
    let path = dir.join("results.csv");
    let mut set = TrackerSet::new();
    set.add(Box::new(CsvTracker::new(&path)));
    let unblock = block(&path);
    let warned = (1..=6).filter(|n| !set.observe(&epoch_event(*n)).is_empty()).count();
    assert_eq!(warned, 3);
    let ended = RunEvent::Status(StatusEvent::new(RunStatus::Completed, None));
    assert_eq!(set.observe(&ended).len(), 1, "a file that is incomplete at the end is always reported");
    unblock();
    assert!(set.observe(&epoch_event(7)).is_empty());
    assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 8);
}

#[test]
fn a_tracker_that_panics_is_dropped() {
    /// The panic poisons the lock, so everything that it does afterwards panics too.
    struct Broken(Mutex<()>);
    impl TrainTracker for Broken {
        fn name(&self) -> &str {
            let _state = self.0.lock().unwrap();
            "broken"
        }
        fn epoch_ended(&mut self, _: &EpochInfo<'_>) -> Result<()> {
            let _state = self.0.lock().unwrap();
            panic!("a bug in the tracker");
        }
    }
    impl Drop for Broken {
        fn drop(&mut self) {
            let _state = self.0.lock().unwrap();
        }
    }
    let calls: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut set = TrackerSet::new();
    set.add(Box::new(Broken(Mutex::new(()))));
    set.add(Box::new(Flaky { bad: Vec::new(), calls: calls.clone() }));
    let warnings = set.observe(&epoch_event(1));
    assert!(warnings.len() == 1 && warnings[0].contains("the broken tracker panicked"), "{warnings:?}");
    assert!(set.observe(&epoch_event(2)).is_empty());
    assert_eq!(calls.lock().unwrap().len(), 2, "the others go on");
}

fn options(dir: &Path) -> TrainOptions {
    TrainOptions { run_dir: Some(dir.to_path_buf()), ..TrainOptions::default() }
}

fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[test]
fn a_run_writes_what_its_config_asks_for() {
    let dir = TestDir::new("tracker-run");
    let (plain, tracked) = (dir.join("plain"), dir.join("tracked"));
    let mut t = micro(3, 100, options(&plain));
    assert!(t.emitter.trackers.is_none());
    t.run().unwrap();
    let without = super::super::tests::snap_bytes(t.model(), "");

    let (url, requests) = server(|_, s| reply(s, "200 OK"));
    let mut cfg = t.config().clone();
    cfg.trackers = TrackerConfig { csv: true, tensorboard: true, jsonl: true, webhook: Some(url) };
    let data = || super::super::tests::synthetic_data(10, &["circle", "square"], 3, 0.2);
    let calls: Arc<Mutex<Vec<String>>> = Arc::default();
    let logs: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
    let sink = logs.clone();
    let opts = TrainOptions {
        events: Some(Box::new(move |e| sink.lock().unwrap().push(e.clone()))),
        after_epoch: Some(Box::new(StopAfter(2))),
        ..options(&tracked)
    };
    let mut t = Trainer::new(cfg, data(), opts).unwrap();
    t.add_tracker(Box::new(Flaky { bad: vec![1], calls: calls.clone() }));
    t.run().unwrap();
    assert_eq!(*calls.lock().unwrap(), ["start 0/3", "epoch 1", "epoch 2", "Stopped None"]);
    let warned = |e: &RunEvent| matches!(e, RunEvent::Log(l) if l.level == LogLevel::Warn && l.message.contains("the flaky tracker failed"));
    assert_eq!(logs.lock().unwrap().iter().filter(|e| warned(e)).count(), 1);
    drop(t);

    // The resumed run reads its trackers from the checkpoint and ends with the same weights as one without trackers.
    let last = tracked.join("weights/last.folo");
    let mut t = Trainer::resume(&last, data(), options(&tracked), ResumeOverrides::default()).unwrap();
    let summary = t.run().unwrap();
    assert_eq!(super::super::tests::snap_bytes(t.model(), ""), without);

    let csv = std::fs::read_to_string(tracked.join("results.csv")).unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| r.len() == rows[0].len()) && rows[0].contains(&"lr/pg0"));
    assert_eq!(rows[3][2].parse::<f32>().unwrap(), summary.epochs[0].train_loss.box_);
    let seconds: Vec<f64> = rows[1..].iter().map(|r| r[1].parse().unwrap()).collect();
    assert!(seconds[0] > 0.0 && seconds.is_sorted(), "{seconds:?}");
    let lr = rows[0].iter().position(|c| *c == "lr/pg0").unwrap();
    assert!(rows[1..].iter().all(|r| r[lr].parse::<f64>().unwrap() > 0.0));

    let steps: Vec<u64> = event_files(&tracked)
        .iter()
        .flat_map(|f| scalars(f))
        .filter(|(_, tag, _)| tag == "metrics/mAP50-95")
        .map(|(step, ..)| step)
        .collect();
    assert_eq!(
        {
            let mut s = steps;
            s.sort();
            s
        },
        [1, 2, 3]
    );
    let lines = json_lines(&tracked.join("tracker.jsonl"));
    let kinds: Vec<&str> = lines.iter().map(|v| v["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["run_started", "epoch", "epoch", "run_ended", "run_started", "epoch", "run_ended"]);
    assert_eq!((&lines[4]["completed_epochs"], &lines[6]["status"]), (&json!(2), &json!("completed")));
    let sent: Vec<Value> = requests.try_iter().map(|(_, v)| v).collect();
    assert_eq!(sent, lines);

    // Without trackers the run directory has none of these files.
    let extra: Vec<String> = files(&tracked).into_iter().filter(|f| !files(&plain).contains(f)).collect();
    assert_eq!(extra.len(), 4, "{extra:?}");
    assert!(extra.contains(&"results.csv".to_string()) && extra.contains(&"tracker.jsonl".to_string()));
}

#[test]
fn file_trackers_need_a_run_directory() {
    let mut cfg = micro(1, 1, TrainOptions::default()).config().clone();
    cfg.trackers.csv = true;
    let data = super::super::tests::synthetic_data(10, &["circle", "square"], 3, 0.2);
    let Err(e) = Trainer::new(cfg, data, TrainOptions::default()) else { panic!("accepted") };
    assert!(e.to_string().contains("trackers.csv"), "{e}");
    assert_eq!(
        serde_json::to_value(TrackerConfig::default()).unwrap(),
        json!({
            "csv": false, "tensorboard": false, "jsonl": false
        })
    );
}
