//! Unit tests for predictions JSONL parsing, part chunking, line-number error rewriting, and status hints.

use folo_test_support::TestFile;

use super::*;

fn records(text: &str) -> Result<Vec<BenchPrediction>, Error> {
    let f = TestFile::new("bench-predictions", "p.jsonl");
    std::fs::write(&f, text).unwrap();
    read_predictions(&f)?.collect()
}

fn next_part(
    records: &mut Peekable<impl Iterator<Item = Result<BenchPrediction, Error>>>,
    limits: PartLimits,
) -> Result<Vec<BenchPrediction>, Error> {
    next_part_with(records, limits, |r| r)
}

#[test]
fn jsonl_parsing_limits_and_blank_line_interrupts() {
    let r =
        |image: &str| format!(r#"{{"image":"{image}","boxes":[{{"class":0,"x1":1,"y1":2,"x2":3,"y2":4}}]}}"#);
    assert_eq!(
        records(&format!("{}\n{}\n", r("1"), r("2")))
            .unwrap()
            .into_iter()
            .map(|p| p.image)
            .collect::<Vec<_>>(),
        ["1", "2"]
    );
    assert_eq!(
        (
            records(&r("9")).unwrap()[0].boxes[0].score,
            records("").unwrap().len(),
            records(&format!("\u{FEFF}{}\n{}\n", r("1"), r("2"))).unwrap().len()
        ),
        (1.0, 0, 2)
    );
    assert_eq!(
        read_predictions(Path::new("no/such/predictions.jsonl")).err().unwrap().body.code,
        "path_not_found"
    );

    for (input, a, b) in [
        (format!("{}\n\n{{\"image\":\"3\"}}\n", r("1")), "line 3", "boxes"),
        (format!("{}\n[{}]\n", r("1"), r("1")), "line 2 is not a record", ""),
        (format!("{}\n{{\"predictions\": [{}]}}\n", r("1"), r("1")), "line 2 is not a record", ""),
        (format!("{}\n{{\"image\": ", r("1")), "line 2", ""),
        (
            r#"{"image":"1","boxes":[{"class":0,"confidence":0.4,"x1":1,"y1":2,"x2":3,"y2":4}]}"#.into(),
            "line 1",
            "confidence",
        ),
        (r#"{"image":"1","cond":"haze","boxes":[]}"#.into(), "line 1", "cond"),
    ] {
        let e = records(&input).unwrap_err();
        assert!(
            e.body.code == "invalid_arguments" && e.body.message.contains(a) && e.body.message.contains(b),
            "{e:?}"
        );
    }

    // Long lines refused before reading whole, exact boundary & BOM accepted.
    for (input, msg) in [
        (format!("[{}]", "0,".repeat(MAX_RECORD_BYTES)), "line 1 is not a record"),
        (format!("{{\"image\":\"{}\",\"boxes\":[]}}", "x".repeat(2 * MAX_RECORD_BYTES)), "line 1 is longer"),
    ] {
        let mut reader = std::io::Cursor::new(input.as_bytes());
        let res = records_of_unless(&mut reader, "f".into(), true, None).next().unwrap();
        assert!(
            res.unwrap_err().body.message.contains(msg) && reader.position() as usize <= MAX_RECORD_BYTES + 2
        );
    }
    let (head, tail) = ("{\"image\":\"", "\",\"boxes\":[]}");
    let fill = MAX_RECORD_BYTES - head.len() - tail.len();
    let (exact, over) =
        (format!("{head}{}{tail}", "x".repeat(fill)), format!("{head}x{}{tail}", "x".repeat(fill)));
    for prefix in ["", "\u{FEFF}"] {
        for ending in ["", "\n", "\r\n"] {
            assert_eq!(records(&format!("{prefix}{exact}{ending}")).unwrap().len(), 1);
        }
        assert!(records(&format!("{prefix}{exact}\r")).unwrap_err().body.message.contains("longer"));
    }
    for bad in [
        format!("{over}\r\n"),
        format!("\u{FEFF}{over}"),
        format!("\u{FEFF}{over}\n"),
        format!("\u{FEFF}{over}\r\n"),
        format!("{}{{\"image\":\"1\",\"boxes\":[]}}\n", " ".repeat(MAX_RECORD_BYTES + 2)),
        format!("\u{FEFF}{}{{\"image\":\"1\",\"boxes\":[]}}\n", " ".repeat(MAX_RECORD_BYTES)),
    ] {
        assert!(records(&bad).is_err());
    }
    assert_eq!(records(&format!("{}\r", r#"{"image":"1","boxes":[]}"#)).unwrap().len(), 1);

    // Box count cap.
    let bx = |n: usize| {
        format!(
            "{{\"image\":\"1\",\"boxes\":[{}]}}\n",
            vec![r#"{"class":0,"x1":1,"y1":2,"x2":3,"y2":4}"#; n].join(",")
        )
    };
    assert_eq!(records(&bx(MAX_BOXES)).unwrap()[0].boxes.len(), MAX_BOXES);
    assert!(records(&bx(MAX_BOXES + 1)).unwrap_err().body.message.contains("has 1001 boxes"));

    // Blank-line interrupt stops before next read.
    struct BlankPipe {
        reads: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
    }
    impl Read for BlankPipe {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            assert_eq!(self.reads.fetch_add(1, Ordering::Relaxed), 0);
            self.stop.store(true, Ordering::Relaxed);
            buf[0] = b'\n';
            Ok(1)
        }
    }
    let (reads, stop) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
    let err = records_of_unless(
        BufReader::new(BlankPipe { reads: reads.clone(), stop: stop.clone() }),
        "pipe".into(),
        true,
        Some(&stop),
    )
    .next()
    .unwrap()
    .unwrap_err();
    assert_eq!((err.body.code.as_str(), reads.load(Ordering::Relaxed)), ("interrupted", 1));
}

#[test]
fn part_chunking_status_hints_and_line_rewriting() {
    let sizes = |p: Vec<BenchPrediction>| p.iter().map(|r| r.boxes.len()).collect::<Vec<_>>();
    let mk = |bs: &[usize]| bs.iter().map(|&b| Ok(record("1", b))).collect::<Vec<_>>().into_iter().peekable();

    let limits = PartLimits { records: 100, boxes: 10, bytes: usize::MAX };
    let mut it = mk(&[4, 5, 2, 10, 0]);
    for want in [vec![4, 5], vec![2], vec![10, 0], vec![]] {
        assert_eq!(sizes(next_part(&mut it, limits).unwrap()), want);
    }
    assert!(next_part(&mut mk(&[11]), limits).unwrap_err().body.message.contains("11 boxes"));

    let one = serde_json::to_vec(&record("1", 1)).unwrap().len();
    let blim = PartLimits { records: 100, boxes: 100, bytes: 2 * one };
    let mut it = mk(&[1, 1, 1]);
    assert_eq!((next_part(&mut it, blim).unwrap().len(), next_part(&mut it, blim).unwrap().len()), (2, 1));
    assert_eq!(next_part(&mut mk(&[1, 1]), PartLimits { bytes: 2 * one - 1, ..blim }).unwrap().len(), 1);
    assert!(next_part(&mut mk(&[3]), blim).unwrap_err().body.message.contains("bytes"));

    let mut it = mk(&[0, 0, 0]);
    let rlim = PartLimits { records: 2, boxes: 10, bytes: usize::MAX };
    assert_eq!((next_part(&mut it, rlim).unwrap().len(), next_part(&mut it, rlim).unwrap().len()), (2, 1));
    let mut it = mk(&[MAX_PART_BOXES - 1, 1000]);
    assert_eq!(
        (sizes(next_part(&mut it, PARTS).unwrap()), sizes(next_part(&mut it, PARTS).unwrap())),
        (vec![MAX_PART_BOXES - 1], vec![1000])
    );

    let mut entry: BenchEntry = serde_json::from_value(serde_json::json!({
        "id": "be_1", "bench_id": "bn_1", "name": "m", "contestant": { "kind": "external" }, "status": "running",
        "created": "", "images": 4, "conditions": false, "scored": true, "fingerprint": "",
        "progress": { "done": 0, "total": 4 }, "conditions_run": 0, "missing_classes": []
    })).unwrap();
    for (status, expected) in [
        (BenchEntryStatus::Running, "it is open or being scored"),
        (BenchEntryStatus::Queued, "it is queued"),
        (BenchEntryStatus::Stopping, "it is stopping"),
        (BenchEntryStatus::Done, "it is done"),
        (BenchEntryStatus::Failed, "it is failed"),
        (BenchEntryStatus::Stopped, "it is stopped"),
    ] {
        entry.status = status;
        assert!(left(&named(&entry), &entry).contains(expected));
    }

    let tail = "with other boxes: answer each image and condition once";
    let tricky = "x repeats prediction 1 with other boxes:";
    for (msg, lines, want) in [
        (
            format!("prediction 1 (image '1', unchanged) was received in an earlier part {tail}"),
            &[20001usize][..],
            format!("preds.jsonl: line 20001 (image '1', unchanged) was received in an earlier part {tail}"),
        ),
        (
            format!("prediction 2 (image '1', unchanged) repeats prediction 1 {tail}"),
            &[10, 15],
            format!("preds.jsonl: line 15 (image '1', unchanged) repeats line 10 {tail}"),
        ),
        (
            format!("prediction 2 (image '{tricky}', unchanged) repeats prediction 1 {tail}"),
            &[10, 15],
            format!("preds.jsonl: line 15 (image '{tricky}', unchanged) repeats line 10 {tail}"),
        ),
        (
            format!("prediction 2 (image '{tricky}', unchanged): the benchmark has no image '{tricky}'"),
            &[10, 15],
            format!(
                "preds.jsonl: line 15 (image '{tricky}', unchanged): the benchmark has no image '{tricky}'"
            ),
        ),
        ("benchmark 'bn_1' does not exist".into(), &[1], "benchmark 'bn_1' does not exist".into()),
    ] {
        assert_eq!(
            rewrite_part_error(
                Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg),
                "preds.jsonl",
                lines
            )
            .body
            .message,
            want
        );
    }
}
