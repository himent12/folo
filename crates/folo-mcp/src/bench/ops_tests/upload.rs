//! Multipart upload, cleanup, error-line reporting, and lost-answer recovery tests against a real store and
//! loopback server.

use super::*;

fn submit(url: &str, id: &str, name: &str, file: &Path) -> Result<BenchEntry, Error> {
    http(url).submit_in(id, name.into(), true, file, THREE, &AtomicBool::new(false))
}
fn submit_whole(url: &str, id: &str, name: &str, dir: &Path) -> Result<BenchEntry, Error> {
    submit(url, id, name, &whole_file(dir))
}
fn submit_recs(
    url: &str,
    id: &str,
    name: &str,
    records: impl Iterator<Item = Result<BenchPrediction, Error>>,
    stop: &AtomicBool,
) -> Result<BenchEntry, Error> {
    let numbered = records.enumerate().map(|(i, r)| r.map(|p| (i + 1, p)));
    http(url).submit_numbered_records(id, name.into(), true, "f", numbered, THREE, stop)
}
fn hint(e: &Error) -> &str {
    e.body.hint.as_deref().unwrap_or_default()
}
fn assert_hint(e: &Error, needles: &[&str]) {
    let h = hint(e);
    for n in needles {
        assert!(h.contains(n), "missing {n:?} in {e:?}");
    }
}
fn bad_file(dir: &Path) -> PathBuf {
    write_jsonl(dir, "bad.jsonl", &["1", "2", "3", "99"].map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)))
}
fn conflict_file(dir: &Path) -> PathBuf {
    let file = dir.join("conflict.jsonl");
    std::fs::write(&file, "{\"image\":\"1\",\"boxes\":[]}\n{\"image\":\"2\",\"boxes\":[]}\n{\"image\":\"3\",\"boxes\":[]}\n\n{\"image\":\"1\",\"boxes\":[{\"class\":0,\"score\":0.5,\"x1\":5,\"y1\":5,\"x2\":15,\"y2\":15}]}\n").unwrap();
    file
}
fn clear_entries(url: &str, id: &str) {
    let b = http(url);
    for e in b.entries(id).unwrap() {
        let _ = (b.stop_entry(id, &e.id), b.delete_entry(id, &e.id));
    }
}
fn assert_kept(
    url: &str,
    id: &str,
    err: &Error,
    want: (usize, &str, BenchEntryStatus, &str),
    removals: &AtomicUsize,
) {
    let (expected_len, name, status, phrase) = want;
    let listed = http(url).entries(id).unwrap();
    assert_eq!(listed.len(), expected_len, "unexpected entry count: {listed:?}");
    let kept = listed.iter().find(|l| l.name == name).expect("entry stays");
    assert_eq!((kept.status, removals.load(Ordering::Relaxed)), (status, 0));
    assert_hint(err, &[&format!("'{name}'"), &kept.id, phrase]);
}

fn parts(b: &Benchmarks, id: &str, dir: &Path) {
    let write = |haze_image: &str| {
        let mut lines: Vec<String> = (1..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)).collect();
        lines.extend(
            ["1", "2", "3", haze_image]
                .map(|i| format!(r#"{{"image":"{i}","condition":"haze","severity":2,"boxes":[]}}"#)),
        );
        write_jsonl(dir, "p.jsonl", &lines)
    };
    let go = AtomicBool::new(false);
    let state = b.state_of(b.submit_in(id, "parts".into(), true, &write("4"), THREE, &go).unwrap()).unwrap();
    let r = state.result.unwrap();
    assert_eq!(
        (state.status, state.done, r.conditions.len(), r.conditions[0].points.len()),
        (BenchEntryStatus::Done, 8, 1, 1)
    );

    let e = b.submit_in(id, "refused".into(), true, &write("99"), THREE, &go).unwrap_err();
    assert!(e.body.message.contains("line 8") && e.body.message.contains("99"), "{e:?}");
    assert_hint(&e, &["'refused'", "was removed"]);
    assert_eq!(b.entries(id).unwrap().len(), 1);

    let e = b.submit_in(id, "early".into(), true, &write("4"), THREE, &AtomicBool::new(true)).unwrap_err();
    assert_eq!((e.body.code.as_str(), b.entries(id).unwrap().len()), ("interrupted", 1));
}

#[test]
fn the_cleanup_removes_only_an_entry_still_open() {
    let home = folo_test_support::TestDir::new("mcp-bench-clean-up");
    let (store, id) = bench_store(home.path());
    let b = Benchmarks::Store(store.clone());
    let open = |name: &str| {
        let preds = (1..=4).map(|i| record(&i.to_string(), 0)).collect();
        let req = StartBenchEntry {
            contestant: BenchContestantSpec::External { scored: true, open: true, predictions: preds },
            name: Some(name.into()),
            max_images: None,
            conditions: None,
        };
        b.start_entry(&id, req).unwrap()
    };
    let clean = |e: &BenchEntry| b.clean_up_by_id(&id, &e.id, &named(e), true).into_msg();

    let scored = open("scored");
    b.finish(&id, &scored.id).unwrap();
    let what = clean(&scored);
    assert!(what.contains("'scored'") && what.contains(&scored.id) && what.contains("it is done"), "{what}");
    assert_eq!(b.entry(&id, &scored.id).unwrap().status, BenchEntryStatus::Done);

    let elsewhere = open("elsewhere");
    b.stop_entry(&id, &elsewhere.id).unwrap();
    assert!(clean(&elsewhere).contains("it is stopped") && b.entry(&id, &elsewhere.id).is_ok());

    let fresh = open("fresh");
    assert!(clean(&fresh).contains("was removed") && b.entry(&id, &fresh.id).is_err());
    folo_server::Store::shutdown(&*store);
}

#[test]
fn predictions_go_in_parts_in_process() {
    let home = folo_test_support::TestDir::new("mcp-bench-parts");
    let (store, id) = bench_store(home.path());
    parts(&Benchmarks::Store(store.clone()), &id, home.path());
    folo_server::Store::shutdown(&*store);
}

#[test]
fn predictions_go_in_parts_through_a_server() {
    with_server("mcp-bench-parts-http", |url, id, dir| parts(&http(url), id, dir));
}

#[test]
fn a_finish_answer_lost_on_the_wire_keeps_the_score() {
    with_server("mcp-bench-lost-wire", |url, id, dir| {
        let (via, removals) = Forwarder::counting(url, finishes_entry);
        let e = submit_whole(&via.url, id, "lost", dir).unwrap();
        let kept = http(url).entry(id, &e.id).unwrap();
        assert!(e.status == BenchEntryStatus::Done && e.score.is_some());
        assert_eq!(
            (kept.status, kept.name.as_str(), removals.load(Ordering::Relaxed)),
            (BenchEntryStatus::Done, "lost", 0)
        );
    });
}

#[test]
fn a_finish_that_never_arrived_leaves_the_entry_open() {
    with_server("mcp-bench-finish-never", |url, id, dir| {
        let (via, removals) =
            Forwarder::counting(url, |l| if finishes_entry(l) { Fate::Never } else { Fate::Pass });
        let e = submit_whole(&via.url, id, "unsent", dir).unwrap_err();
        assert_kept(url, id, &e, (1, "unsent", BenchEntryStatus::Running, "was left"), &removals);
    });
}

#[test]
fn a_lost_finish_with_no_state_read_stops_nothing() {
    with_server("mcp-bench-finish-unread", |url, id, dir| {
        let (via, removals) = Forwarder::counting(url, |l| finishes_entry(l) || reads_entry(l));
        let e = submit_whole(&via.url, id, "unread", dir).unwrap_err();
        assert_kept(url, id, &e, (1, "unread", BenchEntryStatus::Done, "could not be read"), &removals);
    });
}

#[test]
fn a_finish_answered_409_or_5xx_stops_nothing() {
    with_server("mcp-bench-finish-answered", |url, id, dir| {
        for (i, (status, code, name)) in
            [(409, "bench_entry_not_open", "conflict"), (500, "internal", "broken"), (503, "busy", "busy")]
                .into_iter()
                .enumerate()
        {
            let (via, removals) = Forwarder::counting(url, move |l| {
                if finishes_entry(l) { Fate::Answer(status, code) } else { Fate::Pass }
            });
            let e = submit_whole(&via.url, id, name, dir).unwrap_err();
            assert_eq!((e.status.as_u16(), e.body.code.as_str()), (status, code));
            assert_kept(url, id, &e, (i + 1, name, BenchEntryStatus::Running, "was left"), &removals);
        }
    });
}

#[test]
fn a_refused_finish_removes_the_open_entry() {
    with_server("mcp-bench-finish-refused", |url, id, dir| {
        let file = write_jsonl(
            dir,
            "short.jsonl",
            &["1", "2", "3"].map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)),
        );
        let (via, removals) = Forwarder::counting(url, |_| false);
        let e = submit(&via.url, id, "short", &file).unwrap_err();
        assert_eq!((e.body.code.as_str(), removals.load(Ordering::Relaxed)), ("invalid_body", 1));
        assert!(e.body.message.contains("'4'") && http(url).entries(id).unwrap().is_empty());
        assert_hint(&e, &["was removed"]);
    });
}

#[test]
fn a_cleanup_that_cannot_read_the_entry_stops_nothing() {
    with_server("mcp-bench-unread", |url, id, dir| {
        let (via, removals) = Forwarder::counting(url, reads_entry);
        let e = submit(&via.url, id, "bad", &bad_file(dir)).unwrap_err();
        assert_kept(url, id, &e, (1, "bad", BenchEntryStatus::Running, "could not be read"), &removals);
    });
}

#[test]
fn a_finish_refused_because_another_client_finished_keeps_the_score() {
    with_server("mcp-bench-other-finish", |url, id, dir| {
        let (other, bench) = (http(url), id.to_string());
        let via = Forwarder::new(url, move |l| {
            if finishes_entry(l) {
                other.finish(&bench, entry_id_from_line(l, true)).unwrap();
            }
            false
        });
        let e = submit_whole(&via.url, id, "raced", dir).unwrap();
        assert_eq!(
            (e.status, http(url).entry(id, &e.id).unwrap().status),
            (BenchEntryStatus::Done, BenchEntryStatus::Done)
        );
    });
}

fn counted(dir: &Path, during: impl Fn(usize)) -> impl Iterator<Item = Result<BenchPrediction, Error>> {
    let all: Vec<_> = read_predictions(&whole_file(dir)).unwrap().collect();
    let mut n = 0;
    all.into_iter().inspect(move |_| {
        n += 1;
        during(n);
    })
}

#[test]
fn an_interrupt_during_a_request_stops_before_the_next_read() {
    with_server("mcp-bench-interrupt", |url, id, dir| {
        let (stop, read) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (flag, count) = (stop.clone(), read.clone());
        let via = Forwarder::new(url, move |l| {
            if starts_entry(l) {
                flag.store(true, Ordering::Relaxed);
            }
            false
        });
        let e = submit_recs(
            &via.url,
            id,
            "stopped",
            counted(dir, move |n| count.store(n, Ordering::Relaxed)),
            &stop,
        )
        .unwrap_err();
        assert_eq!((e.body.code.as_str(), read.load(Ordering::Relaxed)), ("interrupted", 3));
        assert_hint(&e, &["was removed"]);
        assert!(http(url).entries(id).unwrap().is_empty());
    });
}

#[test]
fn an_interrupt_during_a_read_stops_before_the_next_request() {
    with_server("mcp-bench-interrupt-read", |url, id, dir| {
        let (parts, opens) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (seen, opened) = (parts.clone(), opens.clone());
        let via = Forwarder::new(url, move |l| {
            if l.contains("/predictions ") {
                seen.fetch_add(1, Ordering::Relaxed);
            }
            if starts_entry(l) {
                opened.fetch_add(1, Ordering::Relaxed);
            }
            false
        });
        let (stop, read) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (flag, count) = (stop.clone(), read.clone());
        let recs = counted(dir, move |n| {
            count.store(n, Ordering::Relaxed);
            if n == 4 {
                flag.store(true, Ordering::Relaxed);
            }
        });
        let e = submit_recs(&via.url, id, "stopped", recs, &stop).unwrap_err();
        assert_eq!(
            (e.body.code.as_str(), parts.load(Ordering::Relaxed), read.load(Ordering::Relaxed)),
            ("interrupted", 0, 4)
        );
        assert!(http(url).entries(id).unwrap().is_empty());

        let first = Arc::new(AtomicBool::new(false));
        let flag = first.clone();
        let e = submit_recs(
            &via.url,
            id,
            "early",
            counted(dir, move |n| {
                if n == 3 {
                    flag.store(true, Ordering::Relaxed);
                }
            }),
            &first,
        )
        .unwrap_err();
        assert_eq!((e.body.code.as_str(), opens.load(Ordering::Relaxed)), ("interrupted", 1));
        assert!(http(url).entries(id).unwrap().is_empty());
    });
}

#[test]
fn a_lost_answer_to_the_first_part_names_the_entry_as_listed() {
    with_server("mcp-bench-lost-start", |url, id, dir| {
        let via = Forwarder::new(url, starts_entry);
        let e = submit_whole(&via.url, id, " opened ", dir).unwrap_err();
        assert_hint(&e, &["entry 'opened' (be_", "was removed"]);
        assert!(http(url).entries(id).unwrap().is_empty());

        let via_unread = Forwarder::new(url, |l| starts_entry(l) || reads_entry(l));
        let e = submit_whole(&via_unread.url, id, " stranded ", dir).unwrap_err();
        let listed = http(url).entries(id).unwrap();
        assert_eq!(listed.len(), 1);
        assert_hint(&e, &[&format!("entry 'stranded' ({})", listed[0].id), "its state could not be read"]);
        clear_entries(url, id);

        let via_never = Forwarder::new(url, |l| if starts_entry(l) { Fate::Never } else { Fate::Pass });
        let e = submit_whole(&via_never.url, id, " never ", dir).unwrap_err();
        assert_hint(&e, &["entry 'never' (be_", "was not found on the server"]);
        assert!(http(url).entries(id).unwrap().is_empty());

        let legacy_store = crate::proxy::HttpStore::new(&via.url, None)
            .assume_features(vec![folo_api::FEATURE_VISION_BENCH.into()]);
        let e = Benchmarks::Http(Arc::new(legacy_store))
            .submit_in(id, " legacy ".into(), true, &whole_file(dir), THREE, &AtomicBool::new(false))
            .unwrap_err();
        let listed = http(url).entries(id).unwrap();
        assert_hint(&e, &["may have opened an entry named 'legacy'"]);
        assert_eq!(
            (listed.len(), listed[0].name.as_str(), listed[0].status),
            (1, "legacy", BenchEntryStatus::Running)
        );
        clear_entries(url, id);
    });
}

#[test]
fn a_part_refused_after_another_client_scored_keeps_the_score() {
    with_server("mcp-bench-refused-scored", |url, id, dir| {
        let rest: Vec<BenchPrediction> =
            read_predictions(&whole_file(dir)).unwrap().skip(3).map(Result::unwrap).collect();
        let (other, bench, stops) = (http(url), id.to_string(), Arc::new(AtomicUsize::new(0)));
        let seen = stops.clone();
        let via = Forwarder::new(url, move |l| {
            if stops_entry(l) {
                seen.fetch_add(1, Ordering::Relaxed);
            }
            if l.starts_with("POST") && l.contains("/predictions ") {
                let entry = entry_id_from_line(l, true);
                other.add_predictions(&bench, entry, rest.clone()).unwrap();
                other.finish(&bench, entry).unwrap();
            }
            false
        });
        let e = submit_whole(&via.url, id, "raced", dir).unwrap_err();
        let kept = http(url).entries(id).unwrap();
        assert_eq!((e.body.code.as_str(), stops.load(Ordering::Relaxed)), ("bench_entry_not_open", 0));
        assert_hint(&e, &["it is done"]);
        assert_eq!((kept.len(), kept[0].status, kept[0].score.is_some()), (1, BenchEntryStatus::Done, true));
    });
}

#[test]
fn a_lost_answer_to_the_stop_still_removes_the_entry() {
    with_server("mcp-bench-lost-stop", |url, id, dir| {
        let via = Forwarder::new(url, stops_entry);
        let e = submit(&via.url, id, "bad", &bad_file(dir)).unwrap_err();
        assert!(e.body.message.contains("line 4") && e.body.message.contains("99"));
        assert_hint(&e, &["was removed"]);
        assert!(http(url).entries(id).unwrap().is_empty());
    });
}

#[test]
fn conditional_stop_protects_entry_finished_or_stopped_between_read_and_stop() {
    with_server("mcp-bench-conditional-stop-race", |url, id, dir| {
        let file = bad_file(dir);
        let (other, bench) = (http(url), id.to_string());
        let via_finish = Forwarder::new(url, move |l| {
            if stops_entry(l) {
                let eid = entry_id_from_line(l, true);
                other.add_predictions(&bench, eid, vec![record("4", 0)]).unwrap();
                other.finish(&bench, eid).unwrap();
            }
            Fate::Pass
        });
        let e = submit(&via_finish.url, id, "raced-finish", &file).unwrap_err();
        let listed = http(url).entries(id).unwrap();
        assert_hint(&e, &["'raced-finish'", "it is done"]);
        assert_eq!(
            (listed.len(), listed[0].status, listed[0].score.is_some()),
            (1, BenchEntryStatus::Done, true)
        );
        clear_entries(url, id);

        for (name, stop_fate) in [("raced-stop", Fate::Pass), ("raced-lost-409", Fate::LoseAnswer)] {
            let (other, bench) = (http(url), id.to_string());
            let via = Forwarder::new(url, move |l| {
                if stops_entry(l) {
                    other.stop_entry(&bench, entry_id_from_line(l, true)).unwrap();
                    return stop_fate;
                }
                Fate::Pass
            });
            let e = submit(&via.url, id, name, &file).unwrap_err();
            let listed = http(url).entries(id).unwrap();
            assert_hint(&e, &[&format!("'{name}'"), "it is stopped"]);
            assert_eq!((listed.len(), listed[0].status), (1, BenchEntryStatus::Stopped));
            clear_entries(url, id);
        }
    });
}

#[test]
fn lost_start_handles_proxy_4xx_mock_501_and_post_discovery_delete() {
    let mock_dir = folo_test_support::TestDir::new("mcp-bench-mock-501");
    let mock = Benchmarks::Store(Arc::new(folo_server::MockStore::new()));
    let err = mock
        .submit_in(
            "bn_1",
            "mocked".into(),
            true,
            &whole_file(mock_dir.path()),
            THREE,
            &AtomicBool::new(false),
        )
        .unwrap_err();
    assert_eq!((err.status, err.body.code.as_str()), (StatusCode::NOT_IMPLEMENTED, "not_implemented"));
    assert!(!hint(&err).contains("entry 'mocked'") && !hint(&err).contains("may have opened"));

    with_server("mcp-bench-lost-start-edges", |url, id, dir| {
        let via_408 = Forwarder::new(url, |l| {
            if starts_entry(l) { Fate::Raw(408, "request timeout from proxy") } else { Fate::Pass }
        });
        let err = submit_whole(&via_408.url, id, "proxy408", dir).unwrap_err();
        assert_eq!((err.status.as_u16(), err.body.code.as_str()), (408, folo_client::NOT_FOLO));
        assert_hint(&err, &["entry 'proxy408' (be_", "was not found on the server"]);

        let (other, bench) = (http(url), id.to_string());
        let via_post_del = Forwarder::new(url, move |l| {
            if starts_entry(l) {
                return Fate::LoseAnswer;
            }
            if stops_entry(l) {
                let eid = entry_id_from_line(l, true);
                let _ = (other.stop_entry(&bench, eid), other.delete_entry(&bench, eid));
            }
            Fate::Pass
        });
        let err = submit_whole(&via_post_del.url, id, "postdel", dir).unwrap_err();
        assert_hint(&err, &["entry 'postdel' (be_", "was already removed"]);
        assert!(http(url).entries(id).unwrap().is_empty());
    });
}

#[test]
fn refused_distinguishes_unparsed_4xx_and_other_409_codes() {
    with_server("mcp-bench-refused-rules", |url, id, dir| {
        let (via, removals) = Forwarder::counting(url, |l| {
            if finishes_entry(l) { Fate::Raw(404, "<html>not found by proxy</html>") } else { Fate::Pass }
        });
        let e = submit_whole(&via.url, id, "proxy404", dir).unwrap_err();
        assert_eq!(
            (e.status.as_u16(), e.body.code.as_str(), removals.load(Ordering::Relaxed)),
            (404, folo_client::NOT_FOLO, 0)
        );
        let kept = http(url).entries(id).unwrap();
        assert_eq!((kept.len(), kept[0].status), (1, BenchEntryStatus::Running));
        clear_entries(url, id);

        let (via, removals) = Forwarder::counting(url, |l| {
            if finishes_entry(l) { Fate::Answer(409, "bench_frozen") } else { Fate::Pass }
        });
        let e = submit_whole(&via.url, id, "other409", dir).unwrap_err();
        assert_eq!(
            (e.status.as_u16(), e.body.code.as_str(), removals.load(Ordering::Relaxed)),
            (409, "bench_frozen", 1)
        );
        assert_hint(&e, &["was removed"]);
        assert!(http(url).entries(id).unwrap().is_empty());
    });
}

#[test]
fn lost_finish_recovered_done_survives_failed_result_fetch() {
    with_server("mcp-bench-lost-finish-result", |url, id, dir| {
        let via = Forwarder::new(url, |l| {
            if finishes_entry(l) {
                Fate::LoseAnswer
            } else if l.starts_with("GET") && l.contains("/result ") {
                Fate::Never
            } else {
                Fate::Pass
            }
        });
        let who = Contestant::Predictions { path: whole_file(dir), scored: true };
        let state =
            http(&via.url).start_unless(id, who, Some("recovered".into()), &AtomicBool::new(false)).unwrap();
        let h = state.hint.as_deref().unwrap_or_default();
        assert!(
            state.status == BenchEntryStatus::Done
                && state.result.is_none()
                && h.contains("was scored")
                && h.contains("score "),
            "{state:?}"
        );
    });
}

#[test]
fn non_finite_coordinates_report_same_actionable_error_in_direct_and_proxy_modes() {
    with_server("mcp-bench-non-finite-parity", |url, id, dir| {
        let file = dir.join("overflow.jsonl");
        std::fs::write(&file, "{\"image\":\"1\",\"boxes\":[{\"class\":0,\"score\":0.5,\"x1\":1e100,\"y1\":0,\"x2\":3,\"y2\":3}]}\n{\"image\":\"2\",\"boxes\":[]}\n").unwrap();
        let err = submit(url, id, "overflow", &file).unwrap_err();
        assert_eq!(err.body.code, "invalid_arguments");
        for needle in ["line 1", "image '1'", "box 1", "not a finite number"] {
            assert!(err.body.message.contains(needle));
        }
        assert!(http(url).entries(id).unwrap().is_empty());

        let mut lines = vec![
            r#"{"image":"1","boxes":[{"class":0,"score":1e100,"x1":0,"y1":0,"x2":3,"y2":3}]}"#.to_string(),
        ];
        lines.extend((2..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)));
        let unscored = write_jsonl(dir, "unscored_score_overflow.jsonl", &lines);
        assert_eq!(
            http(url)
                .submit_in(id, "unscored".into(), false, &unscored, THREE, &AtomicBool::new(false))
                .unwrap()
                .status,
            BenchEntryStatus::Done
        );
    });
}

#[test]
fn multipart_conflict_reports_exact_file_line_and_non_contradictory_cleanup_hint() {
    with_server("mcp-bench-multipart-line", |url, id, dir| {
        let err = submit(url, id, "wrong-row", &conflict_file(dir)).unwrap_err();
        assert_eq!(err.body.code, "invalid_body");
        assert!(
            err.body.message.contains("line 5 (image '1', unchanged)")
                && !err.body.message.contains("prediction 1")
        );
        assert_hint(&err, &["'wrong-row'", "was removed", "fix the predictions file and run again"]);
        assert!(!hint(&err).contains(RETRY_PART_HINT) && http(url).entries(id).unwrap().is_empty());

        let intra = dir.join("intra.jsonl");
        std::fs::write(&intra, "{\"image\":\"1\",\"boxes\":[]}\n\n{\"image\":\"1\",\"boxes\":[{\"class\":0,\"score\":0.5,\"x1\":5,\"y1\":5,\"x2\":15,\"y2\":15}]}\n").unwrap();
        let err = submit(url, id, "intra", &intra).unwrap_err();
        assert!(err.body.message.contains("line 3 (image '1', unchanged) repeats line 1 with other boxes"));
    });
}

#[test]
fn cleanup_replaces_retry_hint_when_entry_already_deleted_but_keeps_it_when_unread() {
    with_server("mcp-bench-cleanup-gone", |url, id, dir| {
        let file = conflict_file(dir);
        let (other, bench) = (http(url), id.to_string());
        let via = Forwarder::new(url, move |l| {
            if reads_entry(l) {
                let eid = entry_id_from_line(l, false);
                let _ = (other.stop_entry(&bench, eid), other.delete_entry(&bench, eid));
            }
            Fate::Pass
        });
        let err = submit(&via.url, id, "already-gone", &file).unwrap_err();
        assert_hint(&err, &["was already removed", "fix the predictions file and run again"]);
        assert!(!hint(&err).contains(RETRY_PART_HINT));

        let via_unread = Forwarder::new(url, |l| if reads_entry(l) { Fate::Never } else { Fate::Pass });
        let err = submit(&via_unread.url, id, "unread", &file).unwrap_err();
        assert_hint(&err, &["its state could not be read", RETRY_PART_HINT]);
        clear_entries(url, id);
    });
}
