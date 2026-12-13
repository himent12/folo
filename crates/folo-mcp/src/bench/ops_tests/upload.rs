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
    http(url).submit_numbered_records(
        id,
        name.into(),
        true,
        "f",
        records.enumerate().map(|(i, r)| r.map(|p| (i + 1, p))),
        THREE,
        stop,
    )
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
    name: &str,
    status: BenchEntryStatus,
    phrase: &str,
    rem: &AtomicUsize,
) {
    let listed = http(url).entries(id).unwrap();
    let kept = listed.iter().find(|l| l.name == name).expect("entry stays");
    assert_eq!((listed.len(), kept.status, rem.load(Ordering::Relaxed)), (1, status, 0));
    assert_hint(err, &[&format!("'{name}'"), &kept.id, phrase]);
}
fn counted(dir: &Path, during: impl Fn(usize)) -> impl Iterator<Item = Result<BenchPrediction, Error>> {
    let all: Vec<_> = read_predictions(&whole_file(dir)).unwrap().collect();
    let mut n = 0;
    all.into_iter().inspect(move |_| {
        n += 1;
        during(n);
    })
}

fn parts(b: &Benchmarks, id: &str, dir: &Path) {
    let write = |haze_img: &str| {
        let mut lines: Vec<String> = (1..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)).collect();
        lines.extend(
            ["1", "2", "3", haze_img]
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
    assert!(e.body.message.contains("line 8") && e.body.message.contains("99"));
    assert_hint(&e, &["'refused'", "was removed"]);
    assert_eq!(b.entries(id).unwrap().len(), 1);
    let e = b.submit_in(id, "early".into(), true, &write("4"), THREE, &AtomicBool::new(true)).unwrap_err();
    assert_eq!((e.body.code.as_str(), b.entries(id).unwrap().len()), ("interrupted", 1));
}

#[test]
fn in_process_parts_cleanup_and_mock_501() {
    let home = folo_test_support::TestDir::new("mcp-bench-local");
    let (store, id) = bench_store(home.path());
    let b = Benchmarks::Store(store.clone());
    parts(&b, &id, home.path());
    let open = |name: &str| {
        let preds = (1..=4).map(|i| record(&i.to_string(), 0)).collect();
        b.start_entry(
            &id,
            StartBenchEntry {
                contestant: BenchContestantSpec::External { scored: true, open: true, predictions: preds },
                name: Some(name.into()),
                max_images: None,
                conditions: None,
            },
        )
        .unwrap()
    };
    let clean = |e: &BenchEntry| b.clean_up_by_id(&id, &e.id, &named(e), true).into_msg();
    let scored = open("scored");
    b.finish(&id, &scored.id).unwrap();
    assert!(
        clean(&scored).contains("it is done")
            && b.entry(&id, &scored.id).unwrap().status == BenchEntryStatus::Done
    );
    let elsewhere = open("elsewhere");
    b.stop_entry(&id, &elsewhere.id).unwrap();
    assert!(clean(&elsewhere).contains("it is stopped") && b.entry(&id, &elsewhere.id).is_ok());
    let fresh = open("fresh");
    assert!(clean(&fresh).contains("was removed") && b.entry(&id, &fresh.id).is_err());
    folo_server::Store::shutdown(&*store);

    let mock = Benchmarks::Store(Arc::new(folo_server::MockStore::new()));
    let err = mock
        .submit_in("bn_1", "mocked".into(), true, &whole_file(home.path()), THREE, &AtomicBool::new(false))
        .unwrap_err();
    assert_eq!((err.status, err.body.code.as_str()), (StatusCode::NOT_IMPLEMENTED, "not_implemented"));
    assert!(!hint(&err).contains("entry 'mocked'") && !hint(&err).contains("may have opened"));
}

#[test]
fn http_upload_finish_recovery_and_refusal_rules() {
    with_server("mcp-bench-http-finish", |url, id, dir| {
        parts(&http(url), id, dir);
        clear_entries(url, id);

        let (via, rem) = Forwarder::counting(url, finishes_entry);
        let e = submit_whole(&via.url, id, "lost", dir).unwrap();
        assert!(e.status == BenchEntryStatus::Done && e.score.is_some() && rem.load(Ordering::Relaxed) == 0);
        clear_entries(url, id);

        let via_no_res = Forwarder::new(url, |l| {
            if finishes_entry(l) {
                Fate::LoseAnswer
            } else if l.starts_with("GET") && l.contains("/result ") {
                Fate::Never
            } else {
                Fate::Pass
            }
        });
        let st = http(&via_no_res.url)
            .start_unless(
                id,
                Contestant::Predictions { path: whole_file(dir), scored: true },
                Some("recovered".into()),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(
            st.status == BenchEntryStatus::Done
                && st.result.is_none()
                && st.hint.as_deref().unwrap_or("").contains("was scored")
        );
        clear_entries(url, id);

        for (name, fate, want_st, want_code, status, phrase) in [
            ("unsent", Fate::Never, None, None, BenchEntryStatus::Running, "was left"),
            (
                "conflict",
                Fate::Answer(409, "bench_entry_not_open"),
                Some(409),
                Some("bench_entry_not_open"),
                BenchEntryStatus::Running,
                "was left",
            ),
            (
                "broken",
                Fate::Answer(500, "internal"),
                Some(500),
                Some("internal"),
                BenchEntryStatus::Running,
                "was left",
            ),
            (
                "busy",
                Fate::Answer(503, "busy"),
                Some(503),
                Some("busy"),
                BenchEntryStatus::Running,
                "was left",
            ),
        ] {
            let (via, rem) =
                Forwarder::counting(url, move |l| if finishes_entry(l) { fate } else { Fate::Pass });
            let e = submit_whole(&via.url, id, name, dir).unwrap_err();
            if let (Some(st), Some(c)) = (want_st, want_code) {
                assert_eq!((e.status.as_u16(), e.body.code.as_str()), (st, c));
            }
            assert_kept(url, id, &e, name, status, phrase, &rem);
            clear_entries(url, id);
        }

        let (via, rem) = Forwarder::counting(url, |l| finishes_entry(l) || reads_entry(l));
        assert_kept(
            url,
            id,
            &submit_whole(&via.url, id, "unread", dir).unwrap_err(),
            "unread",
            BenchEntryStatus::Done,
            "could not be read",
            &rem,
        );
        clear_entries(url, id);

        for (fate, name, st, code, rem_want) in [
            (Fate::Raw(404, "<html>not found</html>"), "proxy404", 404, folo_client::NOT_FOLO, 0),
            (Fate::Answer(409, "bench_frozen"), "other409", 409, "bench_frozen", 1),
        ] {
            let (via, rem) =
                Forwarder::counting(url, move |l| if finishes_entry(l) { fate } else { Fate::Pass });
            let e = submit_whole(&via.url, id, name, dir).unwrap_err();
            assert_eq!(
                (e.status.as_u16(), e.body.code.as_str(), rem.load(Ordering::Relaxed)),
                (st, code, rem_want)
            );
            if rem_want == 1 {
                assert_hint(&e, &["was removed"]);
            }
            clear_entries(url, id);
        }

        let short = write_jsonl(
            dir,
            "short.jsonl",
            &["1", "2", "3"].map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)),
        );
        let (via, rem) = Forwarder::counting(url, |_| false);
        let e = submit(&via.url, id, "short", &short).unwrap_err();
        assert!(
            e.body.code == "invalid_body"
                && rem.load(Ordering::Relaxed) == 1
                && e.body.message.contains("'4'")
                && http(url).entries(id).unwrap().is_empty()
        );
        assert_hint(&e, &["was removed"]);

        let (via, rem) = Forwarder::counting(url, reads_entry);
        assert_kept(
            url,
            id,
            &submit(&via.url, id, "bad", &bad_file(dir)).unwrap_err(),
            "bad",
            BenchEntryStatus::Running,
            "could not be read",
            &rem,
        );
        clear_entries(url, id);
        let via = Forwarder::new(url, stops_entry);
        let e = submit(&via.url, id, "bad", &bad_file(dir)).unwrap_err();
        assert!(e.body.message.contains("line 4") && http(url).entries(id).unwrap().is_empty());
        assert_hint(&e, &["was removed"]);
    });
}

#[test]
fn http_upload_races_lost_starts_interrupts_and_error_lines() {
    with_server("mcp-bench-http-races", |url, id, dir| {
        let (other, bench) = (http(url), id.to_string());
        let via = Forwarder::new(url, move |l| {
            if finishes_entry(l) {
                other.finish(&bench, entry_id_from_line(l, true)).unwrap();
            }
            false
        });
        assert_eq!(submit_whole(&via.url, id, "raced", dir).unwrap().status, BenchEntryStatus::Done);
        clear_entries(url, id);

        let rest: Vec<BenchPrediction> =
            read_predictions(&whole_file(dir)).unwrap().skip(3).map(Result::unwrap).collect();
        let (other, bench, stops) = (http(url), id.to_string(), Arc::new(AtomicUsize::new(0)));
        let seen = stops.clone();
        let via = Forwarder::new(url, move |l| {
            if stops_entry(l) {
                seen.fetch_add(1, Ordering::Relaxed);
            }
            if l.starts_with("POST") && l.contains("/predictions ") {
                let eid = entry_id_from_line(l, true);
                other.add_predictions(&bench, eid, rest.clone()).unwrap();
                other.finish(&bench, eid).unwrap();
            }
            false
        });
        let e = submit_whole(&via.url, id, "raced-part", dir).unwrap_err();
        assert_eq!((e.body.code.as_str(), stops.load(Ordering::Relaxed)), ("bench_entry_not_open", 0));
        assert_hint(&e, &["it is done"]);
        clear_entries(url, id);

        // Conditional stop races (finished / stopped / lost 409).
        let file = bad_file(dir);
        let (other, bench) = (http(url), id.to_string());
        let via_fin = Forwarder::new(url, move |l| {
            if stops_entry(l) {
                let eid = entry_id_from_line(l, true);
                other.add_predictions(&bench, eid, vec![record("4", 0)]).unwrap();
                other.finish(&bench, eid).unwrap();
            }
            Fate::Pass
        });
        assert_hint(
            &submit(&via_fin.url, id, "raced-fin", &file).unwrap_err(),
            &["'raced-fin'", "it is done"],
        );
        assert_eq!(http(url).entries(id).unwrap()[0].status, folo_api::BenchEntryStatus::Done);
        clear_entries(url, id);
        for (name, fate) in [("raced-stop", Fate::Pass), ("raced-lost-409", Fate::LoseAnswer)] {
            let (other, bench) = (http(url), id.to_string());
            let via = Forwarder::new(url, move |l| {
                if stops_entry(l) {
                    other.stop_entry(&bench, entry_id_from_line(l, true)).unwrap();
                    return fate;
                }
                Fate::Pass
            });
            assert_hint(
                &submit(&via.url, id, name, &file).unwrap_err(),
                &[&format!("'{name}'"), "it is stopped"],
            );
            assert_eq!(http(url).entries(id).unwrap()[0].status, folo_api::BenchEntryStatus::Stopped);
            clear_entries(url, id);
        }

        // Lost start variants: cleaned up, legacy fallback, unread, never arrived, proxy 408, post-discovery delete.
        let via = Forwarder::new(url, starts_entry);
        assert_hint(
            &submit_whole(&via.url, id, " opened ", dir).unwrap_err(),
            &["entry 'opened' (be_", "was removed"],
        );
        assert!(http(url).entries(id).unwrap().is_empty());
        let legacy = crate::proxy::HttpStore::new(&via.url, None)
            .assume_features(vec![folo_api::FEATURE_VISION_BENCH.into()]);
        assert_hint(
            &Benchmarks::Http(Arc::new(legacy))
                .submit_in(id, " legacy ".into(), true, &whole_file(dir), THREE, &AtomicBool::new(false))
                .unwrap_err(),
            &["may have opened an entry named 'legacy'"],
        );
        clear_entries(url, id);

        let via_un = Forwarder::new(url, |l| starts_entry(l) || reads_entry(l));
        let e = submit_whole(&via_un.url, id, " stranded ", dir).unwrap_err();
        assert_hint(
            &e,
            &[
                &format!("entry 'stranded' ({})", http(url).entries(id).unwrap()[0].id),
                "its state could not be read",
            ],
        );
        clear_entries(url, id);

        for (fate, name, want_408) in
            [(Fate::Never, " never ", false), (Fate::Raw(408, "timeout"), "proxy408", true)]
        {
            let via = Forwarder::new(url, move |l| if starts_entry(l) { fate } else { Fate::Pass });
            let e = submit_whole(&via.url, id, name, dir).unwrap_err();
            if want_408 {
                assert_eq!((e.status.as_u16(), e.body.code.as_str()), (408, folo_client::NOT_FOLO));
            }
            assert_hint(&e, &[&format!("entry '{}' (be_", name.trim()), "was not found on the server"]);
        }
        let (other, bench) = (http(url), id.to_string());
        let via_del = Forwarder::new(url, move |l| {
            if starts_entry(l) {
                return Fate::LoseAnswer;
            }
            if stops_entry(l) {
                let eid = entry_id_from_line(l, true);
                let _ = (other.stop_entry(&bench, eid), other.delete_entry(&bench, eid));
            }
            Fate::Pass
        });
        assert_hint(
            &submit_whole(&via_del.url, id, "postdel", dir).unwrap_err(),
            &["entry 'postdel' (be_", "was already removed"],
        );

        // Interrupts during start request and during record reads.
        let (stop, read) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (flag, cnt) = (stop.clone(), read.clone());
        let via_int = Forwarder::new(url, move |l| {
            if starts_entry(l) {
                flag.store(true, Ordering::Relaxed);
            }
            false
        });
        let e = submit_recs(
            &via_int.url,
            id,
            "stopped",
            counted(dir, move |n| cnt.store(n, Ordering::Relaxed)),
            &stop,
        )
        .unwrap_err();
        assert_eq!((e.body.code.as_str(), read.load(Ordering::Relaxed)), ("interrupted", 3));
        assert_hint(&e, &["was removed"]);

        let (parts_n, opens_n) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (sp, so) = (parts_n.clone(), opens_n.clone());
        let via_cnt = Forwarder::new(url, move |l| {
            if l.contains("/predictions ") {
                sp.fetch_add(1, Ordering::Relaxed);
            }
            if starts_entry(l) {
                so.fetch_add(1, Ordering::Relaxed);
            }
            false
        });
        for (name, stop_at, want_parts, want_opens) in [("s2", 4, 0, 1), ("s3", 3, 0, 1)] {
            let (st, rd) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
            let (f, c) = (st.clone(), rd.clone());
            let e = submit_recs(
                &via_cnt.url,
                id,
                name,
                counted(dir, move |n| {
                    c.store(n, Ordering::Relaxed);
                    if n == stop_at {
                        f.store(true, Ordering::Relaxed);
                    }
                }),
                &st,
            )
            .unwrap_err();
            assert_eq!(
                (
                    e.body.code.as_str(),
                    parts_n.load(Ordering::Relaxed),
                    opens_n.load(Ordering::Relaxed),
                    rd.load(Ordering::Relaxed)
                ),
                ("interrupted", want_parts, want_opens, stop_at)
            );
        }

        // Non-finite coords, multipart conflict line numbers, and RETRY_PART_HINT replacement.
        let ovf = dir.join("overflow.jsonl");
        std::fs::write(&ovf, "{\"image\":\"1\",\"boxes\":[{\"class\":0,\"score\":0.5,\"x1\":1e100,\"y1\":0,\"x2\":3,\"y2\":3}]}\n").unwrap();
        let e = submit(url, id, "ovf", &ovf).unwrap_err();
        assert!(
            e.body.code == "invalid_arguments"
                && e.body.message.contains("line 1")
                && e.body.message.contains("not a finite number")
        );
        let mut ulines = vec![
            r#"{"image":"1","boxes":[{"class":0,"score":1e100,"x1":0,"y1":0,"x2":3,"y2":3}]}"#.to_string(),
        ];
        ulines.extend((2..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)));
        assert_eq!(
            http(url)
                .submit_in(
                    id,
                    "unscored".into(),
                    false,
                    &write_jsonl(dir, "u.jsonl", &ulines),
                    THREE,
                    &AtomicBool::new(false)
                )
                .unwrap()
                .status,
            BenchEntryStatus::Done
        );
        clear_entries(url, id);

        let cf = conflict_file(dir);
        let e = submit(url, id, "wrong-row", &cf).unwrap_err();
        assert!(
            e.body.code == "invalid_body"
                && e.body.message.contains("line 5 (image '1', unchanged)")
                && !hint(&e).contains(RETRY_PART_HINT)
        );
        assert_hint(&e, &["'wrong-row'", "was removed", "fix the predictions file and run again"]);
        let intra = dir.join("intra.jsonl");
        std::fs::write(&intra, "{\"image\":\"1\",\"boxes\":[]}\n\n{\"image\":\"1\",\"boxes\":[{\"class\":0,\"score\":0.5,\"x1\":5,\"y1\":5,\"x2\":15,\"y2\":15}]}\n").unwrap();
        assert!(
            submit(url, id, "intra", &intra)
                .unwrap_err()
                .body
                .message
                .contains("line 3 (image '1', unchanged) repeats line 1 with other boxes")
        );

        let (other, bench) = (http(url), id.to_string());
        let via_gone = Forwarder::new(url, move |l| {
            if reads_entry(l) {
                let eid = entry_id_from_line(l, false);
                let _ = (other.stop_entry(&bench, eid), other.delete_entry(&bench, eid));
            }
            Fate::Pass
        });
        let e = submit(&via_gone.url, id, "gone", &cf).unwrap_err();
        assert!(!hint(&e).contains(RETRY_PART_HINT));
        assert_hint(&e, &["was already removed", "fix the predictions file and run again"]);
        let via_unr = Forwarder::new(url, |l| if reads_entry(l) { Fate::Never } else { Fate::Pass });
        assert_hint(
            &submit(&via_unr.url, id, "unr", &cf).unwrap_err(),
            &["its state could not be read", RETRY_PART_HINT],
        );
    });
}
