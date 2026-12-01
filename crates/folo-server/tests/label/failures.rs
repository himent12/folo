//! When calls fail: unreadable replies, CLI errors, garbage, timeouts, what start refuses, and the
//! mock without agent labeling.

use folo_server::api::*;
use folo_server::label::agent::BUSY;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{Fixture, Http, Step, boxes_reply, fixture, paid};

const OVERLOADED: &str =
    r#"API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;

fn seq() -> Value {
    json!({ "agent": "claude", "batch": 1, "parallel": 1 })
}

async fn run_script(
    tag: &str,
    steps: Vec<Step>,
    n: u8,
    body: Value,
) -> (TestDir, Fixture, LabelJob, LabelJob) {
    let t = TestDir::new(tag);
    let f = fixture(&t.join("home"), steps);
    let job = f.job_with_images(n).await;
    let done = f.run_idle(&job.id, body).await;
    (t, f, job, done)
}

#[tokio::test]
async fn replies_that_cannot_be_read_fail_their_images_only() {
    let partial = json!({ "images": [{ "image": 2, "boxes": [
        { "label": "truck", "box": [0, 0, 500, 500] },
        { "label": "Person", "box": [100, 50, 200, 100] },
    ] }] });
    let steps = vec![
        Step::Reply("I'm sorry, I can't see any images.".into()),
        Step::Reply("{\"oops\": true}".into()),
        Step::Reply(format!("```json\n{partial}\n```")),
    ];
    let (_t, f, job, done) =
        run_script("label-bad-replies", steps, 4, json!({ "agent": "claude", "parallel": 1 })).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, run.failed), (Some(LabelOutcome::Completed), 1, 3));
    assert_eq!((run.usage.calls, f.agent.calls()), (3, 3));
    assert_eq!(done.counts, LabelCounts { images: 4, pending: 0, labeled: 1, failed: 3, boxes: 1 });

    let page = f.images(&job.id, "").await;
    use LabelImageStatus::{Failed, Labeled};
    let st: Vec<_> = page.images.iter().map(|i| (i.status, i.boxes.len())).collect();
    assert_eq!(st, [(Failed, 0), (Failed, 0), (Failed, 0), (Labeled, 1)]);
    assert!(page.images[0].error.as_deref().unwrap().starts_with("the reply is not the JSON asked for"));
    assert_eq!(page.images[2].error.as_deref(), Some("the agent's reply left this image out"));
    assert_eq!(page.images[3].boxes, [BBox { class: 1, x1: 100.0, y1: 50.0, x2: 200.0, y2: 100.0 }]);
    let logs = f.logs(&job.id).await;
    let text: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(text.iter().any(|m| m.starts_with("call 1: the reply has no JSON object; asking once more")));
    assert!(text.iter().any(|m| m.starts_with("call 2: 1 box dropped")));

    let again = f.start(&job.id, json!({ "agent": "claude" })).await;
    assert_eq!(again.run.unwrap().total, 3);
    let done = f.idle(&job.id).await;
    assert_eq!(done.counts, LabelCounts { images: 4, pending: 0, labeled: 4, failed: 0, boxes: 4 });
    assert!(f.images(&job.id, "").await.images.iter().all(|i| i.error.is_none()));
    assert_eq!((done.usage.calls, done.run.unwrap().usage.calls), (5, 2));
}

#[tokio::test]
async fn a_cli_error_ends_the_run_before_more_calls_are_made() {
    let steps = vec![Step::Reply(boxes_reply(1, "car")), Step::Fail("Invalid API key · Please run /login")];
    let (_t, f, job, done) = run_script("label-cli-error", steps, 6, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(run.outcome, Some(LabelOutcome::Failed));
    assert_eq!(
        (run.error.as_deref(), run.hint.as_deref()),
        (Some("Invalid API key · Please run /login"), Some("sign in first"))
    );
    assert_eq!((f.agent.calls(), run.done, run.failed, run.total), (2, 1, 0, 6));
    assert_eq!(done.counts, LabelCounts { images: 6, pending: 5, labeled: 1, failed: 0, boxes: 1 });
    let logs = f.logs(&job.id).await;
    let last = logs.lines.last().unwrap();
    assert!(
        last.level == LogLevel::Error && last.message.starts_with("Claude Code stopped: Invalid API key")
    );

    let again = f.start(&job.id, json!({ "agent": "claude" })).await;
    assert_eq!((again.run.unwrap().total, f.idle(&job.id).await.counts.labeled), (5, 6));
}

#[tokio::test]
async fn a_passing_fault_is_asked_again_once_and_the_run_goes_on() {
    let steps = vec![
        Step::Fail(OVERLOADED),
        Step::Reply(boxes_reply(1, "car")),
        Step::FailPaid("stream disconnected before completion: error sending request"),
        Step::FailPaid("exceeded retry limit, last status: 503 Service Unavailable"),
    ];
    let (_t, f, job, done) = run_script("label-transient", steps, 3, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, run.failed), (Some(LabelOutcome::Completed), 2, 1));
    assert_eq!((f.agent.calls(), run.usage.calls), (5, 4));
    assert_eq!((run.usage.input_tokens, done.usage), (2 * 1000 + 2 * paid().input_tokens, run.usage));
    let err1 = f.images(&job.id, "").await.images[1].error.clone();
    assert_eq!(err1.as_deref(), Some("exceeded retry limit, last status: 503 Service Unavailable"));
    let logs = f.logs(&job.id).await;
    let text: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(
        text.iter().any(|m| m.starts_with("call 1: API Error: 529") && m.ends_with("asking again in 0 s"))
    );
    assert!(text.iter().any(|m| m.starts_with("call 2: stream disconnected")));
}

#[tokio::test]
async fn passing_faults_in_a_row_end_the_run_and_a_usage_limit_ends_it_at_once() {
    let (_t, f, _, done) =
        run_script("label-transient-run", (0..6).map(|_| Step::Fail(OVERLOADED)).collect(), 5, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, f.agent.calls(), run.hint.as_deref()),
        (Some(LabelOutcome::Failed), 6, Some(BUSY))
    );
    assert!(run.error.unwrap().starts_with("3 calls in a row failed; the last one: API Error: 529"));
    assert_eq!(done.counts, LabelCounts { images: 5, pending: 2, labeled: 0, failed: 3, boxes: 0 });

    let limit = "You've hit your session limit · resets 3pm (Europe/Berlin)";
    let (_t, f, _, done) = run_script("label-usage-limit", vec![Step::Fail(limit)], 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, f.agent.calls(), run.error.as_deref()),
        (Some(LabelOutcome::Failed), 1, Some(limit))
    );
    assert!(
        run.hint.unwrap().starts_with("the account's usage limit was reached (resets 3pm (Europe/Berlin))")
    );

    let rate = "API Error: 429 Rate limit reached. Please try again in 0.05s.";
    let (_t, f, _, done) =
        run_script("label-rate-limit", vec![Step::Fail(rate)], 1, json!({ "agent": "claude" })).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, f.agent.calls()), (Some(LabelOutcome::Completed), 1, 2));
}

#[tokio::test]
async fn a_status_that_is_no_fault_keeps_the_hint_its_text_would_get_out_of_the_run() {
    let steps = vec![Step::FailStatus("API Error: 503 Service Unavailable", 400)];
    let (_t, f, _, done) = run_script("label-status-hint", steps, 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, f.agent.calls()), (Some(LabelOutcome::Failed), 1));
    assert_eq!(
        (run.error.as_deref(), run.hint.as_deref()),
        (Some("API Error: 503 Service Unavailable"), None)
    );
}

#[tokio::test]
async fn a_batch_makes_two_calls_at_most_whatever_made_them_fail() {
    let steps = vec![
        Step::FailPaid("API Error: 503 Service Unavailable"),
        Step::Reply("Sure! Here are the boxes.".into()),
        Step::Fail("API Error: 503 Service Unavailable"),
    ];
    let (_t, f, job, done) = run_script("label-mixed-failures", steps, 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.failed, f.agent.calls()),
        (Some(LabelOutcome::Completed), 1, 1, 4)
    );
    assert_eq!((run.usage.calls, run.usage.input_tokens), (3, paid().input_tokens + 2 * 1000));
    assert_eq!(f.images(&job.id, "").await.images[0].error.as_deref(), Some("the reply has no JSON object"));
}

#[tokio::test]
async fn an_image_whose_every_box_was_dropped_fails_instead_of_looking_empty() {
    let reply = json!({ "images": [{ "image": 1, "boxes": [["car", 300, 150, 400, 200]] }, { "image": 2, "boxes": [] }] });
    let (_t, f, job, done) = run_script(
        "label-all-dropped",
        vec![Step::Reply(reply.to_string())],
        2,
        json!({ "agent": "claude" }),
    )
    .await;
    assert_eq!(done.counts, LabelCounts { images: 2, pending: 0, labeled: 1, failed: 1, boxes: 0 });
    let page = f.images(&job.id, "").await;
    assert!(
        page.images[0]
            .error
            .as_deref()
            .unwrap()
            .starts_with("the one box the agent gave this image was dropped")
    );
    assert_eq!((page.images[1].status, page.images[1].error.as_deref()), (LabelImageStatus::Labeled, None));
}

#[tokio::test]
async fn a_failed_relabel_keeps_the_labels_and_their_review() {
    let t = TestDir::new("label-failed-relabel");
    let g = || Step::Reply("Sure! Here are the boxes you asked for.".into());
    let f = fixture(&t.join("home"), vec![g(), g(), Step::Timeout]);
    let job = f.job_with_images(3).await;
    let ids: Vec<String> = f.images(&job.id, "").await.images.into_iter().map(|i| i.id).collect();
    let saved = json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 90, "y2": 60 }] });
    for id in &ids[..2] {
        f.put_img(&job.id, id, saved.clone()).await;
    }

    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0], ids[2]], "batch": 2 })).await;
    let done = f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, run.failed), (Some(LabelOutcome::Completed), 0, 1));
    assert_eq!(done.counts, LabelCounts { images: 3, pending: 0, labeled: 2, failed: 1, boxes: 2 });
    let page = f.images(&job.id, "").await.images;
    assert_eq!(
        (page[0].status, page[0].source, page[0].reviewed, page[0].boxes.len()),
        (LabelImageStatus::Labeled, Some(LabelSource::Manual), true, 1)
    );
    assert!(page[0].error.as_deref().unwrap().starts_with("Claude Code did not answer"));
    assert_eq!(
        (page[2].status, page[2].error.as_deref()),
        (LabelImageStatus::Failed, Some("the reply has no JSON object"))
    );
    assert_eq!(f.images(&job.id, "?status=labeled&reviewed=true").await.total, 2);
    let ds: Dataset =
        f.app.created(&format!("/api/label/jobs/{}/dataset", job.id), json!({ "val_fraction": 0 })).await;
    assert_eq!(ds.splits, Splits { train: 2, val: 0, test: 0 });

    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let again = &f.images(&job.id, "").await.images[0];
    assert_eq!(
        (again.source, again.reviewed, again.error.as_deref()),
        (Some(LabelSource::Agent), false, None)
    );
}

#[tokio::test]
async fn an_agent_that_only_returns_garbage_is_given_up_on_after_three_calls() {
    let steps = (0..6).map(|_| Step::Reply("Sure! Here are the boxes you asked for.".into())).collect();
    let (_t, f, _, done) = run_script("label-garbage", steps, 6, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, f.agent.calls(), run.usage.calls), (Some(LabelOutcome::Failed), 3, 3));
    assert!(
        run.error.unwrap().starts_with("3 calls in a row failed; the last one: the reply has no JSON object")
    );
    assert_eq!(done.counts, LabelCounts { images: 6, pending: 4, labeled: 0, failed: 2, boxes: 0 });
}

#[tokio::test]
async fn calls_that_time_out_in_a_row_end_the_run() {
    let steps = vec![Step::Timeout, Step::Timeout, Step::Timeout];
    let (_t, f, _, done) = run_script("label-timeouts", steps, 5, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, f.agent.calls()), (Some(LabelOutcome::Failed), 3));
    assert!(
        run.error.unwrap().starts_with("3 calls in a row failed; the last one: Claude Code did not answer")
    );
    assert_eq!(done.counts, LabelCounts { images: 5, pending: 2, labeled: 0, failed: 3, boxes: 0 });
}

#[tokio::test]
async fn start_refuses_what_it_cannot_run() {
    let t = TestDir::new("label-start-errors");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(1).await;
    let start = format!("/api/label/jobs/{}/start", job.id);

    f.app.err_post(&start, json!({ "agent": "gemini" }), 422, "invalid_body").await;
    let e = f.app.err_post(&start, json!({ "agent": "codex" }), 501, "not_supported").await;
    assert_eq!(e.message, "Codex is not installed on the server's machine");
    assert_eq!(e.hint.as_deref(), Some("install it"));
    for bad in [
        json!({ "agent": "claude", "model": "x; rm -rf /" }),
        json!({ "agent": "claude", "model": "m".repeat(101) }),
        json!({ "agent": "claude", "batch": 0 }),
        json!({ "agent": "claude", "batch": 17 }),
        json!({ "agent": "claude", "parallel": 9 }),
        json!({ "agent": "claude", "image_ids": ["404"] }),
        json!({ "agent": "claude", "note": "n".repeat(2001) }),
        json!({ "agent": "claude", "fast": true }),
    ] {
        f.app.err_post(&start, bad, 400, "invalid_body").await;
    }
    f.app
        .err_post("/api/label/jobs/lb_nope/start", json!({ "agent": "claude" }), 404, "label_job_not_found")
        .await;
    assert_eq!(f.agent.calls(), 0);
    f.app.err_post(&format!("/api/label/jobs/{}/dataset", job.id), json!({}), 400, "invalid_dataset").await;
    f.app
        .err_post(
            &format!("/api/label/jobs/{}/dataset", job.id),
            json!({ "name": "a\nb" }),
            400,
            "invalid_body",
        )
        .await;

    f.run_idle(&job.id, json!({ "agent": "claude", "model": "claude-opus-5-5[1m]" })).await;
    let asked = f.agent.asked.lock().unwrap()[0].clone();
    assert_eq!(
        (asked.model.as_deref(), asked.effort, asked.fast),
        (Some("claude-opus-5-5[1m]"), LabelEffort::Medium, false)
    );
    let empty = f.job_with_images(0).await;
    let e = f
        .app
        .err_post(
            &format!("/api/label/jobs/{}/start", empty.id),
            json!({ "agent": "claude" }),
            400,
            "invalid_body",
        )
        .await;
    assert!(e.message.contains("the job has no images"));
    let all = f.start(&job.id, json!({ "agent": "claude", "scope": "all" })).await;
    assert_eq!(all.run.unwrap().total, 1);
    f.idle(&job.id).await;
}

#[tokio::test]
async fn the_mock_server_has_no_agent_labeling() {
    let app = Http::mock_app();
    let system: Value = app.get("/api/system").await;
    assert!(!system["features"].as_array().unwrap().contains(&json!("agent_labeling")));
    for uri in ["/api/label/agents", "/api/label/jobs", "/api/label/jobs/lb_1", "/api/label/jobs/lb_1/events"]
    {
        app.err_get(uri, 501, "not_implemented").await;
    }
    app.err_post("/api/label/jobs", json!({ "name": "x", "classes": ["a"] }), 501, "not_implemented").await;
}
