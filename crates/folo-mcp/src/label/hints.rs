//! Front-end-specific hints for labeling errors (MCP tools vs `folo label` CLI).

use super::CreateFailed;
use crate::errors::Error;

/// Who the error is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Front {
    /// An agent, through the MCP tools.
    Mcp,
    /// A person or a script, through `folo label` / `folo bench`.
    Cli,
}

/// `e` with a hint in `front`'s words (errors whose code has nothing to add keep their hint).
pub fn decorate(mut e: Error, front: Front) -> Error {
    let mcp = front == Front::Mcp;
    let pick = |m: &'static str, c: &'static str| if mcp { m } else { c };
    let msg = e.body.message.as_str();
    let hint = match e.body.code.as_str() {
        "label_job_not_found" => {
            Some(pick("list_label_jobs lists the jobs", "`folo label jobs` lists the jobs"))
        }
        "image_not_found" if !msg.contains("no longer") => Some(pick(
            "list_label_images lists the job's images",
            "`folo label images JOB` lists the job's images",
        )),
        "label_boxes_changed" => Some(pick(
            "view the image again (view_label_image with its image_id) and redo the edit on the boxes it lists",
            "`folo label view JOB IMAGE` shows the boxes now; redo the edit on them",
        )),
        "label_job_active" if msg.contains("agent run") || msg.contains("with the agent") => Some(pick(
            "wait for the run (label_status), or end it with stop_labeling",
            "wait for the run (`folo label status JOB`), or end it with `folo label stop JOB`",
        )),
        "label_job_not_active" => Some(pick(
            "label_status has the last run's result",
            "`folo label status JOB` has the last run's result",
        )),
        "invalid_body" if msg.starts_with("nothing to label") => Some(pick(
            "add images (create_label_job with job_id), or send scope: \"all\" to label every image again",
            "add images (`folo label add JOB PATH`), or pass --all to label every image again",
        )),
        "invalid_dataset" if msg.contains("no labeled image") => Some(pick(
            "label images first: start_labeling, or set_label_boxes",
            "label images first: `folo label start JOB`, or `folo label set`",
        )),
        "not_supported" if msg.contains("is not installed") => {
            let other = pick("start_labeling with another agent", "--agent with another one");
            let install = e.body.hint.as_deref().unwrap_or("install it on the server's machine");
            e.body.hint = Some(format!("{other} (claude, codex or antigravity), or: {install}"));
            None
        }
        "invalid_arguments" if !mcp => Some("see `folo label <command> --help`"),
        _ => None,
    };
    if let Some(h) = hint {
        e.body.hint = Some(h.to_string());
    }
    e
}

/// Formats a failed create in `front`'s words, naming how to add remaining paths if a job was already made.
pub fn create_failed(f: CreateFailed, front: Front) -> Error {
    let e = decorate(f.error, front);
    match f.made {
        Some(id) => {
            let how = match front {
                Front::Mcp => format!("create_label_job with job_id: \"{id}\""),
                Front::Cli => format!("`folo label add {id} PATH`"),
            };
            e.hint(format!("job {id} was made with the paths before this one; add the rest with {how}"))
        }
        None => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::StatusCode;

    #[test]
    fn hints_name_the_front_ends_own_commands() {
        let e = || Error::conflict("label_job_active", "labeling job 'lj_1' has an agent run in progress; x");
        assert!(decorate(e(), Front::Mcp).body.hint.unwrap().contains("stop_labeling"));
        assert!(decorate(e(), Front::Cli).body.hint.unwrap().contains("folo label stop"));
        let nothing =
            Error::new(StatusCode::BAD_REQUEST, "invalid_body", "nothing to label: every image is labeled")
                .hint("send \"scope\": \"all\"");
        assert!(decorate(nothing, Front::Cli).body.hint.unwrap().contains("--all"));
        let hint = create_failed(
            CreateFailed { error: Error::bad_request("no such folder"), made: Some("lj_9".into()) },
            Front::Mcp,
        )
        .body
        .hint
        .unwrap();
        assert!(hint.contains("job_id: \"lj_9\"") && !hint.contains("  "), "{hint}");
        let gone =
            Error::new(StatusCode::NOT_FOUND, "image_not_found", "2 images no longer on disk, such as a.jpg")
                .hint("put the folder back where it was");
        assert_eq!(decorate(gone, Front::Mcp).body.hint.unwrap(), "put the folder back where it was");
        assert!(
            decorate(
                Error::new(StatusCode::NOT_FOUND, "image_not_found", "image 'x' does not exist"),
                Front::Mcp
            )
            .body
            .hint
            .unwrap()
            .contains("list_label_images")
        );
        let missing_agent = || {
            Error::new(StatusCode::NOT_IMPLEMENTED, "not_supported", "Codex is not installed")
                .hint("Install Codex")
        };
        for (front, needle) in [(Front::Mcp, "start_labeling"), (Front::Cli, "--agent")] {
            let h = decorate(missing_agent(), front).body.hint.unwrap();
            assert!(h.contains(needle) && h.contains("(claude, codex or antigravity)"), "{h}");
        }
    }
}
