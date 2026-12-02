//! Errors (docs/API.md, *Errors*): the body of every non-2xx response.

use serde::{Deserialize, Serialize};

api_structs! {
    /// The body of every non-2xx response: `{ "error": { "code", "message", "hint" } }`.
    ErrorBody { pub error: ApiError => "The error itself." }
    /// A machine-readable error: a stable `code`, a human `message` and an optional `hint` on how to fix it.
    ApiError {
        pub code: String => "Stable snake_case code, e.g. `dataset_not_found`. See the table in `docs/API.md`.",
        pub message: String => "Human-readable message.",
        #[serde(default)] pub hint: Option<String> =>
            "What to do about it, if there is something useful to say. Always serialized (`null` when absent).",
    }
}
