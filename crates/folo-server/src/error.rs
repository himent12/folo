//! The API error envelope (`{ "error": { code, message, hint } }`) and axum extractors.

use axum::Json;
use axum::extract::multipart::{MultipartError, MultipartRejection};
use axum::extract::rejection::{BytesRejection, JsonRejection, PathRejection, QueryRejection};
use axum::extract::{FromRequest, FromRequestParts};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use folo_api::{ApiError, ErrorBody};

/// An API error: HTTP status plus JSON envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// HTTP status.
    pub status: StatusCode,
    /// Body.
    pub body: ApiError,
}

/// Result alias for store and handler code.
pub type Result<T, E = Error> = std::result::Result<T, E>;

macro_rules! error_ctors {
    ($($(#[$m:meta])* pub fn $name:ident => $status:ident, $code:literal;)*) => {
        $(
            $(#[$m])*
            pub fn $name(message: impl Into<String>) -> Error {
                Error::new(StatusCode::$status, $code, message)
            }
        )*
    };
}

impl Error {
    crate::util::delegate_methods! {
        /// Creates an error with status, code, and message.
        pub fn new(status: StatusCode, code: &str, message: impl Into<String>) -> Error => Error { status, body: ApiError { code: code.into(), message: message.into(), hint: None } };
        /// Attaches a user-facing hint.
        pub fn hint(mut self, hint: impl Into<String>) -> Error => { self.body.hint = Some(hint.into()); self };
        /// `409` conflict with a specific code.
        pub fn conflict(code: &str, message: impl Into<String>) -> Error => Error::new(StatusCode::CONFLICT, code, message);
        /// `409 run_not_active`.
        pub fn run_not_active(id: &str, status: &str) -> Error => Error::conflict("run_not_active", format!("run '{id}' is already {status}")).hint("nothing to stop: the run has finished; run_status (GET /api/runs/{id}) has its result");
        /// `501 not_implemented`.
        pub fn not_implemented(what: &str) -> Error => Error::new(StatusCode::NOT_IMPLEMENTED, "not_implemented", format!("{what} is not implemented yet")).hint("this server cannot do that yet; see docs/API.md for what each mode supports");
        /// `500 io_error` formatted as `"{op} {path}: {err}"`.
        pub fn io_at(op: &str, path: &std::path::Path, err: impl std::fmt::Display) -> Error => Error::io(format!("{op} {}: {err}", path.display()));
        /// Maps a multipart field failure.
        pub fn multipart(field: &str, e: MultipartError) -> Error => multipart_error(e.status(), &format!("field `{field}`"), e.body_text());
    }

    error_ctors! {
        /// `400 bad_request`.
        pub fn bad_request => BAD_REQUEST, "bad_request";
        /// `400 invalid_body`.
        pub fn invalid_body => BAD_REQUEST, "invalid_body";
        /// `400 invalid_config`.
        pub fn invalid_config => BAD_REQUEST, "invalid_config";
        /// `400 invalid_query`.
        pub fn invalid_query => BAD_REQUEST, "invalid_query";
        /// `400 invalid_dataset`.
        pub fn invalid_dataset => BAD_REQUEST, "invalid_dataset";
        /// `413 payload_too_large`.
        pub fn payload_too_large => PAYLOAD_TOO_LARGE, "payload_too_large";
        /// `500 internal`.
        pub fn internal => INTERNAL_SERVER_ERROR, "internal";
        /// `500 io_error`.
        pub fn io => INTERNAL_SERVER_ERROR, "io_error";
    }

    /// `404 <what>_not_found` with a discovery hint.
    pub fn not_found(what: &str, id: &str) -> Error {
        let hint = match what {
            "image" => "list_dataset_images (MCP) or GET /api/datasets/{id}/images lists a dataset's images".into(),
            "label_job" => {
                "list_label_jobs (MCP), `folo label jobs` or GET /api/label/jobs lists the labeling jobs that exist"
                    .into()
            }
            _ => format!("list_{what}s (MCP) or GET /api/{what}s lists the {what}s that exist"),
        };
        Error::new(
            StatusCode::NOT_FOUND,
            &format!("{what}_not_found"),
            format!("{} '{id}' does not exist", what.replace('_', " ")),
        )
        .hint(hint)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: {}", self.status.as_u16(), self.body.code, self.body.message)
    }
}

impl std::error::Error for Error {}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (self.status, Json(ErrorBody { error: self.body })).into_response()
    }
}

impl From<JsonRejection> for Error {
    fn from(r: JsonRejection) -> Error {
        let status = r.status();
        let code = match r {
            JsonRejection::MissingJsonContentType(_) => "unsupported_media_type",
            JsonRejection::BytesRejection(_) if status == StatusCode::PAYLOAD_TOO_LARGE => {
                "payload_too_large"
            }
            _ => "invalid_body",
        };
        Error::new(status, code, r.body_text())
    }
}

impl From<QueryRejection> for Error {
    fn from(r: QueryRejection) -> Error {
        Error::new(StatusCode::BAD_REQUEST, "invalid_query", r.body_text())
    }
}

impl From<PathRejection> for Error {
    fn from(r: PathRejection) -> Error {
        Error::new(StatusCode::BAD_REQUEST, "invalid_path", r.body_text())
    }
}

impl From<BytesRejection> for Error {
    fn from(r: BytesRejection) -> Error {
        if r.status() == StatusCode::PAYLOAD_TOO_LARGE {
            Error::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", r.body_text())
                .hint("send the stream in smaller parts: Upload.max_part_bytes is the largest part this server takes")
        } else {
            Error::new(StatusCode::BAD_REQUEST, "invalid_body", r.body_text())
        }
    }
}

fn multipart_error(status: StatusCode, what: &str, text: String) -> Error {
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        Error::new(status, "payload_too_large", format!("{what}: {text}"))
            .hint("uploads are limited to 64 MiB")
    } else {
        Error::new(
            if status.is_client_error() { status } else { StatusCode::BAD_REQUEST },
            "invalid_body",
            format!("{what}: {text}"),
        )
    }
}

impl From<MultipartRejection> for Error {
    fn from(r: MultipartRejection) -> Error {
        multipart_error(r.status(), "multipart", r.body_text())
    }
}

/// `Json<T>` whose rejection is our error envelope.
#[derive(FromRequest)]
#[from_request(via(axum::Json), rejection(Error))]
pub struct ApiJson<T>(pub T);

fn is_octet_stream_media_type(value: &str) -> bool {
    let is_tchar = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
    let is_qdtext = |b: u8| b == b'\t' || (0x20..=0x7E).contains(&b) || b >= 0x80;
    let skip_ows = |b: &[u8], i: &mut usize| {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t') {
            *i += 1;
        }
    };
    let b = value.as_bytes();
    let mut i = 0;
    skip_ows(b, &mut i);
    let start = i;
    while i < b.len() && !matches!(b[i], b';' | b' ' | b'\t') {
        i += 1;
    }
    if !value[start..i].eq_ignore_ascii_case("application/octet-stream") {
        return false;
    }
    loop {
        skip_ows(b, &mut i);
        if i == b.len() {
            return true;
        }
        if b[i] != b';' {
            return false;
        }
        i += 1;
        skip_ows(b, &mut i);
        let name_start = i;
        while i < b.len() && is_tchar(b[i]) {
            i += 1;
        }
        if i == name_start || b.get(i) != Some(&b'=') || i + 1 >= b.len() {
            return false;
        }
        i += 1;
        if b[i] == b'"' {
            i += 1;
            let mut closed = false;
            while i < b.len() {
                match b[i] {
                    b'\\' if i + 1 < b.len() && is_qdtext(b[i + 1]) => i += 2,
                    b'\\' => return false,
                    b'"' => {
                        i += 1;
                        closed = true;
                        break;
                    }
                    c if is_qdtext(c) => i += 1,
                    _ => return false,
                }
            }
            if !closed {
                return false;
            }
        } else {
            let val_start = i;
            while i < b.len() && is_tchar(b[i]) {
                i += 1;
            }
            if i == val_start {
                return false;
            }
        }
    }
}

/// Raw `application/octet-stream` body extractor rejecting into our error envelope.
pub struct ApiBytes(pub axum::body::Bytes);

impl<S: Send + Sync> FromRequest<S> for ApiBytes {
    type Rejection = Error;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<ApiBytes> {
        let mut headers = req.headers().get_all(axum::http::header::CONTENT_TYPE).iter();
        let ok = matches!((headers.next(), headers.next()), (Some(v), None) if v.to_str().ok().is_some_and(is_octet_stream_media_type));
        if !ok {
            return Err(Error::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                "expected request with `Content-Type: application/octet-stream`",
            ));
        }
        Ok(ApiBytes(axum::body::Bytes::from_request(req, state).await?))
    }
}

/// `Path<T>` whose rejection is our error envelope.
#[derive(FromRequestParts)]
#[from_request(via(axum::extract::Path), rejection(Error))]
pub struct ApiPath<T>(pub T);

/// `Query<T>` whose rejection is our error envelope.
#[derive(FromRequestParts)]
#[from_request(via(axum::extract::Query), rejection(Error))]
pub struct ApiQuery<T>(pub T);

/// Defines concise typed error constructor functions with status, code, message, and optional hint.
macro_rules! define_err_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) => $status:ident, $code:literal, $msg:expr, $hint:expr; )*) => {
        $(
            $(#[$m])*
            $vis fn $name($($arg: $ty),*) -> $crate::error::Error {
                $crate::error::Error::new(axum::http::StatusCode::$status, $code, $msg).hint($hint)
            }
        )*
    };
}
pub(crate) use define_err_fns;
