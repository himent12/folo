//! Private, one-job worker protocol for Colab. The controller configures each dedicated
//! server once. Only the leader gets the peer URLs and short-lived worker credentials.
//! No account credentials, worker tokens or peer addresses go in the run or its events.

mod mailbox;
mod reduce;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_client::Client;
use folo_vision::train::swarm::{BLOCK_ELEMENTS, Block, Boundary, Exchange, Swarm};
use serde::{Deserialize, Serialize};

use crate::error::{ApiBytes, ApiPath, Error, Result};
use crate::{AppState, Store};
use mailbox::{Key, Mailbox};

pub(crate) const PROTOCOL: &str = "colab_swarm_worker_v2";
const TIMEOUT: Duration = Duration::from_secs(15 * 60);
const BLOCK_BYTES: usize = BLOCK_ELEMENTS * 4;

// Neither type implements Debug. The token is for a single disposable runtime.
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Peer {
    pub url: String,
    pub token: String,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Assignment {
    pub name: String,
    pub rank: usize,
    pub size: usize,
    pub images: usize,
    pub budget_s: u64,
    pub peers: Vec<Peer>,
}

struct Group {
    assignment: Assignment,
    deadline: Instant,
    peers: Vec<Client>,
}

/// A single-use, in-memory exchange. Absent on ordinary servers and never persisted.
pub struct Worker {
    loopback: bool,
    group: OnceLock<Group>,
    joined: AtomicBool,
    mailbox: Mailbox,
}

impl Worker {
    pub(crate) fn new(loopback: bool) -> Self {
        Self { loopback, group: OnceLock::new(), joined: false.into(), mailbox: Mailbox::default() }
    }

    pub(crate) fn size(&self) -> Option<usize> {
        self.group.get().map(|g| g.assignment.size)
    }

    fn configure(&self, assignment: Assignment) -> Result<()> {
        let a = &assignment;
        let expected = if a.rank == 0 { a.size.saturating_sub(1) } else { 0 };
        if !(2..=folo_api::MAX_SWARM_SIZE as usize).contains(&a.size)
            || a.rank >= a.size
            || a.images < a.size
            || !(1..=folo_api::MAX_MAX_HOURS as u64 * 3600).contains(&a.budget_s)
            || a.name.is_empty()
            || a.peers.len() != expected
        {
            return Err(Error::bad_request("invalid swarm worker assignment"));
        }
        let mut peers = Vec::with_capacity(expected);
        for (i, p) in a.peers.iter().enumerate() {
            let local = self.loopback
                && p.url
                    .strip_prefix("http://127.0.0.1:")
                    .is_some_and(|port| port.parse::<u16>().is_ok_and(|n| n > 0));
            if !(local || folo_cloud::colab::is_valid_tunnel_url(&p.url))
                || p.token.len() != 64
                || !p.token.bytes().all(|b| b.is_ascii_hexdigit())
                || a.peers[..i].iter().any(|other| other.url == p.url || other.token == p.token)
            {
                return Err(Error::bad_request("invalid swarm peer"));
            }
            peers.push(
                Client::with_timeouts(&p.url, Duration::from_secs(8), Duration::from_secs(60))
                    .token(&p.token),
            );
        }
        let deadline = Instant::now() + Duration::from_secs(a.budget_s);
        if let Err(replay) = self.group.set(Group { assignment, deadline, peers })
            && self.group.get().expect("already assigned").assignment != replay.assignment
        {
            return Err(Error::conflict("run_active", "this worker already belongs to another swarm"));
        }
        Ok(())
    }

    pub(crate) fn join(self: &Arc<Self>, name: &str, images: usize) -> folo_vision::Result<Swarm> {
        let Some(g) = self.group.get() else {
            return Err(folo_vision::Error::Config("unassigned swarm worker".into()));
        };
        let a = &g.assignment;
        if a.name != name || a.images != images || self.joined.swap(true, Ordering::SeqCst) {
            return Err(folo_vision::Error::Config(
                "swarm worker or dataset does not match assignment".into(),
            ));
        }
        Swarm::new(a.rank, a.size, self.clone())
    }

    pub(crate) fn close(&self) {
        self.mailbox.close();
    }
}

impl Exchange for Worker {
    fn average(&self, block: Block, values: &mut [f32], stop: &AtomicBool) -> folo_vision::Result<()> {
        let g = self.group.get().expect("joined");
        if g.assignment.rank == 0 {
            reduce::average(&g.peers, block, values, stop)
        } else {
            let key = Key::Data(block);
            if let Some(reply) = self.mailbox.exchange(key, reduce::encode(values), stop, g.deadline)? {
                for (dst, value) in values.iter_mut().zip(reduce::decode(&reply)) {
                    *dst = value;
                }
            }
            Ok(())
        }
    }

    fn peer_scalers(&self, epoch: u32, stop: &AtomicBool) -> folo_vision::Result<Vec<folo_nn::GradScaler>> {
        reduce::peer_scalers(&self.group.get().expect("joined").peers, epoch, stop)
    }

    fn finish(&self, boundary: &mut Boundary, stop: &AtomicBool) -> folo_vision::Result<()> {
        let g = self.group.get().expect("joined");
        if g.assignment.rank == 0 {
            reduce::finish(&g.peers, boundary, stop)
        } else {
            let scale = boundary.scaler.as_deref().unwrap_or("null").as_bytes().to_vec();
            if let Some(reply) = self.mailbox.exchange(Key::End(boundary.epoch), scale, stop, g.deadline)? {
                *boundary = serde_json::from_slice(&reply)
                    .map_err(|_| folo_vision::Error::Failed("invalid swarm boundary".into()))?;
            }
            Ok(())
        }
    }
}

fn worker(s: &dyn Store) -> Result<&Worker> {
    s.swarm_worker().ok_or_else(|| Error::not_implemented("dedicated Colab worker exchange"))
}

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/swarm", post(configure).layer(DefaultBodyLimit::max(16 << 10)))
        .route(
            "/swarm/blocks/{epoch}/{batch}/{part}/{layout}/{images}",
            get(read).put(write).layer(DefaultBodyLimit::max(BLOCK_BYTES)),
        )
        .route(
            "/swarm/boundary/{epoch}",
            get(read_scaler).put(boundary).layer(DefaultBodyLimit::max(256 << 10)),
        )
}

async fn configure(
    State(st): State<AppState>,
    body: std::result::Result<Json<Assignment>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<bool>> {
    let Json(assignment) = body.map_err(|_| Error::bad_request("invalid swarm assignment"))?;
    worker(&*st.store)?.configure(assignment)?;
    Ok(Json(true))
}

async fn read(
    State(st): State<AppState>,
    ApiPath(block): ApiPath<Block>,
) -> Result<impl axum::response::IntoResponse> {
    read_pending(st, Key::Data(block)).await
}

async fn read_scaler(
    State(st): State<AppState>,
    ApiPath(epoch): ApiPath<u32>,
) -> Result<impl axum::response::IntoResponse> {
    read_pending(st, Key::End(epoch)).await
}

async fn read_pending(st: AppState, key: Key) -> Result<impl axum::response::IntoResponse> {
    let bytes = crate::routes::blocking(&st, move |s| worker(s)?.mailbox.read(key)).await?;
    let status = if bytes.is_empty() { StatusCode::NO_CONTENT } else { StatusCode::OK };
    Ok((status, [(header::CACHE_CONTROL, "private, no-store")], bytes))
}

async fn write(
    State(st): State<AppState>,
    ApiPath(block): ApiPath<Block>,
    ApiBytes(bytes): ApiBytes,
) -> Result<Json<bool>> {
    Ok(Json(worker(&*st.store)?.mailbox.submit(Key::Data(block), bytes)?))
}

async fn boundary(
    State(st): State<AppState>,
    ApiPath(epoch): ApiPath<u32>,
    ApiBytes(bytes): ApiBytes,
) -> Result<Json<bool>> {
    Ok(Json(worker(&*st.store)?.mailbox.submit(Key::End(epoch), bytes)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Options, RealStore, Server, Token};
    use axum::body::Body;
    use axum::http::Request;
    use folo_test_support::TestDir;
    use tower::ServiceExt;

    #[tokio::test]
    async fn only_authenticated_dedicated_workers_accept_assignments() {
        let dir = TestDir::new("swarm-router");
        let request = |authorized: bool| {
            let mut builder = Request::post("/api/swarm").header(header::CONTENT_TYPE, "application/json");
            if authorized {
                builder = builder.header(header::AUTHORIZATION, "Bearer disposable");
            }
            builder
                .body(Body::from(r#"{"name":"train","rank":1,"size":2,"images":3,"budget_s":60,"peers":[]}"#))
                .unwrap()
        };
        for (dedicated, protected) in [(false, true), (true, false), (true, true)] {
            let store =
                RealStore::open(dir.join(format!("{dedicated}-{protected}"))).colab_swarm_worker(dedicated);
            let token = if protected { Token::new("disposable") } else { None };
            let app = Server::new(Arc::new(store), Options { token, ..Options::default() }).router();
            if dedicated && protected {
                let denied = app.clone().oneshot(request(false)).await.unwrap();
                assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
                assert_eq!(app.oneshot(request(true)).await.unwrap().status(), StatusCode::OK);
            } else {
                assert_eq!(app.oneshot(request(true)).await.unwrap().status(), StatusCode::NOT_FOUND);
            }
        }
    }

    #[test]
    fn assignment_is_single_use_and_accepts_only_dedicated_tunnels() {
        let worker = Arc::new(Worker::new(false));
        let lead = |url: &str| Assignment {
            name: "train".into(),
            rank: 0,
            size: 2,
            images: 5,
            budget_s: 60,
            peers: vec![Peer { url: url.into(), token: "a".repeat(64) }],
        };
        for invalid in ["http://127.0.0.1:7878", "https://example.org", "https://a.trycloudflare.com/path"] {
            assert!(worker.configure(lead(invalid)).is_err());
        }
        let repeat = || lead("https://a.trycloudflare.com");
        worker.configure(repeat()).unwrap();
        worker.configure(repeat()).unwrap();
        assert!(worker.configure(lead("https://b.trycloudflare.com")).is_err());
        assert!(worker.join("wrong", 5).is_err());
        assert!(worker.join("train", 4).is_err());
        assert_eq!(worker.join("train", 5).unwrap().size(), 2);
        assert!(worker.join("train", 5).is_err());
    }
}
