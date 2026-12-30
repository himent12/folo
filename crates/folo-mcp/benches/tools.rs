//! Latency of MCP requests as an agent sees them: JSON-RPC in, JSON-RPC out.
//!
//! `cargo bench -p folo-mcp --bench tools -- [rounds] [round_trip_ms] [filter]` runs each request on the embedded mock
//! store and through `--server` against a loopback `folo serve` that is `round_trip_ms` away (default 10). It prints
//! one `name<TAB>median_us` line per case, so two builds of this binary can be run in turns and compared.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use folo_mcp::{Backend, FoloMcp, Options};
use folo_server::{MockStore, Server, Store};
use rmcp::ServiceExt;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, ReadHalf, WriteHalf};

/// Forwards connections to `upstream` as if it were `round_trip` away: a connection costs one, then each request one.
fn far_away(upstream: SocketAddr, round_trip: Duration) -> SocketAddr {
    fn pipe(mut from: TcpStream, mut to: TcpStream, wait: Duration) {
        let mut buf = vec![0u8; 256 * 1024];
        while let Ok(n @ 1..) = from.read(&mut buf) {
            std::thread::sleep(wait);
            if to.write_all(&buf[..n]).is_err() {
                break;
            }
        }
        let _ = to.shutdown(std::net::Shutdown::Write);
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for client in listener.incoming().flatten() {
            std::thread::spawn(move || {
                std::thread::sleep(round_trip);
                let server = TcpStream::connect(upstream).unwrap();
                let _ = (client.set_nodelay(true), server.set_nodelay(true));
                let (up, down) = (client.try_clone().unwrap(), server.try_clone().unwrap());
                std::thread::spawn(move || pipe(down, client, Duration::ZERO));
                pipe(up, server, round_trip);
            });
        }
    });
    addr
}

struct Agent {
    input: WriteHalf<DuplexStream>,
    output: BufReader<ReadHalf<DuplexStream>>,
    id: u64,
}

impl Agent {
    async fn connect(server: FoloMcp) -> Agent {
        let (near, far) = tokio::io::duplex(1 << 20);
        tokio::spawn(async move { server.serve(far).await.unwrap().waiting().await });
        let (output, input) = tokio::io::split(near);
        let mut agent = Agent { input, output: BufReader::new(output), id: 0 };
        let hello = json!({ "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": { "name": "bench", "version": "1" } });
        agent.request("initialize", hello).await;
        agent.send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })).await;
        agent
    }

    async fn send(&mut self, message: Value) {
        self.input.write_all(format!("{message}\n").as_bytes()).await.unwrap();
    }

    async fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(json!({ "jsonrpc": "2.0", "id": self.id, "method": method, "params": params })).await;
        let mut line = String::new();
        self.output.read_line(&mut line).await.unwrap();
        let mut answer: Value = serde_json::from_str(&line).unwrap();
        assert!(answer["id"] == self.id && answer["result"]["isError"] != true, "{method}: {line}");
        answer["result"].take()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let rounds: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(9);
    let round_trip = Duration::from_millis(args.get(1).and_then(|a| a.parse().ok()).unwrap_or(10));
    let filter = args.get(2).cloned().unwrap_or_default();
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    let dir = folo_test_support::TestDir::new("mcp-bench");
    let photo = dir.path().join("photo.png");
    image::RgbImage::from_fn(1280, 720, |x, y| image::Rgb([(x * y) as u8, (x ^ y) as u8, (x + 3 * y) as u8]))
        .save(&photo)
        .unwrap();
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = listener.local_addr().unwrap();
        let store = Arc::new(MockStore::new());
        let runs: Vec<String> = store.list_runs().unwrap().into_iter().map(|r| r.id).collect();
        let sampled = runs.iter().find_map(|id| {
            let samples = store.run_samples(id, None).ok().filter(|s| !s.samples.is_empty())?;
            Some((id.clone(), samples.epoch))
        });
        tokio::spawn(Server::new(store, Default::default()).serve(listener, std::future::pending()));
        let options = Options {
            data_dir: dir.path().to_path_buf(),
            read_only: false,
            confine: false,
            device: "cpu".into(),
            published_weights: None,
        };
        let url = format!("http://{}", far_away(upstream, round_trip));
        for (place, backend) in
            [("embedded", Backend::Mock), ("proxied", Backend::Proxy { url, token: None, tls_ca: None })]
        {
            let mut agent = Agent::connect(folo_mcp::build(backend, options.clone()).unwrap()).await;
            let tool = |name: &str, args: Value| ("tools/call", json!({ "name": name, "arguments": args }));
            let compared = |n: usize| {
                tool("compare_runs", json!({ "run_ids": runs.iter().cycle().take(n).collect::<Vec<_>>() }))
            };
            let model = agent.request("tools/call", tool("list_models", json!({})).1).await;
            let model = &model["structuredContent"]["items"][0]["id"];
            let mut cases = vec![
                ("tools/list", ("tools/list", json!({}))),
                ("folo_info", tool("folo_info", json!({}))),
                ("list_runs", tool("list_runs", json!({}))),
                ("run_status", tool("run_status", json!({ "run_id": runs[0], "log_lines": 200 }))),
                ("compare_runs, 2 runs", compared(2)),
                ("compare_runs, 8 runs", compared(8)),
                ("predict, 1280x720 PNG", tool("predict", json!({ "model_id": model, "image_path": photo }))),
            ];
            if let Some((run, epoch)) = &sampled {
                cases.push((
                    "sample grid",
                    ("resources/read", json!({ "uri": format!("folo://runs/{run}/samples/{epoch}") })),
                ));
            }
            for (name, (method, params)) in cases {
                let name = format!("{place}: {name}");
                if !name.contains(&filter) {
                    continue;
                }
                agent.request(method, params.clone()).await;
                let mut took = Vec::new();
                for _ in 0..rounds {
                    let start = Instant::now();
                    agent.request(method, params.clone()).await;
                    took.push(start.elapsed());
                }
                took.sort();
                println!("{name}\t{:.1}", took[rounds / 2].as_secs_f64() * 1e6);
            }
        }
    });
    runtime.shutdown_background();
}
