//! Requests per call and bytes per second of [`folo_client::Client`] against an in-process keep-alive HTTP server.
//!
//! `cargo bench -p folo-client --bench client -- [rounds] [filter]` prints one `name<TAB>median_us` line per case, so
//! two builds of this binary can be run in turns and compared.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use folo_client::Client;
use folo_client::transfer::{Control, PART_BYTES, download, upload};

const MIB: usize = 1024 * 1024;
const FILE: usize = 64 * MIB;

/// Serves `/api/bytes/{n}`, ranges of `/api/file`, JSON of `/api/json/{n}` and the upload endpoints on one connection.
fn serve(stream: TcpStream, data: &[u8]) -> Option<()> {
    stream.set_nodelay(true).ok()?;
    let mut out = stream.try_clone().ok()?;
    let mut input = BufReader::with_capacity(256 * 1024, stream);
    let mut sink = vec![0u8; MIB];
    let mut received = 0u64;
    loop {
        let mut request = String::new();
        if input.read_line(&mut request).ok()? == 0 {
            return None;
        }
        let (mut length, mut range) = (0u64, None);
        loop {
            let mut line = String::new();
            input.read_line(&mut line).ok()?;
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            let (name, value) = line.split_once(": ")?;
            if name.eq_ignore_ascii_case("content-length") {
                length = value.parse().ok()?;
            } else if name.eq_ignore_ascii_case("range") {
                let (from, to) = value.strip_prefix("bytes=")?.split_once('-')?;
                range = Some((from.parse::<usize>().ok()?, to.parse::<usize>().ok()?));
            }
        }
        let mut left = length;
        while left > 0 {
            let n = input.read(&mut sink[..left.min(MIB as u64) as usize]).ok()?;
            if n == 0 {
                return None;
            }
            left -= n as u64;
        }
        let path = request.split(' ').nth(1)?.strip_prefix("/api")?;
        let sized = |prefix: &str| path.strip_prefix(prefix).and_then(|n| n.parse::<usize>().ok());
        let session = |bytes: u64, part: u64| {
            format!(
                r#"{{"id":"up_1","kind":"model","name":"m","part":{part},"received_bytes":{bytes},"max_part_bytes":{PART_BYTES},"expires":""}}"#
            )
        };
        let (mut status, mut extra, mut json) = ("200 OK", String::new(), String::new());
        let mut body: &[u8] = &[];
        if let Some(n) = sized("/bytes/") {
            body = &data[..n];
        } else if let Some(n) = sized("/json/") {
            json = format!("[{}]", vec![r#"{"id":"r_1","loss":0.123,"epoch":12}"#; n].join(","));
        } else if path == "/file" {
            let (from, to) = range?;
            let to = to.min(FILE - 1);
            (status, extra) = (
                "206 Partial Content",
                format!("Content-Range: bytes {from}-{to}/{FILE}\r\nETag: \"v\"\r\n"),
            );
            body = &data[from..=to];
        } else if path == "/uploads" {
            received = 0;
            json = format!(r#"{{"upload":{}}}"#, session(0, 0));
        } else if path.contains("/parts/") {
            received += length;
            json = session(received, received.div_ceil(PART_BYTES));
        } else {
            json = "{}".into();
        }
        if !json.is_empty() {
            body = json.as_bytes();
        }
        let head = format!("HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\n\r\n", body.len());
        out.write_all(head.as_bytes()).and_then(|()| out.write_all(body)).ok()?;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let rounds: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(9);
    let filter = args.get(1).cloned().unwrap_or_default();
    let data: &'static [u8] = Vec::leak((0..FILE).map(|i| (i * 31 % 251) as u8).collect());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = Client::new(&format!("http://{}", listener.local_addr().unwrap()));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || serve(stream, data));
        }
    });

    let bench = |name: &str, repeats: usize, call: &mut dyn FnMut()| {
        if !name.contains(&filter) {
            return;
        }
        call();
        let mut took: Vec<Duration> = (0..rounds)
            .map(|_| {
                let start = Instant::now();
                (0..repeats).for_each(|_| call());
                start.elapsed() / repeats as u32
            })
            .collect();
        took.sort();
        println!("{name}\t{:.1}", took[rounds / 2].as_secs_f64() * 1e6);
    };

    bench("GET JSON, 1 item", 200, &mut || drop(client.get::<serde_json::Value>("/json/1").unwrap()));
    bench("GET JSON, 5000 items", 10, &mut || drop(client.get::<serde_json::Value>("/json/5000").unwrap()));
    for (label, bytes) in [("64 KiB", 64 * 1024), ("1 MiB", MIB), ("32 MiB", 32 * MIB)] {
        let path = format!("/bytes/{bytes}");
        bench(&format!("get_bytes, {label}"), (8 * MIB / bytes).clamp(1, 50), &mut || {
            assert_eq!(client.get_bytes(&path).unwrap().1.len(), bytes);
        });
        bench(&format!("get_bytes_limited, {label}"), (8 * MIB / bytes).clamp(1, 50), &mut || {
            assert_eq!(client.get_bytes_limited(&path, FILE as u64).unwrap().1.len(), bytes);
        });
    }
    bench("get_range, 8 MiB", 2, &mut || {
        assert_eq!(client.get_range("/file", 0..PART_BYTES, None).unwrap().bytes.len() as u64, PART_BYTES);
    });
    bench("get_range_to a sink, 64 MiB", 1, &mut || {
        let part =
            client.get_range_to("/file", 0..FILE as u64, None, &mut std::io::sink(), || false).unwrap();
        assert_eq!(part.written, FILE as u64);
    });
    bench("put, 8 MiB", 2, &mut || {
        drop(client.put::<serde_json::Value>("/uploads/up_1/parts/0", &data[..8 * MIB]).unwrap())
    });

    let dir = folo_test_support::TestDir::new("client-bench");
    let path = dir.path().join("file");
    let mut progress = |_| {};
    let mut control = Control { progress: &mut progress, stop: &|| false, backoff: Duration::from_millis(1) };
    bench("download to a file, 64 MiB", 1, &mut || {
        assert_eq!(download(&client, "/file", &path, &mut control).unwrap().bytes, FILE as u64);
    });
    let request = folo_api::CreateUpload {
        kind: folo_api::UploadKind::Model,
        name: "m".into(),
        format: folo_api::DatasetFormat::Auto,
        fingerprint: None,
        bytes: Some(FILE as u64),
    };
    bench("upload, 64 MiB in 64 KiB writes", 1, &mut || {
        upload(&client, &request, |w| data.chunks(64 * 1024).try_for_each(|c| w.write_all(c)), &mut control)
            .unwrap();
    });
}
