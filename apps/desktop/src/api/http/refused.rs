//! Fast loopback refused-port check on Windows via `SIO_TCP_INITIAL_RTO` (disables SYN retries so
//! closed loopback ports fail in ~1 ms instead of ~2 s). Connected sockets are switched back to
//! blocking mode and handed to [`super::server::probe_through`] so no throwaway connection is made.

use std::fmt;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Upper bound on the loopback check.
pub const DEADLINE: Duration = Duration::from_millis(100);

/// Blocking loopback TCP socket established by [`check`], reused by the health probe.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct ConnectedStream {
    /// Declared first so the socket closes before `_wsa` releases Winsock.
    stream: TcpStream,
    #[cfg(windows)]
    _wsa: win::Wsa,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl ConnectedStream {
    pub fn stream(&self) -> &TcpStream {
        &self.stream
    }
}

impl fmt::Debug for ConnectedStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConnectedStream").field("peer", &self.stream.peer_addr().ok()).finish()
    }
}

impl ureq::unversioned::transport::ShutdownHandle for ConnectedStream {
    fn shutdown(&self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }
}

/// Outcome of [`check`].
#[derive(Debug)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum Found {
    Nothing,
    Listener(Option<ConnectedStream>),
    Unsure,
}

impl Found {
    pub fn is_nothing(&self) -> bool {
        matches!(self, Found::Nothing)
    }

    #[cfg(all(test, windows))]
    pub fn is_listener(&self) -> bool {
        matches!(self, Found::Listener(_))
    }

    #[cfg(test)]
    pub fn is_unsure(&self) -> bool {
        matches!(self, Found::Unsure)
    }
}

/// Probe loopback addresses of `url` directly within [`DEADLINE`] (Windows only; `Unsure` elsewhere).
pub fn check(url: &str) -> Found {
    check_within(url, DEADLINE)
}

fn check_within(url: &str, limit: Duration) -> Found {
    if !cfg!(windows) {
        return Found::Unsure;
    }
    let deadline = Instant::now() + limit;
    let Ok(uri) = url.parse::<ureq::http::Uri>() else { return Found::Unsure };
    let Some(host) = uri.host() else { return Found::Unsure };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let port = uri.port_u16().unwrap_or(if uri.scheme_str() == Some("https") { 443 } else { 80 });
    if !host.eq_ignore_ascii_case("localhost") && host.parse::<std::net::IpAddr>().is_err() {
        return Found::Unsure;
    }
    let Ok(addrs) = (host, port).to_socket_addrs() else { return Found::Unsure };
    let addrs: Vec<SocketAddr> = addrs.collect();
    if addrs.is_empty() || !addrs.iter().all(|a| a.ip().is_loopback()) {
        return Found::Unsure;
    }
    connect_all(&addrs, deadline, &Instant::now)
}

#[cfg(windows)]
enum AddrState {
    Pending(win::Socket),
    Connected(win::Socket),
    Refused,
}

#[cfg(windows)]
fn connect_all(addrs: &[SocketAddr], deadline: Instant, now: &dyn Fn() -> Instant) -> Found {
    use windows_sys::Win32::Networking::WinSock::FD_SETSIZE;
    if addrs.len() > FD_SETSIZE as usize || now() >= deadline {
        return Found::Unsure;
    }
    let Some(wsa) = win::Wsa::start() else { return Found::Unsure };
    let mut states: Vec<AddrState> = Vec::with_capacity(addrs.len());
    for addr in addrs {
        match win::start_connect(addr, deadline, now) {
            win::Started::Pending(s) => states.push(AddrState::Pending(s)),
            win::Started::Refused => states.push(AddrState::Refused),
            win::Started::Connected(s) => {
                if states.iter().all(|st| matches!(st, AddrState::Refused)) {
                    drop(states);
                    return Found::Listener(into_connected(wsa, s));
                }
                states.push(AddrState::Connected(s));
                break;
            }
            win::Started::Other => return Found::Unsure,
        }
    }
    wait(wsa, states, deadline, now)
}

/// Switches a connected Winsock socket to blocking mode; `wsa` precedes `s` so the socket closes first.
#[cfg(windows)]
fn into_connected(wsa: win::Wsa, s: win::Socket) -> Option<ConnectedStream> {
    use std::os::windows::io::FromRawSocket;
    use windows_sys::Win32::Networking::WinSock::{FIONBIO, ioctlsocket};
    let mut non_blocking = 0u32;
    // SAFETY: `s` is our live connected socket; `non_blocking` outlives the call.
    if unsafe { ioctlsocket(s.0, FIONBIO, &mut non_blocking) } != 0 {
        drop(s);
        return None;
    }
    // SAFETY: live blocking TCP socket transferred to TcpStream (dropped before `_wsa`).
    let stream = unsafe { TcpStream::from_raw_socket(s.into_raw() as u64) };
    Some(ConnectedStream { stream, _wsa: wsa })
}

#[cfg(windows)]
fn find_pending(states: &mut [AddrState], raw: usize) -> Option<&mut AddrState> {
    states.iter_mut().find(|st| matches!(st, AddrState::Pending(s) if s.0 == raw))
}

/// Wait on non-blocking connections in resolver order; `wsa` precedes `states` so sockets drop first.
#[cfg(windows)]
fn wait(wsa: win::Wsa, mut states: Vec<AddrState>, deadline: Instant, now: &dyn Fn() -> Instant) -> Found {
    use windows_sys::Win32::Networking::WinSock::{
        FD_SET, SO_ERROR, SOCKET_ERROR, SOL_SOCKET, TIMEVAL, WSAECONNREFUSED, getsockopt, select,
    };
    loop {
        if let Some(first_conn) = states.iter().position(|st| matches!(st, AddrState::Connected(_))) {
            states.truncate(first_conn + 1);
        }
        match states.iter().position(|st| !matches!(st, AddrState::Refused)) {
            None => return if now() >= deadline { Found::Unsure } else { Found::Nothing },
            Some(i) if matches!(states[i], AddrState::Connected(_)) => {
                let AddrState::Connected(s) = std::mem::replace(&mut states[i], AddrState::Refused) else {
                    unreachable!()
                };
                drop(states);
                return Found::Listener(into_connected(wsa, s));
            }
            Some(_) => {}
        }
        let left = deadline.saturating_duration_since(now());
        if left.is_zero() {
            return Found::Unsure;
        }
        let (mut connected, mut failed, mut count) = (FD_SET::default(), FD_SET::default(), 0usize);
        for st in &states {
            if let AddrState::Pending(s) = st {
                connected.fd_array[count] = s.0;
                failed.fd_array[count] = s.0;
                count += 1;
            }
        }
        connected.fd_count = count as u32;
        failed.fd_count = count as u32;
        let micros = left.as_micros().max(1);
        let tv = TIMEVAL { tv_sec: (micros / 1_000_000) as i32, tv_usec: (micros % 1_000_000) as i32 };
        // SAFETY: sets contain only our live sockets and outlive `select`; first arg is ignored on Winsock.
        let ready = unsafe { select(0, std::ptr::null_mut(), &mut connected, &mut failed, &tv) };
        if ready < 0 {
            return Found::Unsure;
        }
        if ready == 0 {
            continue;
        }
        for &raw in &connected.fd_array[..connected.fd_count as usize] {
            if let Some(slot) = find_pending(&mut states, raw) {
                let AddrState::Pending(s) = std::mem::replace(slot, AddrState::Refused) else {
                    unreachable!()
                };
                *slot = AddrState::Connected(s);
            }
        }
        for &raw in &failed.fd_array[..failed.fd_count as usize] {
            let (mut error, mut len) = (0i32, size_of::<i32>() as i32);
            // SAFETY: `raw` is our live socket; `error` and `len` describe a writable i32.
            if unsafe { getsockopt(raw, SOL_SOCKET, SO_ERROR, (&mut error as *mut i32).cast(), &mut len) }
                == SOCKET_ERROR
                || error != WSAECONNREFUSED
            {
                return Found::Unsure;
            }
            if let Some(slot) = find_pending(&mut states, raw) {
                *slot = AddrState::Refused;
            }
        }
    }
}

#[cfg(not(windows))]
fn connect_all(_addrs: &[SocketAddr], _deadline: Instant, _now: &dyn Fn() -> Instant) -> Found {
    Found::Unsure
}

#[cfg(windows)]
mod win {
    use std::net::SocketAddr;
    use std::time::Instant;

    use windows_sys::Win32::Networking::WinSock::{
        AF_INET, AF_INET6, FIONBIO, INVALID_SOCKET, IPPROTO_TCP, SIO_TCP_INITIAL_RTO, SOCK_STREAM, SOCKADDR,
        SOCKADDR_IN, SOCKADDR_IN6, SOCKET, SOCKET_ERROR, TCP_INITIAL_RTO_PARAMETERS, WSACleanup, WSADATA,
        WSAECONNREFUSED, WSAEWOULDBLOCK, WSAGetLastError, WSAIoctl, WSAStartup, closesocket, connect,
        ioctlsocket, socket,
    };

    pub struct Wsa(());

    impl Wsa {
        pub fn start() -> Option<Wsa> {
            Wsa::start_version(0x0202)
        }

        pub fn start_version(version: u16) -> Option<Wsa> {
            // SAFETY: `data` is a writable WSADATA; guard is only constructed on success.
            let ok = unsafe {
                let mut data: WSADATA = std::mem::zeroed();
                WSAStartup(version, &mut data) == 0
            };
            if ok { Some(Wsa(())) } else { None }
        }
    }

    impl Drop for Wsa {
        fn drop(&mut self) {
            // SAFETY: matches successful `WSAStartup` in `start_version`.
            unsafe { WSACleanup() };
        }
    }

    pub struct Socket(pub SOCKET);

    impl Socket {
        pub fn into_raw(self) -> SOCKET {
            let s = self.0;
            std::mem::forget(self);
            s
        }
    }

    impl Drop for Socket {
        fn drop(&mut self) {
            // SAFETY: owned socket, closed only here.
            unsafe { closesocket(self.0) };
        }
    }

    pub struct Addr {
        v4: SOCKADDR_IN,
        v6: SOCKADDR_IN6,
        pub family: u16,
    }

    impl Addr {
        pub fn new(addr: &SocketAddr) -> Addr {
            let mut a = Addr { v4: SOCKADDR_IN::default(), v6: SOCKADDR_IN6::default(), family: 0 };
            match addr {
                SocketAddr::V4(v4) => {
                    a.family = AF_INET;
                    a.v4.sin_family = AF_INET;
                    a.v4.sin_port = v4.port().to_be();
                    a.v4.sin_addr.S_un.S_addr = u32::from_ne_bytes(v4.ip().octets());
                }
                SocketAddr::V6(v6) => {
                    a.family = AF_INET6;
                    a.v6.sin6_family = AF_INET6;
                    a.v6.sin6_port = v6.port().to_be();
                    a.v6.sin6_flowinfo = v6.flowinfo();
                    a.v6.sin6_addr.u.Byte = v6.ip().octets();
                    a.v6.Anonymous.sin6_scope_id = v6.scope_id();
                }
            }
            a
        }

        pub fn raw(&self) -> (*const SOCKADDR, i32) {
            if self.family == AF_INET {
                ((&self.v4 as *const SOCKADDR_IN).cast(), size_of::<SOCKADDR_IN>() as i32)
            } else {
                ((&self.v6 as *const SOCKADDR_IN6).cast(), size_of::<SOCKADDR_IN6>() as i32)
            }
        }
    }

    pub fn tcp_socket(addr: &Addr) -> Option<Socket> {
        // SAFETY: plain socket call; `if`, not `then_some`, so INVALID_SOCKET is never dropped via closesocket.
        let s = unsafe { socket(i32::from(addr.family), SOCK_STREAM, IPPROTO_TCP) };
        if s == INVALID_SOCKET { None } else { Some(Socket(s)) }
    }

    pub enum Started {
        Pending(Socket),
        Refused,
        Connected(Socket),
        Other,
    }

    #[cfg(test)]
    thread_local! {
        static CONNECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[cfg(test)]
    pub fn connects() -> usize {
        CONNECTS.with(std::cell::Cell::get)
    }

    pub fn start_connect(addr: &SocketAddr, deadline: Instant, now: &dyn Fn() -> Instant) -> Started {
        let addr = Addr::new(addr);
        let Some(s) = tcp_socket(&addr) else { return Started::Other };
        let params = TCP_INITIAL_RTO_PARAMETERS { Rtt: u16::MAX, MaxSynRetransmissions: 0xFE };
        let (mut returned, mut non_blocking) = (0u32, 1u32);
        let (name, len) = addr.raw();
        // SAFETY: `s`, `params`, `returned`, `non_blocking`, and `addr` outlive the calls.
        unsafe {
            let set = WSAIoctl(
                s.0,
                SIO_TCP_INITIAL_RTO,
                (&params as *const TCP_INITIAL_RTO_PARAMETERS).cast(),
                size_of::<TCP_INITIAL_RTO_PARAMETERS>() as u32,
                std::ptr::null_mut(),
                0,
                &mut returned,
                std::ptr::null_mut(),
                None,
            );
            if set != 0 || ioctlsocket(s.0, FIONBIO, &mut non_blocking) != 0 || now() >= deadline {
                return Started::Other;
            }
            #[cfg(test)]
            CONNECTS.with(|c| c.set(c.get() + 1));
            if connect(s.0, name, len) != SOCKET_ERROR {
                return Started::Connected(s);
            }
            match WSAGetLastError() {
                WSAEWOULDBLOCK => Started::Pending(s),
                WSAECONNREFUSED => Started::Refused,
                _ => Started::Other,
            }
        }
    }
}

#[cfg(all(test, windows))]
pub(super) mod ports {
    use std::net::SocketAddr;

    use super::win;

    pub fn listener(backlog: i32) -> std::net::TcpListener {
        use std::os::windows::io::FromRawSocket;
        use windows_sys::Win32::Networking::WinSock::{bind, listen};
        let wsa = win::Wsa::start().expect("Winsock starts");
        let a = win::Addr::new(&"127.0.0.1:0".parse().unwrap());
        let socket = win::tcp_socket(&a).expect("a socket");
        let (name, len) = a.raw();
        // SAFETY: live socket and address outliving the calls.
        unsafe {
            assert_eq!(bind(socket.0, name, len), 0);
            assert_eq!(listen(socket.0, backlog), 0);
        }
        std::mem::forget(wsa);
        // SAFETY: live listening socket handed to TcpListener.
        unsafe { std::net::TcpListener::from_raw_socket(socket.into_raw() as u64) }
    }

    pub struct ClosedPort {
        _socket: win::Socket,
        _wsa: win::Wsa,
        pub port: u16,
    }

    pub fn closed_port(addr: SocketAddr) -> Option<ClosedPort> {
        use windows_sys::Win32::Networking::WinSock::{SOCKADDR_STORAGE, SOCKET_ERROR, bind, getsockname};
        let wsa = win::Wsa::start()?;
        let a = win::Addr::new(&addr);
        let socket = win::tcp_socket(&a)?;
        let (name, len) = a.raw();
        // SAFETY: live socket and address outliving the call.
        if unsafe { bind(socket.0, name, len) } == SOCKET_ERROR {
            return None;
        }
        let mut storage = SOCKADDR_STORAGE::default();
        let mut len = size_of::<SOCKADDR_STORAGE>() as i32;
        // SAFETY: live socket and writable storage; port sits right after family in both IPv4/IPv6.
        let port = unsafe {
            assert_eq!(getsockname(socket.0, (&mut storage as *mut SOCKADDR_STORAGE).cast(), &mut len), 0);
            u16::from_be((&storage as *const SOCKADDR_STORAGE).cast::<u16>().add(1).read_unaligned())
        };
        Some(ClosedPort { _socket: socket, _wsa: wsa, port })
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    #[cfg(windows)]
    const TEST_LIMIT: Duration = Duration::from_secs(1);

    #[cfg(windows)]
    fn closed_v4() -> (ports::ClosedPort, SocketAddr) {
        let p = ports::closed_port("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = SocketAddr::from(([127, 0, 0, 1], p.port));
        (p, addr)
    }

    #[test]
    fn a_listening_port_is_not_refused() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let found = check(&format!("http://127.0.0.1:{}/api/health", listener.local_addr().unwrap().port()));
        assert!(
            if cfg!(windows) { matches!(found, Found::Listener(Some(_))) } else { found.is_unsure() },
            "{found:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_closed_loopback_port_is_refused_at_once() {
        let refused = |url: String| check_within(&url, TEST_LIMIT).is_nothing();
        let (v4, _) = closed_v4();
        assert!(refused(format!("http://127.0.0.1:{}/api/health", v4.port)));
        if let Some(v6) = ports::closed_port("[::1]:0".parse().unwrap()) {
            assert!(refused(format!("http://[::1]:{}", v6.port)));
            let listener = TcpListener::bind("[::1]:0").expect("IPv6 loopback works");
            assert!(
                check_within(&format!("http://[::1]:{}", listener.local_addr().unwrap().port()), TEST_LIMIT)
                    .is_listener()
            );
        }
        let both = (0..20).find_map(|_| {
            let v4 = ports::closed_port("127.0.0.1:0".parse().unwrap())?;
            let v6 = ports::closed_port(SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, v4.port)))?;
            Some((v4, v6))
        });
        if let Some((v4, _)) = both {
            assert!(refused(format!("http://localhost:{}", v4.port)));
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_connection_unanswered_at_the_deadline_is_not_refused() {
        use std::os::windows::io::IntoRawSocket;
        let (_closed, addr) = closed_v4();
        let wsa = win::Wsa::start().unwrap();
        let mut pending = Vec::new();
        match win::start_connect(&addr, Instant::now() + TEST_LIMIT, &Instant::now) {
            win::Started::Pending(s) => pending.push(AddrState::Pending(s)),
            win::Started::Refused => {}
            _ => panic!("a closed port neither refused nor pending"),
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        pending.push(AddrState::Pending(win::Socket(listener.into_raw_socket() as usize)));
        let (limit, t) = (Duration::from_millis(50), Instant::now());
        assert!(wait(wsa, pending, t + limit, &Instant::now).is_unsure());
        let took = t.elapsed();
        assert!(took >= limit && took < Duration::from_secs(10), "{took:?}");
    }

    #[cfg(windows)]
    #[test]
    fn nothing_is_tried_after_the_deadline() {
        let (closed, addr) = closed_v4();
        let (_other, addr2) = closed_v4();
        assert!(connect_all(&[addr], Instant::now(), &Instant::now).is_unsure());
        assert!(check_within(&format!("http://127.0.0.1:{}", closed.port), Duration::ZERO).is_unsure());
        assert!(connect_all(&[addr, addr2], Instant::now() + TEST_LIMIT, &Instant::now).is_nothing());

        let (start, deadline, before) = (Instant::now(), Instant::now() + TEST_LIMIT, win::connects());
        let clock = || if win::connects() > before { deadline } else { start };
        assert!(connect_all(&[addr, addr2], deadline, &clock).is_unsure());
        assert_eq!(win::connects() - before, 1);
        assert!(wait(win::Wsa::start().unwrap(), Vec::new(), deadline, &|| deadline).is_unsure());
        assert!(wait(win::Wsa::start().unwrap(), Vec::new(), deadline, &|| start).is_nothing());
    }

    #[cfg(windows)]
    #[test]
    fn a_failed_winsock_start_releases_nothing() {
        const CHILD: &str = "FOLO_TEST_WSA_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "api::http::refused::tests::a_failed_winsock_start_releases_nothing",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let log =
                format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && log.contains("1 passed"), "{log}");
            return;
        }
        let ours = win::Wsa::start().expect("Winsock starts");
        assert!(win::Wsa::start_version(0).is_none());
        assert!(win::tcp_socket(&win::Addr::new(&"127.0.0.1:1".parse().unwrap())).is_some());
        drop(ours);
    }

    #[cfg(windows)]
    #[test]
    fn a_socket_that_failed_is_not_closed() {
        use windows_sys::Win32::Networking::WinSock::{WSAEAFNOSUPPORT, WSAGetLastError};
        let _wsa = win::Wsa::start().unwrap();
        let mut addr = win::Addr::new(&"127.0.0.1:1".parse().unwrap());
        addr.family = 0x7A7A;
        assert!(win::tcp_socket(&addr).is_none());
        // SAFETY: reads this thread's last Winsock error.
        assert_eq!(unsafe { WSAGetLastError() }, WSAEAFNOSUPPORT);
    }

    #[cfg(windows)]
    #[test]
    fn connect_all_preserves_resolver_order() {
        let (a, b) = (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
        let (addr_a, addr_b) = (a.local_addr().unwrap(), b.local_addr().unwrap());
        let Found::Listener(Some(conn)) =
            connect_all(&[addr_a, addr_b], Instant::now() + TEST_LIMIT, &Instant::now)
        else {
            panic!("expected first resolver-order listener {addr_a}");
        };
        assert_eq!(conn.stream().peer_addr().unwrap(), addr_a);
        let (_closed, closed_addr) = closed_v4();
        let Found::Listener(Some(conn)) =
            connect_all(&[closed_addr, addr_b], Instant::now() + TEST_LIMIT, &Instant::now)
        else {
            panic!("expected fallback listener {addr_b}");
        };
        assert_eq!(conn.stream().peer_addr().unwrap(), addr_b);
    }

    #[test]
    fn anything_else_is_left_to_the_probe() {
        for url in ["http://192.0.2.1:7878", "http://folo.example:7878", "abc def", "", "http://"] {
            assert!(check(url).is_unsure(), "{url}");
        }
    }
}
