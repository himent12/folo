#!/usr/bin/env python3
"""Binary `FLV1`/`FLR1` RPC protocol, subprocess client, and causal cadence async worker."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from live_poe2_capture import LiveSignalExtractor, clamp_unit, finite_float  # noqa: E402

# ---- Binary FLV1/FLR1 RPC Protocol (mirrors examples/omni-poe2/live/protocol.rs) ----
REQ_MAGIC, RESP_MAGIC = b"FLV1", b"FLR1"
REQ_HDR, RESP_HDR = struct.Struct("<4sBBBBIIffIf"), struct.Struct("<4sB3sIIII")  # 32B / 24B LE
CMD_INFER, CMD_RESET, CMD_SHUTDOWN = 0, 1, 2
FLAG_WANT_IMAGINED_RGB, FLAG_FAST_ACTOR_ONLY, FLAG_REFLEX_ONLY = 1 << 0, 1 << 1, 1 << 2
MAX_JSON_BYTES, MAX_PAYLOAD_BYTES = 4 * 1024 * 1024, 32 * 1024 * 1024
ACTION_NAMES = [
    "Hold/Attack", "Move/Kite North", "Move/Kite South", "Move/Kite West",
    "Move/Kite East", "Dodge Roll", "Skill Burst", "Life Flask",
]


def write_all(stream, data: bytes | bytearray | memoryview) -> None:
    """Write every byte in `data` to `stream`, looping over partial writes on raw pipes."""
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        n = stream.write(view[sent:])
        if n is None or n <= 0:
            raise OSError(f"short pipe write returned {n!r} ({total - sent}/{total} bytes remaining)")
        sent += int(n)
    stream.flush()


def encode_request(
    cmd: int,
    *,
    flags: int = 0,
    horizon: int = 0,
    sample_steps: int = 0,
    width: int = 0,
    height: int = 0,
    hp_pct: float = 0.85,
    mana_pct: float = 0.80,
    obs_action: int = 0,
    obs_flow: float = 0.0,
    rgb_bytes: bytes = b"",
) -> bytes:
    """Encode a binary `FLV1` request packet."""
    if cmd == CMD_INFER:
        if len(rgb_bytes) != width * height * 3:
            raise ValueError(f"RGB length {len(rgb_bytes)} != {width}x{height}x3")
    else:
        width, height, rgb_bytes = 0, 0, b""
    hdr = REQ_HDR.pack(
        REQ_MAGIC,
        cmd & 0xFF,
        flags & 0xFF,
        horizon & 0xFF,
        sample_steps & 0xFF,
        int(width),
        int(height),
        float(clamp_unit(hp_pct, 0.85)),
        float(clamp_unit(mana_pct, 0.80)),
        max(0, min(len(ACTION_NAMES) - 1, int(obs_action))),
        max(0.0, finite_float(obs_flow, 0.0)),
    )
    return hdr + rgb_bytes if rgb_bytes else hdr


def read_exact(stream, n: int) -> bytes:
    """Read exactly `n` bytes from `stream`, raising `EOFError` on premature EOF."""
    chunks, rem = [], n
    while rem > 0:
        part = stream.read(rem)
        if not part:
            raise EOFError(f"unexpected EOF from live engine ({rem}/{n} bytes remaining)")
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def read_response(stream) -> tuple[int, dict[str, Any], Image.Image | None]:
    """Decode one `FLR1` response frame into `(status, json_payload, optional_imagined_pil)`."""
    magic, status, _res, jlen, iw, ih, ilen = RESP_HDR.unpack(read_exact(stream, RESP_HDR.size))
    if magic != RESP_MAGIC or jlen > MAX_JSON_BYTES or ilen > MAX_PAYLOAD_BYTES:
        raise ValueError(f"invalid FLR1 header (magic={magic!r}, json={jlen}, imag={ilen})")
    payload = json.loads(read_exact(stream, jlen).decode("utf-8"))
    if ilen == 0:
        return status, payload, None
    if iw <= 0 or ih <= 0 or iw * ih * 3 != ilen:
        raise ValueError(f"FLR1 bad image dims {iw}x{ih} vs {ilen} bytes")
    return status, payload, Image.frombytes("RGB", (iw, ih), read_exact(stream, ilen))


def resolve_engine_cmd(args: argparse.Namespace) -> list[str]:
    """Resolve the `omni-poe2 live --stdin-frames` command line."""
    repo_root = Path(__file__).resolve().parents[3]
    if args.exe:
        cmd = [str(args.exe)]
    else:
        ext = ".exe" if sys.platform == "win32" else ""
        roots = (
            ([Path(os.environ["CARGO_TARGET_DIR"])] if os.environ.get("CARGO_TARGET_DIR") else [])
            + [repo_root / "target"]
        )
        found = next(
            (
                r / p / "examples" / f"omni-poe2{ext}"
                for r in roots
                for p in ("release", "debug")
                if (r / p / "examples" / f"omni-poe2{ext}").is_file()
            ),
            None,
        )
        cmd = (
            [str(found)]
            if found
            else [
                "cargo", "run", "--release",
                "--manifest-path", str(repo_root / "Cargo.toml"),
                "-p", "folo-omni", "--example", "omni-poe2", "--",
            ]
        )
    cmd.extend([
        "live", "--stdin-frames",
        "--work-dir", str(args.work_dir),
        "--out-subdir", args.out_subdir,
        "--device", args.device,
        "--horizon", str(args.horizon),
        "--sample-steps", str(args.sample_steps),
    ])
    mode_arg = getattr(args, "mode", None)
    if mode_arg:
        cmd.extend(["--mode", str(mode_arg)])
        if str(mode_arg) == "hybrid":
            stride_val = int(getattr(args, "reflex_stride", 15) or 15)
            cmd.extend(["--reflex-stride", str(max(2, stride_val))])
    cmd.extend(
        f for f, on in (
            ("--f16", args.f16),
            ("--tensor-cores", args.tensor_cores),
            ("--full-encode-prior", args.full_encode_prior),
            ("--no-imagined-rgb", bool(getattr(args, "no_imagined_rgb", False))),
        ) if on
    )
    for flag, val in (("--actor-critic", args.actor_critic), ("--value-head", args.value_head)):
        if val:
            cmd.extend([flag, str(val)])
    return cmd


def _attach_win32_job(proc: subprocess.Popen) -> int | None:
    """Attach `proc` to a Win32 Job Object so `TerminateJobObject` kills all descendants even if launcher exits."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            k32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _terminate_and_close_win32_job(job: int | None, *, terminate: bool) -> None:
    if job is None or sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        if terminate:
            k32.TerminateJobObject(wintypes.HANDLE(job), 1)
        k32.CloseHandle(wintypes.HANDLE(job))
    except Exception:
        pass


class LiveEngineClient:
    """Binary-framed stdin/stdout RPC client driving `omni-poe2 live --stdin-frames`."""

    def __init__(self, cmd: list[str]) -> None:
        popen_kw: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "bufsize": 0,
        }
        if sys.platform == "win32":
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kw["start_new_session"] = True
        self.proc = subprocess.Popen(cmd, **popen_kw)
        self._win_job: int | None = _attach_win32_job(self.proc)
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self._stderr_lock = threading.Lock()
        self._stderr: deque[str] = deque(maxlen=200)
        self._worker_owned = False
        self._rpc_closed = False
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="folo-live-stderr", daemon=True)
        self._stderr_thread.start()
        try:
            status, payload, _ = read_response(self.proc.stdout)
        except Exception as exc:
            self.close()
            tail = "\n".join(self.recent_stderr())
            raise RuntimeError(f"failed reading FLR1 handshake: {exc}\n{tail}") from exc
        if status != 0 or not payload.get("ready"):
            self.close()
            raise RuntimeError(f"omni-poe2 live handshake failed: {payload}")
        self.ready = payload
        res = payload.get("resolution") or [192, 192]
        self.model_res = (int(res[0]), int(res[1]))

    def _drain_stderr(self) -> None:
        """Drain child stderr in bounded 4 KiB chunks into a bounded deque (no unbounded line alloc)."""
        stderr = self.proc.stderr
        if stderr is None:
            return
        max_line_bytes = 4096
        buf = bytearray()
        try:
            while True:
                chunk = stderr.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl >= 0:
                        raw_line = bytes(buf[: min(nl, max_line_bytes)])
                        del buf[: nl + 1]
                    elif len(buf) >= max_line_bytes:
                        raw_line = bytes(buf[:max_line_bytes])
                        del buf[:max_line_bytes]
                    else:
                        break
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    with self._stderr_lock:
                        self._stderr.append(line)
            if buf:
                line = bytes(buf[:max_line_bytes]).decode("utf-8", errors="replace").rstrip("\r\n")
                with self._stderr_lock:
                    self._stderr.append(line)
        except Exception:
            pass

    def recent_stderr(self) -> list[str]:
        with self._stderr_lock:
            return list(self._stderr)

    def mark_worker_owned(self) -> None:
        """Transfer sole ownership of RPC pipes (`stdin`/`stdout`) to `AsyncInferenceWorker`."""
        self._worker_owned = True

    def infer(
        self,
        frame_pil: Image.Image,
        *,
        hp_pct: float,
        mana_pct: float,
        obs_action: int,
        obs_flow: float,
        want_imagined_rgb: bool,
        fast_actor_only: bool,
        horizon: int,
        sample_steps: int,
        reflex_only: bool = False,
    ) -> tuple[dict[str, Any], Image.Image | None]:
        assert self.proc.stdin and self.proc.stdout
        rw, rh = self.model_res
        im = (
            frame_pil if frame_pil.size == (rw, rh) else frame_pil.resize((rw, rh), Image.Resampling.BILINEAR)
        ).convert("RGB")
        flags = (
            (FLAG_WANT_IMAGINED_RGB if want_imagined_rgb else 0)
            | (FLAG_FAST_ACTOR_ONLY if fast_actor_only else 0)
            | (FLAG_REFLEX_ONLY if reflex_only else 0)
        )
        pkt = encode_request(
            CMD_INFER,
            flags=flags,
            horizon=horizon,
            sample_steps=sample_steps,
            width=rw,
            height=rh,
            hp_pct=hp_pct,
            mana_pct=mana_pct,
            obs_action=obs_action,
            obs_flow=obs_flow,
            rgb_bytes=im.tobytes(),
        )
        write_all(self.proc.stdin, pkt)
        status, payload, imag = read_response(self.proc.stdout)
        if status != 0:
            raise RuntimeError(f"live engine error: {payload.get('error', payload)}")
        return payload, imag

    def reset(self) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        write_all(self.proc.stdin, encode_request(CMD_RESET))
        status, payload, _ = read_response(self.proc.stdout)
        if status != 0:
            raise RuntimeError(f"live engine reset error: {payload}")
        return payload

    def shutdown_rpc(self) -> None:
        """Send `CMD_SHUTDOWN`, drain the `FLR1` ack, and close `stdin`/`stdout` (pipe owner ONLY)."""
        if self._rpc_closed:
            return
        self._rpc_closed = True
        if self.proc.poll() is None and self.proc.stdin is not None and self.proc.stdout is not None:
            with contextlib.suppress(Exception):
                write_all(self.proc.stdin, encode_request(CMD_SHUTDOWN))
                read_response(self.proc.stdout)
        for s in (self.proc.stdin, self.proc.stdout):
            if s is not None:
                with contextlib.suppress(Exception):
                    s.close()

    def terminate_process(self, *, wait_timeout: float = 1.0) -> None:
        """Terminate/kill the entire subprocess tree without touching RPC pipes (safe from any thread).

        Runs tree cleanup unconditionally (even if the launcher wrapper already exited) so descendant
        processes spawned via `cargo run` cannot remain alive holding the inherited RPC pipes open.
        """
        pid = self.proc.pid
        if sys.platform == "win32":
            job = getattr(self, "_win_job", None)
            if job is not None:
                self._win_job = None
                _terminate_and_close_win32_job(job, terminate=True)
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
        else:
            import signal

            # Remember the child is spawned with `start_new_session=True`, so its process group ID is `pid`
            # even after the launcher itself has exited as a zombie.
            with contextlib.suppress(Exception):
                os.killpg(pid, signal.SIGTERM)
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                self.proc.terminate()
            try:
                self.proc.wait(timeout=wait_timeout)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    self.proc.kill()
                with contextlib.suppress(Exception):
                    self.proc.wait(timeout=1.5)
        if sys.platform != "win32":
            import signal

            with contextlib.suppress(Exception):
                os.killpg(pid, signal.SIGKILL)

    def wait_or_terminate(self, *, graceful_timeout: float = 2.5) -> None:
        """Wait for clean subprocess exit after RPC shutdown, escalating to process-tree kill on timeout."""
        try:
            self.proc.wait(timeout=graceful_timeout)
        except subprocess.TimeoutExpired:
            self.terminate_process(wait_timeout=1.0)
        if getattr(self, "_win_job", None) is not None:
            job = self._win_job
            self._win_job = None
            _terminate_and_close_win32_job(job, terminate=False)
        if getattr(self, "_stderr_thread", None) is not None:
            with contextlib.suppress(Exception):
                self._stderr_thread.join(timeout=0.3)
        if self.proc.stderr is not None:
            with contextlib.suppress(Exception):
                self.proc.stderr.close()

    def close(self) -> None:
        if not self._worker_owned:
            self.shutdown_rpc()
        self.wait_or_terminate(graceful_timeout=2.5)


class AsyncInferenceWorker:
    """Single-slot latest-frame worker owning `LiveSignalExtractor` and RPC pipes exclusively.

    Computing causal HP/Mana/flow signals ONLY on the frames actually dispatched on `--model-hz`
    cadence guarantees dropped UI frames never corrupt consecutive action/flow transitions.
    """

    def __init__(
        self,
        client: Any,
        *,
        model_hz: float = 4.0,
        extractor: LiveSignalExtractor | None = None,
        on_result: Any = None,
    ) -> None:
        self.client = client
        if hasattr(client, "mark_worker_owned"):
            client.mark_worker_owned()
        self.model_hz = max(0.0, finite_float(model_hz, 4.0))
        self._min_interval = (1.0 / self.model_hz) if self.model_hz > 0.0 else 0.0
        self._ext = extractor if extractor is not None else LiveSignalExtractor()
        self._on_result = on_result
        self._cond = threading.Condition()
        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._reset_req = False
        self._reset_gen = 0
        self._stop = False
        self._stop_done = False
        self._tel: dict[str, Any] | None = None
        self._imag: Image.Image | None = None
        self._src_frame: Image.Image | None = None
        self._err: str | None = None
        self._hz: float = 0.0
        self._thread = threading.Thread(target=self._run, name="folo-live-worker", daemon=True)
        self._thread.start()

    def submit(self, job: dict[str, Any]) -> None:
        with self._cond:
            if not self._stop:
                self._pending = job
                self._cond.notify()

    def request_reset(self) -> None:
        with self._cond:
            self._reset_gen += 1
            self._reset_req = True
            self._pending = None
            # Acquire `_lock` strictly inside `_cond` (consistent `_cond` -> `_lock` order) so
            # `_run()` can never publish pre-reset telemetry after `request_reset()` clears it.
            with self._lock:
                self._tel = None
                self._imag = None
                self._src_frame = None
                self._err = None
                self._hz = 0.0
            self._cond.notify()

    def snapshot(self) -> tuple[dict[str, Any] | None, Image.Image | None, Image.Image | None, str | None, float]:
        """Return `(telemetry, imagined_rgb, source_frame, error_msg, live_hz)`."""
        with self._lock:
            return self._tel, self._imag, self._src_frame, self._err, self._hz

    def stop(self, *, join_timeout: float = 2.5) -> None:
        with self._stop_lock:
            if self._stop_done:
                return
            with self._cond:
                self._stop = True
                self._pending = None
                self._cond.notify_all()
            self._thread.join(timeout=join_timeout)
            if self._thread.is_alive():
                # Child wedged on pipe I/O: NEVER touch stdin concurrently — terminate/kill to unblock worker.
                if hasattr(self.client, "terminate_process"):
                    self.client.terminate_process(wait_timeout=1.0)
                self._thread.join(timeout=2.0)
            if hasattr(self.client, "wait_or_terminate"):
                self.client.wait_or_terminate(graceful_timeout=2.0)
            self._stop_done = True

    def _run(self) -> None:
        ema_dt = 0.0
        last_infer_start: float | None = None
        try:
            while True:
                with self._cond:
                    while True:
                        if self._stop or self._reset_req:
                            break
                        if self._pending is not None:
                            if self._min_interval <= 0.0 or last_infer_start is None:
                                break
                            wait_s = (last_infer_start + self._min_interval) - time.monotonic()
                            if wait_s <= 0.0:
                                break
                            self._cond.wait(timeout=min(wait_s, 0.2))
                            continue
                        self._cond.wait(timeout=0.2)
                    if self._stop:
                        break
                    do_reset = self._reset_req
                    job_gen = self._reset_gen
                    if do_reset:
                        self._reset_req = False
                        job = None
                    else:
                        job = self._pending
                        self._pending = None

                try:
                    if do_reset:
                        self._ext.reset()
                        last_infer_start = None
                        ema_dt = 0.0
                        self.client.reset()
                        with self._cond:
                            if job_gen == self._reset_gen and not self._reset_req:
                                with self._lock:
                                    self._tel = None
                                    self._imag = None
                                    self._src_frame = None
                                    self._err = None
                                    self._hz = 0.0
                    elif job is not None:
                        frame_pil: Image.Image = job["frame_pil"]
                        last_infer_start = time.monotonic()
                        hp, mana, act, flow, _ = self._ext.update(np.asarray(frame_pil, dtype=np.uint8))
                        t0 = time.perf_counter()
                        infer_kw: dict[str, Any] = {
                            "hp_pct": hp,
                            "mana_pct": mana,
                            "obs_action": act,
                            "obs_flow": flow,
                            "want_imagined_rgb": bool(job.get("want_imagined_rgb", True)),
                            "fast_actor_only": bool(job.get("fast_actor_only", False)),
                            "horizon": int(job.get("horizon", 0)),
                            "sample_steps": int(job.get("sample_steps", 0)),
                        }
                        if job.get("reflex_only"):
                            infer_kw["reflex_only"] = True
                        tel, imag = self.client.infer(frame_pil, **infer_kw)
                        dt = max(1e-4, time.perf_counter() - t0)
                        ema_dt = dt if ema_dt <= 0.0 else (0.75 * ema_dt + 0.25 * dt)
                        with self._cond:
                            stale = (job_gen != self._reset_gen) or self._reset_req or self._stop
                            if not stale:
                                with self._lock:
                                    self._tel = tel
                                    self._imag = imag
                                    self._src_frame = frame_pil
                                    self._err = None
                                    self._hz = 1.0 / ema_dt
                        if not stale and self._on_result is not None:
                            self._on_result(tel)
                except Exception as exc:
                    with self._cond:
                        stale = (job_gen != self._reset_gen) or self._reset_req or self._stop
                        if not stale:
                            with self._lock:
                                self._err = str(exc)
        finally:
            if hasattr(self.client, "shutdown_rpc"):
                self.client.shutdown_rpc()
