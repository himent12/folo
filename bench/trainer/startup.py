"""Time `folo train` start-up: process start to a given training step, alternating binaries back to back.

    python bench/trainer/startup.py --bin base=... --bin new=... --rounds 3 --until-step 4 -- <folo train args>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import fmt_median_range, split_passthrough  # noqa: E402

SETTLE_S = 3.0


def until_step(cmd: list[str], log: Path, step: int, timeout_s: float, settle_s: float) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    timed_out = threading.Event()
    timer = threading.Timer(timeout_s, lambda: (timed_out.set(), proc.kill()))
    timer.daemon = True
    timer.start()
    row: dict = {"until_step": step, "step_s": None}
    try:
        with log.open("w", encoding="utf-8") as f:
            assert proc.stdout is not None
            for line in proc.stdout:
                t = time.perf_counter() - t0
                f.write(f"{t:8.3f} {line}")
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    r = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if r.get("event") == "step" and int(r.get("step", 0)) >= step:
                    row.update(step_s=round(t, 3), step=r.get("step"))
                    break
        if row["step_s"] is not None and settle_s > 0 and proc.poll() is None:
            time.sleep(settle_s)
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
    if timed_out.is_set() and row["step_s"] is None:
        row["timed_out"] = True
    return row


def clear(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()
    if path.exists():
        raise RuntimeError(f"--clear: {path} could not be deleted")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True, metavar="NAME=PATH", help="a folo binary (repeat)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--until-step", type=int, default=1, help="stop at the first step record >= N (4: first optimizer step at batch 16)")
    ap.add_argument("--warm", type=int, default=0, help="untimed runs of every binary before the rounds")
    ap.add_argument("--clear", action="append", default=[], type=Path, help="delete this path before every run")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds before a run is killed")
    ap.add_argument("--out", type=Path, default=Path("runs-bench"), help="scratch folder for runs and logs")
    head, rest = split_passthrough()
    args = ap.parse_args(head)
    bins = [b.split("=", 1) for b in args.bin]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(-args.warm, args.rounds):
        for name, path in bins:
            for c in args.clear:
                clear(c)
            tag = f"{name}-{'w' if r < 0 else 'r'}{abs(r)}"
            cmd = [path, "train", *rest, "--project", str(args.out), "--name", tag, "--json"]
            row = {"bin": name, "round": r, **until_step(cmd, args.out / f"{tag}.log", args.until_step, args.timeout, SETTLE_S if args.warm > 0 else 0.0)}
            shutil.rmtree(args.out / tag, ignore_errors=True)
            print(json.dumps(row), flush=True)
            if r >= 0:
                rows.append(row)
    print()
    for name, _ in bins:
        v = [r["step_s"] for r in rows if r["bin"] == name and r["step_s"] is not None]
        print(fmt_median_range(f"{name} step {args.until_step}", v, "s", nd=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
