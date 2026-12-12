"""Time `folo train` start-up: process start to a given training step, alternating binaries back to back.

    python bench/trainer/startup.py --bin base=... --bin new=... --rounds 3 --until-step 4 -- <folo train args>
"""

from __future__ import annotations

import argparse, json, shutil, subprocess, sys, threading, time
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, fmt_median_range, split_passthrough  # noqa: E402

SETTLE_S = 3.0


def until_step(cmd: list[str], log: Path, step: int, timeout_s: float, settle_s: float) -> dict:
    t0, timed_out = time.perf_counter(), threading.Event()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    timer = threading.Timer(timeout_s, lambda: (timed_out.set(), proc.kill()))
    timer.daemon = True; timer.start()
    row: dict = {"until_step": step, "step_s": None}
    try:
        with log.open("w", encoding="utf-8") as f:
            for line in proc.stdout or ():
                t = time.perf_counter() - t0
                f.write(f"{t:8.3f} {line}")
                if not (s := line.strip()).startswith("{"):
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
        timer.cancel(); proc.kill(); proc.wait()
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
    head, rest = split_passthrough()
    args = cli((
        ("--bin", {"action": "append", "required": True, "metavar": "NAME=PATH", "help": "a folo binary (repeat)"}),
        ("--rounds", {"type": int, "default": 3}),
        ("--until-step", {"type": int, "default": 1, "help": "stop at the first step record >= N (4: first optimizer step at batch 16)"}),
        ("--warm", {"type": int, "default": 0, "help": "untimed runs of every binary before the rounds"}),
        ("--clear", {"action": "append", "default": [], "type": Path, "help": "delete this path before every run"}),
        ("--timeout", {"type": float, "default": 600.0, "help": "seconds before a run is killed"}),
        ("--out", {"type": Path, "default": Path("runs-bench"), "help": "scratch folder for runs and logs"}),
    ), args=head, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bins = [b.split("=", 1) for b in args.bin]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(-args.warm, args.rounds):
        for name, path in bins:
            for c in args.clear:
                clear(c)
            tag = f"{name}-{'w' if r < 0 else 'r'}{abs(r)}"
            row = {"bin": name, "round": r, **until_step([path, "train", *rest, "--project", str(args.out), "--name", tag, "--json"], args.out / f"{tag}.log", args.until_step, args.timeout, SETTLE_S if args.warm > 0 else 0.0)}
            shutil.rmtree(args.out / tag, ignore_errors=True)
            print(json.dumps(row), flush=True)
            if r >= 0:
                rows.append(row)
    print()
    for name, _ in bins:
        print(fmt_median_range(f"{name} step {args.until_step}", [r["step_s"] for r in rows if r["bin"] == name and r["step_s"] is not None], "s", nd=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
