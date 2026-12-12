"""Time `folo train` / `folo val` runs, alternating binaries back to back.

    python bench/trainer/ab.py train --bin base=... --bin new=... --rounds 3 -- <folo train args>
    python bench/trainer/ab.py val   --bin base=... --bin new=... --rounds 3 -- <folo val args>
"""

from __future__ import annotations

import argparse, ctypes, json, shutil, subprocess, sys, time
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import cli, fmt_median_range, split_passthrough  # noqa: E402

_ft = lambda ft: ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7


def _win_cpu(proc: subprocess.Popen | None = None) -> float | None:
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    if proc is None:
        i, k, u = (wintypes.FILETIME() for _ in range(3))
        return _ft(k) + _ft(u) - _ft(i) if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u)) else None
    c, e, k, u = (wintypes.FILETIME() for _ in range(4))
    ok = ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    return _ft(k) + _ft(u) if ok else None


def run(cmd: list[str], log: Path) -> dict:
    busy0, t0 = _win_cpu(), time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        code, ours = proc.wait(), _win_cpu(proc)
    wall, busy1 = time.perf_counter() - t0, _win_cpu()
    row = {"exit": code, "wall_s": round(wall, 2)}
    if ours is not None and busy0 is not None and busy1 is not None:
        row.update(cores_ours=round(ours / wall, 1), cores_others=round(max(0.0, busy1 - busy0 - ours) / wall, 1))
    return row


def train_row(run_dir: Path) -> dict:
    last_step, durations = {}, {}
    for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") == "step":
            last_step[r["epoch"]] = r["imgs_per_s"]
        elif r.get("event") == "epoch":
            durations[r["epoch"]] = r["duration_s"]
    epochs = sorted(last_step)
    return {"train_img_s": [round(last_step[e], 1) for e in epochs], "epoch_s": [round(durations.get(e, float("nan")), 2) for e in epochs]}


def val_row(log: Path) -> dict:
    out = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if not (s := line.strip()).startswith("{"):
            continue
        try:
            r = json.loads(s)
        except json.JSONDecodeError:
            continue
        out.update({k: r[k] for k in ("seconds", "images", "imgs_per_s", "map50", "map50_95") if k in r})
        if isinstance(r.get("metrics"), dict):
            out.update({k: r["metrics"][k] for k in ("map50", "map50_95") if k in r["metrics"]})
    return out


def main() -> int:
    head, rest = split_passthrough()
    args = cli((
        ("kind", {"choices": ["train", "val"]}),
        ("--bin", {"action": "append", "required": True, "metavar": "NAME=PATH", "help": "a folo binary (repeat)"}),
        ("--rounds", {"type": int, "default": 3}),
        ("--out", {"type": Path, "default": Path("runs-bench"), "help": "scratch folder for runs and logs"}),
        ("--keep", {"action": "store_true", "help": "keep the run folders (default: only logs and metrics)"}),
        ("--json", {"type": Path, "help": "also write every row to this JSON file"}),
    ), args=head, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bins = [b.split("=", 1) for b in args.bin]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(args.rounds):
        for name, path in bins:
            tag = f"{name}-r{r}"
            log = args.out / f"{tag}.log"
            if args.kind == "train":
                run_dir = args.out / tag
                shutil.rmtree(run_dir, ignore_errors=True)
                row = {"bin": name, "round": r, **run([path, "train", *rest, "--project", str(args.out), "--name", tag, "--json", "--json-events", "epoch"], log)}
                if row["exit"] == 0:
                    row.update(train_row(run_dir))
                    shutil.copy(run_dir / "metrics.jsonl", args.out / f"{tag}.metrics.jsonl")
                if not args.keep:
                    shutil.rmtree(run_dir, ignore_errors=True)
            else:
                row = {"bin": name, "round": r, **run([path, "val", *rest, "--json"], log)}
                row.update(val_row(log))
            rows.append(row)
            print(json.dumps(row), flush=True)
    print()
    show = lambda name, vals, unit: print(fmt_median_range(name, vals, unit, best=True, nd=1))
    for name, _ in bins:
        mine = [r for r in rows if r["bin"] == name and r["exit"] == 0]
        if args.kind == "train":
            for e in range(max((len(r["train_img_s"]) for r in mine), default=0)):
                show(f"{name} epoch {e + 1} train", [r["train_img_s"][e] for r in mine], "img/s")
                show(f"{name} epoch {e + 1} whole", [r["epoch_s"][e] for r in mine], "s")
        show(f"{name} process wall", [r["wall_s"] for r in mine], "s")
        if others := [r["cores_others"] for r in mine if "cores_others" in r]:
            show(f"{name} cores used by other processes", others, "cores")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0 if all(r["exit"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
