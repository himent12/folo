"""Summarise bin/timing.sh's predict/val logs: median and min-max over rounds."""

import glob, json, os, statistics, sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import read_json  # noqa: E402


def fmt(v):
    return f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "-"


def main(d):
    rows = {}
    for p in glob.glob(os.path.join(d, "predict-*.jsonl")):
        dev, conf, c, _ = os.path.basename(p)[len("predict-"):-len(".jsonl")].split("-")
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip() and (r := json.loads(line)).get("event") == "done":
                    t = r["mean_timing"]
                    rows.setdefault(("predict", dev, conf, c), []).append((t["postprocess_ms"], t["total_ms"]))
                    break
    for p in glob.glob(os.path.join(d, "val-*.json")):
        dev, c, _ = os.path.basename(p)[len("val-"):-len(".json")].split("-")
        r = read_json(p)
        rows.setdefault(("val", dev, "0.001", c), []).append((r["seconds"], r["map50_95"]))
    order = {"base": 0, "off": 1, "dfl": 2, "bstar": 3}
    for k in sorted(rows, key=lambda k: (k[0], k[1], k[2], order[k[3]])):
        v = rows[k]
        a, b = [x[0] for x in v], [x[1] for x in v]
        detail = f"post ms {fmt(a)}  total ms {fmt(b)}" if k[0] == "predict" else f"seconds {fmt(a)}  mAP50-95 {b[0]:.4f}"
        print(f"{k[0]:<8}{k[1]:<4} conf {k[2]:<6}{k[3]:<6} {detail}  (n={len(v)})")


if __name__ == "__main__":
    main(sys.argv[1])
