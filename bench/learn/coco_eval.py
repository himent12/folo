"""pycocotools bbox evaluation of a COCO detections file; prints the 12 COCO stats as one JSON line."""

import json, sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]
from _common import STAT_NAMES, cli, load_coco_quiet, run_cocoeval_quiet  # noqa: E402


def main():
    a = cli((("--gt", {"required": True}), ("--dt", {"required": True})))
    e = run_cocoeval_quiet(load_coco_quiet(a.gt), a.dt)
    print(json.dumps({k: round(float(v), 4) for k, v in zip(STAT_NAMES, e.stats)}))


if __name__ == "__main__":
    main()
