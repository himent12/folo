"""pycocotools bbox evaluation of a COCO detections file; prints the 12 COCO stats as one JSON line."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import STAT_NAMES, run_cocoeval_quiet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dt", required=True)
    a = ap.parse_args()
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.gt)
    e = run_cocoeval_quiet(gt, a.dt)
    print(json.dumps({k: round(float(v), 4) for k, v in zip(STAT_NAMES, e.stats)}))


if __name__ == "__main__":
    main()
