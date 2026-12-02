"""Write the fusion ladder's rung config files for run.py."""

import os
from pathlib import Path
import sys

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import write_json  # noqa: E402


def rungs():
    return {
        "r1": [{"name": "B0"}] + [{"name": f"iou{t}", "iou": t} for t in (0.6, 0.65, 0.75)]
              + [{"name": "maxdet1000", "max_det": 1000}, {"name": "maxdet100", "max_det": 100}],
        "r2": [{"name": f"soft{s}", "nms": "soft", "soft_sigma": s} for s in (0.1, 0.3, 0.5, 1.0)]
              + [{"name": f"matrix-g{s}", "nms": "matrix", "matrix_sigma": s} for s in (1.0, 2.0, 4.0)]
              + [{"name": "matrix-lin", "nms": "matrix", "matrix_kernel": "linear"}],
        "r3": [{"name": f"off{d4:+.2f}{d5:+.2f}", "level_offset": [0.0, d4, d5]}
               for d4 in (-0.3, 0.0, 0.3) for d5 in (-0.3, 0.0, 0.3) if (d4, d5) != (0.0, 0.0)],
        "r4": [{"name": f"T{t}", "dfl_T": t} for t in (0.7, 0.85, 1.15, 1.3)]
              + [{"name": f"win{w}", "dfl_window": w} for w in (1, 2, 3)],
        "r5": [{"name": f"vote-t{tau}-a{a}", "fuse": {"kind": "vote", "tau": tau, "a": a}}
               for tau in (0.55, 0.65, 0.75, 0.85) for a in (0.0, 1.0, 2.0)]
              + [{"name": f"vote-t0.55-a1.0-s{s}", "fuse": {"kind": "vote", "tau": 0.55, "a": 1.0, "sigma": s}}
                 for s in (0.025, 0.05, 0.1)],
    }


if __name__ == "__main__":
    out = sys.argv[1]
    for k, v in rungs().items():
        write_json(os.path.join(out, f"{k}.json"), v, indent=1)
        print(k, len(v))
