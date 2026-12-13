"""Check ultralytics_port.py against a real `ultralytics` 8.4.198 install on every COCO parity fixture."""

import glob, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, ultralytics
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if str(p) not in sys.path]
from _common import read_json  # noqa: E402
from ultralytics_port import ULTRALYTICS_VERSION, run_ultralytics, ultralytics_stats  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "folo-vision", "tests", "fixtures", "coco")


def real_stats(images):
    v, tps, confs, pcls, tcls = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10)), [], [], [], []
    for im in images:
        preds = sorted(im["preds"], key=lambda x: -x[4])
        t, p = torch.tensor([x[4] for x in im["truths"]], dtype=torch.int64), torch.tensor([x[5] for x in preds], dtype=torch.int64)
        tcls.append(t.numpy())
        if not len(p):
            continue
        tps.append(BaseValidator.match_predictions(v, p, t, box_iou(torch.tensor([x[:4] for x in im["truths"]]), torch.tensor([x[:4] for x in preds]))).numpy()
                   if len(t) else np.zeros((len(p), 10), bool))
        confs.append(np.array([x[4] for x in preds], np.float32)); pcls.append(p.numpy())
    return np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls)


def main():
    assert ultralytics.__version__ == ULTRALYTICS_VERSION, f"ported {ULTRALYTICS_VERSION}, found {ultralytics.__version__}"
    worst = 0.0
    for path in sorted(glob.glob(os.path.join(OUT_DIR, "*.json"))):
        fx = read_json(path)
        tp, conf, pred_cls, target_cls = real_stats(fx["images"])
        if not len(target_cls):
            continue
        assert (tp == ultralytics_stats(fx["images"])[0]).all(), f"{fx['name']}: TP matrix differs"
        ap = ap_per_class(tp, conf, pred_cls, target_cls)[5]
        real, port = {"map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean())}, run_ultralytics(fx["images"])
        d, d_fx = max(abs(real[k] - port[k]) for k in real), max(abs(real[k] - fx["ultralytics"][k]) for k in real)
        worst = max(worst, d, d_fx)
        print(f"{fx['name']:22} real AP {real['map50_95']:.6f} AP50 {real['map50']:.6f}  |port - real| {d:.1e}  |fixture - real| {d_fx:.1e}")
    print(f"worst difference {worst:.1e}")
    assert worst < 1e-12


if __name__ == "__main__":
    main()
