"""Reader for pre-NMS candidate dumps written by `cargo run -p folo-vision --example candidate_dump`."""

import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1]),) if p not in sys.path]

from _common import read_jsonl  # noqa: E402


class Image:
    __slots__ = ("index", "file", "orig", "ratio", "pad", "anchor", "level", "stride", "point", "box_net",
                 "box_orig", "logits", "pair_anchor", "pair_class", "pair_score", "image_id")


class Dump:
    def __init__(self, path):
        self.path = path
        self.header = json.loads(Path(path, "dump.json").read_text(encoding="utf-8"))
        h = self.header
        self.reg_max, self.num_classes, self.words = h["reg_max"], h["num_classes"], h["anchor_words"]
        self.images = read_jsonl(os.path.join(path, "images.jsonl"))
        self.anchors = np.memmap(os.path.join(path, "anchors.bin"), dtype="<u4", mode="r").reshape(-1, self.words)
        self.pairs = np.memmap(os.path.join(path, "pairs.bin"), dtype="<u4", mode="r").reshape(-1, 3)
        lv = h["levels"]
        self.level_start = np.array([l["start"] for l in lv], dtype=np.int64)
        self.level_width = np.array([l["width"] for l in lv], dtype=np.int64)
        self.level_stride = np.array([l["stride"] for l in lv], dtype=np.float32)

    def __len__(self):
        return len(self.images)

    def image(self, i):
        m = self.images[i]
        rec = np.asarray(self.anchors[m["anchor_start"]:m["anchor_start"] + m["anchors"]])
        pr = np.asarray(self.pairs[m["pair_start"]:m["pair_start"] + m["pairs"]])
        im = Image()
        im.index, im.file = m["index"], m["file"]
        im.orig, im.ratio, im.pad = (np.array(m[k], dtype=np.float32) for k in ("orig", "ratio", "pad"))
        im.anchor = rec[:, 0].astype(np.int64)
        im.level = np.searchsorted(self.level_start, im.anchor, side="right") - 1
        im.stride = self.level_stride[im.level]
        local, w = im.anchor - self.level_start[im.level], self.level_width[im.level]
        im.point = np.stack([(local % w).astype(np.float32) + np.float32(0.5),
                             (local // w).astype(np.float32) + np.float32(0.5)], axis=1)
        im.box_net, im.box_orig = rec[:, 4:8].view(np.float32), rec[:, 8:12].view(np.float32)
        im.logits = rec[:, 12:].view(np.float32).reshape(-1, 4, self.reg_max)
        im.pair_anchor, im.pair_class, im.pair_score = pr[:, 0].astype(np.int64), pr[:, 1].astype(np.int64), pr[:, 2].view(np.float32)
        return im


def unmap(box, ratio, pad, orig):
    """ImageMeta::unmap_xyxy in f32: network pixels to original pixels, clipped."""
    box = box.astype(np.float32)
    out = np.empty_like(box)
    for k in range(4):
        ax = k % 2
        out[:, k] = np.clip((box[:, k] - pad[ax]) / ratio[ax], np.float32(0), orig[ax])
    return out
