"""Unit tests for bench/fusion/train_rank.py JSON export schema compatibility with LoadedRankTable."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
if str(FUSION_DIR) not in sys.path:
    sys.path.insert(0, str(FUSION_DIR))

import train_rank  # noqa: E402

EXPECTED_KEYS = {"num_features", "center", "gain", "bias", "output", "linear", "shift", "input"}
HIDDEN = 12


def assert_matches_loaded_rank_table_schema(test: unittest.TestCase, doc: dict, expected_features: int) -> None:
    test.assertEqual(set(doc.keys()), EXPECTED_KEYS)
    test.assertEqual(doc["num_features"], expected_features)
    for key in ("center", "gain", "linear"):
        test.assertEqual(len(doc[key]), expected_features, key)
        test.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(v) for v in doc[key]), key)
    test.assertTrue(all(float(v) != 0.0 for v in doc["gain"]), "gain must be non-zero")
    for key in ("bias", "output"):
        test.assertEqual(len(doc[key]), HIDDEN, key)
        test.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(v) for v in doc[key]), key)
    test.assertTrue(isinstance(doc["shift"], (int, float)) and math.isfinite(doc["shift"]))
    test.assertEqual(len(doc["input"]), expected_features)
    for row in doc["input"]:
        test.assertEqual(len(row), HIDDEN)
        test.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(v) for v in row))


class TrainRankJsonTest(unittest.TestCase):
    def test_compress_json_matches_25_and_27_feature_schema(self) -> None:
        rng = np.random.default_rng(17)
        for with_iou, expected_features in [(False, 25), (True, 27)]:
            center, gain = train_rank.feature_stats(with_iou)
            a = (rng.normal(size=(expected_features + 1, 32)) * 0.2).astype("f")
            heads = (rng.normal(size=(33, 3)) * 0.2).astype("f")
            doc = json.loads(train_rank.compress_json(a, heads, center=center, gain=gain))
            assert_matches_loaded_rank_table_schema(self, doc, expected_features)

    def test_cli_json_flag_and_extension_export_25_and_27_tables(self) -> None:
        rng = np.random.default_rng(23)
        tmp_root = os.environ.get("FOLO_TEST_TMP") or None
        if tmp_root:
            Path(tmp_root).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="folo-train-rank-", dir=tmp_root) as tmp:
            root = Path(tmp)
            for with_iou, expected_features, extra_flags, out_name in [
                (False, 25, [], "table25.json"),
                (True, 27, ["--with-iou", "--json"], "table27.dat"),
            ]:
                rows = rng.uniform(0.05, 0.95, size=(64, 3 + expected_features)).astype("<f4")
                rows_path = root / f"rows_{expected_features}.bin"
                rows.tofile(rows_path)
                out_path = root / out_name
                cmd = [
                    sys.executable,
                    str(FUSION_DIR / "train_rank.py"),
                    str(rows_path),
                    str(out_path),
                    "--steps",
                    "4",
                    "--batch",
                    "16",
                    *extra_flags,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                doc = json.loads(out_path.read_text(encoding="utf8"))
                assert_matches_loaded_rank_table_schema(self, doc, expected_features)


if __name__ == "__main__":
    unittest.main()
