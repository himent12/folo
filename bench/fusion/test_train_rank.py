"""Unit tests for bench/fusion/train_rank.py JSON export schema compatibility with LoadedRankTable."""

import json, math, sys, unittest
from pathlib import Path
import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _test_support import TempDirCase, run_script  # noqa: E402
import train_rank  # noqa: E402

EXPECTED_KEYS = {"num_features", "center", "gain", "bias", "output", "linear", "shift", "input"}
HIDDEN = 12


def assert_matches_loaded_rank_table_schema(test: unittest.TestCase, doc: dict, expected_features: int) -> None:
    test.assertEqual((set(doc), doc["num_features"]), (EXPECTED_KEYS, expected_features))
    for key, length in (("center", expected_features), ("gain", expected_features), ("linear", expected_features), ("bias", HIDDEN), ("output", HIDDEN)):
        test.assertEqual(len(doc[key]), length, key)
        test.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(v) for v in doc[key]), key)
    test.assertTrue(all(float(v) != 0.0 for v in doc["gain"]), "gain must be non-zero")
    test.assertTrue(isinstance(doc["shift"], (int, float)) and math.isfinite(doc["shift"]))
    test.assertEqual(len(doc["input"]), expected_features)
    test.assertTrue(all(len(r) == HIDDEN and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r) for r in doc["input"]))


class TrainRankJsonTest(TempDirCase):
    prefix = "folo-train-rank-"

    def test_compress_json_matches_25_and_27_feature_schema(self) -> None:
        rng = np.random.default_rng(17)
        for with_iou, n_feat in ((False, 25), (True, 27)):
            center, gain = train_rank.feature_stats(with_iou)
            a = (rng.normal(size=(n_feat + 1, 32)) * 0.2).astype("f")
            heads = (rng.normal(size=(33, 3)) * 0.2).astype("f")
            assert_matches_loaded_rank_table_schema(self, json.loads(train_rank.compress_json(a, heads, center=center, gain=gain)), n_feat)

    def test_cli_json_flag_and_extension_export_25_and_27_tables(self) -> None:
        rng = np.random.default_rng(23)
        for n_feat, extra_flags, out_name in ((25, [], "table25.json"), (27, ["--with-iou", "--json"], "table27.dat")):
            rows_path, out_path = self.root / f"rows_{n_feat}.bin", self.root / out_name
            rng.uniform(0.05, 0.95, size=(64, 3 + n_feat)).astype("<f4").tofile(rows_path)
            proc = run_script(FUSION_DIR / "train_rank.py", str(rows_path), str(out_path), "--steps", "4", "--batch", "16", *extra_flags)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            assert_matches_loaded_rank_table_schema(self, json.loads(out_path.read_text(encoding="utf8")), n_feat)


if __name__ == "__main__":
    unittest.main()
