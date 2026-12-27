"""Box-Edges fitting splits and JSON export compatibility with LoadedEdgeTable."""

import json, math, sys, unittest
from pathlib import Path
import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _test_support import TempDirCase, run_script  # noqa: E402
import train_edges  # noqa: E402

EXPECTED_KEYS = {"version", "center", "gain", "side", "side_scale", "side_bias", "box", "box_scale", "box_bias", "out", "offset"}
FEATURES, SIDE_HIDDEN, BOX_INPUT, BOX_HIDDEN = 136, 48, 144, 24


def write_synthetic_npz(path: Path, seed: int = 19) -> None:
    rng = np.random.default_rng(seed)
    arrs = [
        (rng.normal(size=(FEATURES, SIDE_HIDDEN)) * 0.25).astype("<f4"),
        (rng.normal(size=(SIDE_HIDDEN,)) * 0.1).astype("<f4"),
        (rng.normal(size=(BOX_INPUT, BOX_HIDDEN)) * 0.25).astype("<f4"),
        (rng.normal(size=(BOX_HIDDEN,)) * 0.1).astype("<f4"),
        (rng.normal(size=(BOX_HIDDEN, 4)) * 0.2).astype("<f4"),
        (rng.normal(size=(4,)) * 0.05).astype("<f4"),
    ]
    np.savez(path, *arrs, center=rng.normal(size=(FEATURES,)).astype("<f4"),
             gain=rng.uniform(0.25, 4.0, size=(FEATURES,)).astype("<f4"))


def assert_matches_loaded_edge_table_schema(test: unittest.TestCase, doc: dict) -> None:
    test.assertEqual((set(doc), type(doc["version"]), doc["version"]), (EXPECTED_KEYS, int, 1))

    def check_f32_vec(name: str, length: int, *, non_zero: bool = False, positive: bool = False) -> None:
        arr = doc[name]
        test.assertTrue(isinstance(arr, list) and len(arr) == length, name)
        for i, v in enumerate(arr):
            test.assertTrue(isinstance(v, (int, float)) and not isinstance(v, bool), f"{name}[{i}]")
            fv = float(np.float32(float(v)))
            test.assertTrue(math.isfinite(float(v)) and math.isfinite(fv), f"{name}[{i}]={v}")
            if non_zero:
                test.assertNotEqual(fv, 0.0, f"{name}[{i}]")
            if positive:
                test.assertGreater(fv, 0.0, f"{name}[{i}]")

    def check_i8_mat(name: str, rows: int, cols: int) -> None:
        mat = doc[name]
        test.assertTrue(isinstance(mat, list) and len(mat) == rows, name)
        for r, row in enumerate(mat):
            test.assertTrue(isinstance(row, list) and len(row) == cols, f"{name}[{r}]")
            for c, v in enumerate(row):
                test.assertTrue(type(v) is int and -127 <= v <= 127, f"{name}[{r}][{c}]")

    check_f32_vec("center", FEATURES); check_f32_vec("gain", FEATURES, non_zero=True)
    check_i8_mat("side", FEATURES, SIDE_HIDDEN); check_f32_vec("side_scale", SIDE_HIDDEN, positive=True); check_f32_vec("side_bias", SIDE_HIDDEN)
    check_i8_mat("box", BOX_INPUT, BOX_HIDDEN); check_f32_vec("box_scale", BOX_HIDDEN, positive=True); check_f32_vec("box_bias", BOX_HIDDEN)
    check_f32_vec("out", BOX_HIDDEN)
    test.assertTrue(isinstance(doc["offset"], (int, float)) and not isinstance(doc["offset"], bool) and math.isfinite(float(doc["offset"])))


class TrainEdgesSplitTest(TempDirCase):
    prefix = "folo-edge-holdouts-"

    def test_extra_holdouts_refill_from_the_same_order(self):
        images = [{"id": i, "file_name": f"{i:012}.jpg"} for i in range(1, 8)]
        order = [5, 3, 4, 2, 6, 1]  # 7 was already held out by the reference split.
        self.assertEqual(train_edges.select_ids(order, images, [], 3), [3, 4, 5])
        dev = self.root / "dev.txt"
        rank = self.root / "rank.txt"
        dev.write_text("000000000003.jpg\n000000000007.jpg\n", encoding="utf-8-sig")
        rank.write_text("\n000000000004.jpg\n000000000003.jpg\n", encoding="utf-8")
        for lists in ([dev, rank], [str(rank), dev]):
            self.assertEqual(train_edges.select_ids(order, images, lists, 3), [2, 5, 6])

    def test_reject_invalid_or_exhausted_holdouts(self):
        images = [{"id": 1, "file_name": "000000000001.jpg"}]
        path = self.root / "exclude.txt"
        for text, error in [
            (" \n", "empty exclusion list"),
            ("000000000001.jpg\nunknown.jpg", "unknown train2017 filename"),
            ("000000000001.jpg", "only 0 remain"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                path.write_text(text, encoding="utf-8")
                train_edges.select_ids([1], images, [path], 1)

    def test_short_pool_and_ambiguous_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "only 1 remain"):
            train_edges.select_ids([1], [], [], 2)
        images = [{"id": i, "file_name": "same.jpg"} for i in (1, 2)]
        path = self.root / "exclude.txt"
        path.write_text("same.jpg", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate filename"):
            train_edges.select_ids([1, 2], images, [path], 1)


class TrainEdgesJsonTest(TempDirCase):
    prefix = "folo-train-edges-"

    def test_emit_json_matches_schema_and_rust_quantization(self) -> None:
        npz, out_json = self.root / "edge.npz", self.root / "edges.json"
        write_synthetic_npz(npz, seed=31)
        q, returned = train_edges.quantize_model(npz), train_edges.emit_json(npz, out_json)
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(returned, doc)
        assert_matches_loaded_edge_table_schema(self, doc)
        self.assertEqual((doc["side"], doc["box"], np.float32(doc["offset"])), (q["side"].tolist(), q["box"].tolist(), q["offset"][0]))
        for key in ("center", "gain", "side_scale", "side_bias", "box_scale", "box_bias", "out"):
            np.testing.assert_array_equal(np.array(doc[key], dtype="<f4"), q[key])

    def test_quantize_model_rejects_degenerate_zero_column_or_nonfinite(self) -> None:
        npz = self.root / "edge.npz"
        write_synthetic_npz(npz, seed=41)
        state = dict(np.load(npz))
        for name, key, index, value in (("zero_col", "arr_0", (slice(None), 0), 0.0), ("zero_gain", "gain", 3, 0.0), ("nan", "arr_5", 0, np.nan)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bad = {**state, key: state[key].copy()}
                bad[key][index] = value
                path = self.root / f"{name}.npz"
                np.savez(path, **bad)
                train_edges.emit_json(path, self.root / f"{name}.json")

    def test_cli_export_and_cpu_fit_json_and_default_weights_rs(self) -> None:
        write_synthetic_npz(self.root / "edge.npz", seed=53)

        def run_edges(*args):
            proc = run_script(FUSION_DIR / "train_edges.py", *args)
            self.assertEqual(proc.returncode, 0, proc.stderr)

        run_edges("export", str(self.root))
        rs_text = (self.root / "weights.rs").read_text(encoding="utf-8")
        self.assertIn("pub(super) static SIDE: [[i8; 48]; 136]", rs_text)
        self.assertIn("pub(super) static BOX: [[i8; 24]; 144]", rs_text)

        run_edges("export", "--json", str(self.root))
        doc_default = json.loads((self.root / "edges.json").read_text(encoding="utf-8"))
        assert_matches_loaded_edge_table_schema(self, doc_default)

        for extra, out_path in (
            (["--output", str(self.root / "nested/custom.json")], self.root / "nested/custom.json"),
            (["--json", "--output", str(self.root / "custom.dat")], self.root / "custom.dat"),
        ):
            run_edges("export", *extra, str(self.root))
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), doc_default)

        fit_dir = self.root / "fit_run"
        fit_dir.mkdir()
        rng, n_boxes = np.random.default_rng(67), 8
        rows = np.zeros((n_boxes * 4, 8 + FEATURES), dtype="<f4")
        rows[:, 3], rows[:, 4] = rng.uniform(0.2, 0.95, n_boxes * 4), np.tile(np.arange(4, dtype="<f4"), n_boxes)
        rows[:, 5], rows[:, 6] = rng.uniform(0.55, 0.95, n_boxes * 4), rng.uniform(-0.08, 0.08, n_boxes * 4)
        rows[:, 8:], rows[:, 12], rows[:, 13], rows[:, 19] = rng.normal(size=(n_boxes * 4, FEATURES)).astype("<f4"), np.log(48.0), np.log(48.0), 1.0
        rows.tofile(fit_dir / "edges.f32")

        fit_out = fit_dir / "folo2_edges.json"
        run_edges("fit", "--cpu", "--steps", "2", "--stop-step", "2", "--batch", "8", "--json", "--output", str(fit_out), str(fit_dir))
        assert_matches_loaded_edge_table_schema(self, json.loads(fit_out.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
