"""Unit tests for bench/fusion/train_edges.py JSON export schema compatibility with LoadedEdgeTable."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

FUSION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(FUSION_DIR), str(FUSION_DIR.parent)]
from _test_support import make_temp_dir, run_script  # noqa: E402
import train_edges  # noqa: E402

EXPECTED_KEYS = {
    "version",
    "center",
    "gain",
    "side",
    "side_scale",
    "side_bias",
    "box",
    "box_scale",
    "box_bias",
    "out",
    "offset",
}
FEATURES = 136
SIDE_HIDDEN = 48
BOX_INPUT = 144
BOX_HIDDEN = 24


def write_synthetic_npz(path: Path, seed: int = 19) -> None:
    rng = np.random.default_rng(seed)
    W = (rng.normal(size=(FEATURES, SIDE_HIDDEN)) * 0.25).astype("<f4")
    b = (rng.normal(size=(SIDE_HIDDEN,)) * 0.1).astype("<f4")
    U = (rng.normal(size=(BOX_INPUT, BOX_HIDDEN)) * 0.25).astype("<f4")
    c = (rng.normal(size=(BOX_HIDDEN,)) * 0.1).astype("<f4")
    P = (rng.normal(size=(BOX_HIDDEN, 4)) * 0.2).astype("<f4")
    f = (rng.normal(size=(4,)) * 0.05).astype("<f4")
    center = rng.normal(size=(FEATURES,)).astype("<f4")
    gain = rng.uniform(0.25, 4.0, size=(FEATURES,)).astype("<f4")
    np.savez(path, W, b, U, c, P, f, center=center, gain=gain)


def assert_matches_loaded_edge_table_schema(test: unittest.TestCase, doc: dict) -> None:
    test.assertEqual(set(doc.keys()), EXPECTED_KEYS)
    test.assertIs(type(doc["version"]), int)
    test.assertEqual(doc["version"], 1)

    def check_f32_vec(name: str, length: int, *, non_zero: bool = False, positive: bool = False) -> None:
        arr = doc[name]
        test.assertIsInstance(arr, list, name)
        test.assertEqual(len(arr), length, name)
        for i, v in enumerate(arr):
            test.assertIsInstance(v, (int, float), f"{name}[{i}]")
            test.assertNotIsInstance(v, bool, f"{name}[{i}]")
            fv = float(v)
            test.assertTrue(math.isfinite(fv) and math.isfinite(float(np.float32(fv))), f"{name}[{i}]={v}")
            if non_zero:
                test.assertNotEqual(float(np.float32(fv)), 0.0, f"{name}[{i}]")
            if positive:
                test.assertGreater(float(np.float32(fv)), 0.0, f"{name}[{i}]")

    def check_i8_mat(name: str, rows: int, cols: int) -> None:
        mat = doc[name]
        test.assertIsInstance(mat, list, name)
        test.assertEqual(len(mat), rows, name)
        for r, row in enumerate(mat):
            test.assertIsInstance(row, list, f"{name}[{r}]")
            test.assertEqual(len(row), cols, f"{name}[{r}]")
            for c, v in enumerate(row):
                test.assertIs(type(v), int, f"{name}[{r}][{c}] must be exact int")
                test.assertGreaterEqual(v, -127, f"{name}[{r}][{c}]")
                test.assertLessEqual(v, 127, f"{name}[{r}][{c}]")

    check_f32_vec("center", FEATURES)
    check_f32_vec("gain", FEATURES, non_zero=True)
    check_i8_mat("side", FEATURES, SIDE_HIDDEN)
    check_f32_vec("side_scale", SIDE_HIDDEN, positive=True)
    check_f32_vec("side_bias", SIDE_HIDDEN)
    check_i8_mat("box", BOX_INPUT, BOX_HIDDEN)
    check_f32_vec("box_scale", BOX_HIDDEN, positive=True)
    check_f32_vec("box_bias", BOX_HIDDEN)
    check_f32_vec("out", BOX_HIDDEN)
    test.assertIsInstance(doc["offset"], (int, float))
    test.assertNotIsInstance(doc["offset"], bool)
    test.assertTrue(math.isfinite(float(doc["offset"])))


class TrainEdgesJsonTest(unittest.TestCase):
    def test_emit_json_matches_schema_and_rust_quantization(self) -> None:
        with make_temp_dir("folo-train-edges-") as tmp:
            root = Path(tmp)
            npz = root / "edge.npz"
            write_synthetic_npz(npz, seed=31)
            q = train_edges.quantize_model(npz)
            out_json = root / "edges.json"
            returned = train_edges.emit_json(npz, out_json)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(returned, doc)
            assert_matches_loaded_edge_table_schema(self, doc)

            # Verify exact float32 / int8 round-trip against quantize_model output.
            self.assertEqual(doc["side"], q["side"].tolist())
            self.assertEqual(doc["box"], q["box"].tolist())
            for key in ("center", "gain", "side_scale", "side_bias", "box_scale", "box_bias", "out"):
                np.testing.assert_array_equal(np.array(doc[key], dtype="<f4"), q[key])
            self.assertEqual(np.float32(doc["offset"]), q["offset"][0])

    def test_quantize_model_rejects_degenerate_zero_column_or_nonfinite(self) -> None:
        with make_temp_dir("folo-train-edges-bad-") as tmp:
            root = Path(tmp)
            npz = root / "edge.npz"
            write_synthetic_npz(npz, seed=41)
            state = dict(np.load(npz))

            for name, key, index, value in [
                ("zero_col", "arr_0", (slice(None), 0), 0.0),
                ("zero_gain", "gain", 3, 0.0),
                ("nan", "arr_5", 0, np.nan),
            ]:
                with self.subTest(name=name):
                    bad = dict(state)
                    bad[key] = state[key].copy()
                    bad[key][index] = value
                    path = root / f"{name}.npz"
                    np.savez(path, **bad)
                    with self.assertRaises(ValueError):
                        train_edges.emit_json(path, root / f"{name}.json")

    def test_cli_export_and_cpu_fit_json_and_default_weights_rs(self) -> None:
        with make_temp_dir("folo-train-edges-cli-") as tmp:
            root = Path(tmp)
            npz = root / "edge.npz"
            write_synthetic_npz(npz, seed=53)

            def run_edges(*args):
                proc = run_script(FUSION_DIR / "train_edges.py", *args)
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # Default `export` still writes `weights.rs` for backward compatibility.
            run_edges("export", str(root))
            rs_text = (root / "weights.rs").read_text(encoding="utf-8")
            self.assertIn("pub(super) static SIDE: [[i8; 48]; 136]", rs_text)
            self.assertIn("pub(super) static BOX: [[i8; 24]; 144]", rs_text)

            # `export --json` writes `<dir>/edges.json`.
            run_edges("export", "--json", str(root))
            doc_default = json.loads((root / "edges.json").read_text(encoding="utf-8"))
            assert_matches_loaded_edge_table_schema(self, doc_default)

            # `export --output custom.json` auto-detects JSON from suffix; `--json --output custom.dat` forces JSON.
            for extra, out_path in [
                (["--output", str(root / "nested" / "custom.json")], root / "nested" / "custom.json"),
                (["--json", "--output", str(root / "custom.dat")], root / "custom.dat"),
            ]:
                run_edges("export", *extra, str(root))
                doc = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(doc, doc_default)

            # End-to-end CPU `fit --json` on synthetic `edges.f32`.
            fit_dir = root / "fit_run"
            fit_dir.mkdir()
            rng = np.random.default_rng(67)
            n_boxes = 8
            rows = np.zeros((n_boxes * 4, 8 + FEATURES), dtype="<f4")
            rows[:, 3] = rng.uniform(0.2, 0.95, size=n_boxes * 4)
            rows[:, 4] = np.tile(np.arange(4, dtype="<f4"), n_boxes)
            rows[:, 5] = rng.uniform(0.55, 0.95, size=n_boxes * 4)
            rows[:, 6] = rng.uniform(-0.08, 0.08, size=n_boxes * 4)
            rows[:, 8:] = rng.normal(size=(n_boxes * 4, FEATURES)).astype("<f4")
            rows[:, 8 + 4] = np.log(48.0)
            rows[:, 8 + 5] = np.log(48.0)
            rows[:, 8 + 11] = 1.0
            rows.tofile(fit_dir / "edges.f32")

            fit_out = fit_dir / "folo2_edges.json"
            run_edges(
                "fit",
                "--cpu",
                "--steps",
                "2",
                "--stop-step",
                "2",
                "--batch",
                "8",
                "--json",
                "--output",
                str(fit_out),
                str(fit_dir),
            )
            doc_fit = json.loads(fit_out.read_text(encoding="utf-8"))
            assert_matches_loaded_edge_table_schema(self, doc_fit)


if __name__ == "__main__":
    unittest.main()
