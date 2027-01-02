"""The example in docs/FORMAT.md that gives a changed checkpoint new checksums: without it no run starts from the file."""

from __future__ import annotations

import json, re, struct, subprocess, sys, unittest, zlib
from pathlib import Path

import _helpers

PAGE = _helpers.REPO_ROOT / "docs/FORMAT.md"


class TestChecksumExample(unittest.TestCase):
    def setUp(self) -> None:
        (self.example,) = (code for code in re.findall(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.M | re.S) if "data_crc32" in code)
        self.folder = _helpers.temp_dir(self, "checksum-example")

    def new_values(self, changed: bytes) -> dict:
        """What the example writes for the checkpoint ``changed``."""
        (self.folder / "changed.folo").write_bytes(changed)
        subprocess.run([sys.executable, "-c", self.example], cwd=self.folder, check=True, timeout=60)
        return json.loads(_helpers.read_folo(self.folder / "new.folo")[0]["folo.train"])

    def _pack(self, tensors: dict, data: bytes) -> bytes:
        header = json.dumps({"__metadata__": {"folo.train": json.dumps({"epochs": 1, "data_crc32": 1, "ema_crc32": 2})}, **tensors}).encode()
        return struct.pack("<Q", len(header)) + header + data

    def test_the_value_of_removed_averaged_weights_goes_too(self) -> None:
        self.assertEqual(self.new_values(self._pack({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"1234")), {"epochs": 1, "data_crc32": zlib.crc32(b"1234")})

    def test_averaged_weights_checksum_follows_offset_order(self) -> None:
        tensors = {k: {"dtype": "F32", "shape": [1], "data_offsets": o} for k, o in (("ema.b", [8, 12]), ("a", [4, 8]), ("ema.a", [0, 4]))}
        data = b"aaaaXXXXbbbb"
        self.assertEqual(self.new_values(self._pack(tensors, data)), {"epochs": 1, "data_crc32": zlib.crc32(data), "ema_crc32": zlib.crc32(b"aaaabbbb")})

    @_helpers.needs_library
    def test_a_run_starts_from_a_changed_checkpoint_after_the_example(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        meta, table, data = _helpers.read_folo(Path(run.model))
        written, raw = json.loads(meta["folo.train"]), bytearray(Path(run.model).read_bytes())

        def start(weights: str) -> "subprocess.CompletedProcess[str]":
            cmd = [str(_helpers.find_folo_cli()), "train", "--weights", weights, "--data", str(run.dataset), "--epochs", "1", "--batch", "2", "--imgsz", "64", "--device", "cpu", "--project", "runs", "--json"]
            return subprocess.run(cmd, cwd=self.folder, capture_output=True, text=True, timeout=300)

        self.assertEqual(self.new_values(raw), written)  # For a file that nobody changed they are the ones that training wrote.
        raw[len(raw) - len(data) + table["backbone.stem.conv.weight"]["data_offsets"][0]] ^= 1
        new, refused = self.new_values(raw), start("changed.folo")
        self.assertEqual((refused.returncode, [n for n in written if new[n] != written[n]]), (1, ["data_crc32"]), refused.stderr)
        self.assertIn("does not match its checksum", refused.stdout)
        accepted = start("new.folo")
        self.assertEqual(accepted.returncode, 0, accepted.stdout + accepted.stderr)


if __name__ == "__main__":
    unittest.main()
