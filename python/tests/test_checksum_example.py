"""The example in docs/FORMAT.md that gives a changed checkpoint new checksums: without it no run starts from the file."""

from __future__ import annotations

import json, re, struct, subprocess, sys, unittest, zlib
from pathlib import Path

import _helpers

PAGE = _helpers.REPO_ROOT / "docs/FORMAT.md"


class TestChecksumExample(unittest.TestCase):
    def setUp(self) -> None:
        (self.example,) = (
            code
            for code in re.findall(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.M | re.S)
            if "data_crc32" in code
        )
        self.folder = _helpers.make_temp_dir("checksum-example")
        self.addCleanup(_helpers.remove_temp_dir, self.folder)

    def new_values(self, changed: bytes) -> dict:
        """What the example writes for the checkpoint ``changed``."""
        (self.folder / "changed.folo").write_bytes(changed)
        subprocess.run([sys.executable, "-c", self.example], cwd=self.folder, check=True, timeout=60)
        return json.loads(_helpers.read_folo(self.folder / "new.folo")[0]["folo.train"])

    def test_the_value_of_removed_averaged_weights_goes_too(self) -> None:
        train = {"epochs": 1, "data_crc32": 1, "ema_crc32": 2}
        tensors = {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        header = json.dumps({"__metadata__": {"folo.train": json.dumps(train)}, **tensors}).encode()
        new = self.new_values(struct.pack("<Q", len(header)) + header + b"1234")
        self.assertEqual(new, {"epochs": 1, "data_crc32": zlib.crc32(b"1234")})

    def test_averaged_weights_checksum_follows_offset_order(self) -> None:
        train = {"epochs": 1, "data_crc32": 1, "ema_crc32": 2}
        tensors = {
            "ema.b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
            "ema.a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }
        data = b"aaaaXXXXbbbb"
        header = json.dumps({"__metadata__": {"folo.train": json.dumps(train)}, **tensors}).encode()
        new = self.new_values(struct.pack("<Q", len(header)) + header + data)
        self.assertEqual(
            new,
            {"epochs": 1, "data_crc32": zlib.crc32(data), "ema_crc32": zlib.crc32(b"aaaabbbb")},
        )

    @_helpers.needs_library
    def test_a_run_starts_from_a_changed_checkpoint_after_the_example(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        meta, table, data = _helpers.read_folo(Path(run.model))
        written = json.loads(meta["folo.train"])
        raw = bytearray(Path(run.model).read_bytes())

        def start(weights: str) -> "subprocess.CompletedProcess[str]":
            flags = ["--epochs", "1", "--batch", "2", "--imgsz", "64", "--device", "cpu", "--project", "runs", "--json"]
            return subprocess.run(
                [str(_helpers.find_folo_cli()), "train", "--weights", weights, "--data", str(run.dataset), *flags],
                cwd=self.folder,
                capture_output=True,
                text=True,
                timeout=300,
            )

        self.assertEqual(self.new_values(raw), written)  # For a file that nobody changed they are the ones that training wrote.

        first = table["backbone.stem.conv.weight"]["data_offsets"][0]
        raw[len(raw) - len(data) + first] ^= 1
        new = self.new_values(raw)
        refused = start("changed.folo")
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn("does not match its checksum", refused.stdout)
        self.assertEqual([name for name in written if new[name] != written[name]], ["data_crc32"])
        accepted = start("new.folo")
        self.assertEqual(accepted.returncode, 0, accepted.stdout + accepted.stderr)


if __name__ == "__main__":
    unittest.main()
