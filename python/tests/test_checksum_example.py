"""The example in docs/FORMAT.md that gives a changed checkpoint new checksums: without it no run starts from the file."""

from __future__ import annotations

import json, re, subprocess, sys, tempfile, unittest
from pathlib import Path

import _helpers

PAGE = _helpers.REPO_ROOT / "docs/FORMAT.md"


@_helpers.needs_library
class TestChecksumExample(unittest.TestCase):
    def test_a_run_starts_from_a_changed_checkpoint_after_the_example(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        (example,) = (code for code in re.findall(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.M | re.S) if "data_crc32" in code)
        meta, table, data = _helpers.read_folo(Path(run.model))
        written = json.loads(meta["folo.train"])
        raw = bytearray(Path(run.model).read_bytes())
        with tempfile.TemporaryDirectory() as folder:
            def start(weights: str) -> "subprocess.CompletedProcess[str]":
                flags = ["--epochs", "1", "--batch", "2", "--imgsz", "64", "--device", "cpu", "--project", "runs", "--json"]
                return subprocess.run([str(_helpers.find_folo_cli()), "train", "--weights", weights, "--data", str(run.dataset), *flags], cwd=folder, capture_output=True, text=True, timeout=300)

            def new_values() -> dict:
                subprocess.run([sys.executable, "-c", example], cwd=folder, check=True, timeout=60)
                return json.loads(_helpers.read_folo(Path(folder, "new.folo"))[0]["folo.train"])

            changed = Path(folder, "changed.folo")
            changed.write_bytes(raw)
            self.assertEqual(new_values(), written)  # For a file that nobody changed they are the ones that training wrote.

            first = table["backbone.stem.conv.weight"]["data_offsets"][0]
            raw[len(raw) - len(data) + first] ^= 1
            changed.write_bytes(raw)
            refused = start("changed.folo")
            self.assertEqual(refused.returncode, 1, refused.stderr)
            self.assertIn("does not match its checksum", refused.stdout)
            new = new_values()
            self.assertEqual([name for name in written if new[name] != written[name]], ["data_crc32"])
            accepted = start("new.folo")
            self.assertEqual(accepted.returncode, 0, accepted.stdout + accepted.stderr)


if __name__ == "__main__":
    unittest.main()
