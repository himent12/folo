"""Exports to a disk that is full. A limit on the size of a file stands in for it: the write fails in the same way."""

from __future__ import annotations

import os, subprocess, sys, tempfile, unittest
from pathlib import Path

import _helpers
import folo

# In a process of its own, because the limit is for all files of a process.
SCRIPT = """
import resource, signal, sys
import folo

weights, kind, output, limit = sys.argv[1:]
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (int(limit), resource.RLIM_INFINITY))
try: folo.export(weights, kind, output)
except folo.FoloIoError as exc: print(exc)
"""


@unittest.skipUnless(sys.platform == "linux", "the limit is tested on Linux")
@_helpers.needs_library
class TestFullDisk(unittest.TestCase):
    def test_an_export_names_its_output(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        env = {**os.environ, "PYTHONPATH": str(_helpers.PYTHON_DIR)}
        for kind in ("weights", "folo", "folo-f16", "onnx"):
            with tempfile.TemporaryDirectory() as folder:
                output = Path(folder, "out.file")
                size = folo.export(run.model, kind, output).bytes
                self.assertGreater(size, 1 << 20)  # A smaller file fits into the buffer, and fails in only one of two ways.
                output.write_text("old")
                for limit in (1 << 16, size - 100):  # In the middle, and in the last bytes, which the buffer holds until the end.
                    with self.subTest(kind=kind, limit=limit):
                        done = subprocess.run([sys.executable, "-c", SCRIPT, run.model, kind, output, str(limit)], env=env, capture_output=True, text=True, timeout=120)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertIn(f"{output}: File too large", done.stdout)
                        self.assertEqual((os.listdir(folder), output.read_text()), (["out.file"], "old"))


if __name__ == "__main__":
    unittest.main()
