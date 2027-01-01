"""Exports that cannot be written. A limit on the size of a file stands in for a full disk: the write fails in the same way."""

from __future__ import annotations

import os, subprocess, sys, unittest
from itertools import product

import _helpers
import folo

# In a process of its own, because the limit is for all files of a process.
SCRIPT = """
import resource, signal, sys
import folo

weights, kind, output, limit = sys.argv[1:]
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (int(limit), resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
try: folo.export(weights, kind, output)
except folo.FoloIoError as exc: print(exc)
"""


@unittest.skipUnless(sys.platform == "linux", "the limit is tested on Linux")
@_helpers.needs_library
class TestFailedExport(unittest.TestCase):
    def setUp(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        self.model, self.folder = run.model, _helpers.make_temp_dir("failed-export")
        self.addCleanup(_helpers.remove_temp_dir, self.folder)

    def test_a_full_disk_names_the_output(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(_helpers.PYTHON_DIR)}
        output = self.folder / "out.file"
        for kind in ("weights", "folo", "folo-f16", "onnx"):
            size = folo.export(self.model, kind, output).bytes
            self.assertGreater(size, 1 << 20)  # A smaller file fits into the buffer, and fails in only one of two ways.
            output.write_text("old")
            for limit in (1 << 16, size - 100):  # In the middle, and in the last bytes, which a buffer may hold until the end.
                with self.subTest(kind=kind, limit=limit):
                    done = subprocess.run([sys.executable, "-c", SCRIPT, self.model, kind, output, str(limit)], env=env, capture_output=True, text=True, timeout=120)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn(f"{output}: File too large", done.stdout)
                    self.assertEqual((os.listdir(self.folder), output.read_text()), (["out.file"], "old"))

    def test_a_folder_that_takes_no_file_names_the_output(self) -> None:
        (self.folder / "file").touch()
        locked = self.folder / "locked"
        locked.mkdir(mode=0o500)
        cases = [(self.folder / "file" / "new" / "out.file", "Not a directory")]
        if os.geteuid() != 0: cases.append((locked / "out.file", "Permission denied"))  # Root may write everywhere.
        for (output, reason), kind in product(cases, ("folo", "onnx")):
            with self.subTest(reason=reason, kind=kind):
                with self.assertRaises(folo.FoloIoError) as failed: folo.export(self.model, kind, output)
                self.assertIn(f"cannot create {output}: ", str(failed.exception))
                self.assertIn(reason, str(failed.exception))
        self.assertEqual(os.listdir(locked), [])


if __name__ == "__main__":
    unittest.main()
