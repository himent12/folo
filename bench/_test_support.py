"""Standard-library helpers for benchmark tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


def make_temp_dir(prefix: str) -> TemporaryDirectory:
    """Create a test scratch directory under FOLO_TEST_TMP when configured."""
    root = os.environ.get("FOLO_TEST_TMP") or None
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=root, prefix=prefix)


def run_script(script: Path, *args):
    """Run a harness with the test interpreter and capture both streams for assertions."""
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)


class TempDirCase(unittest.TestCase):
    """TestCase base providing an isolated scratch directory `self.root` under `FOLO_TEST_TMP`."""

    prefix = "folo-bench-"

    def setUp(self) -> None:
        tmp = make_temp_dir(self.prefix)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
