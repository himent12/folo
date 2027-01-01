"""The cases of changelog.py: python3 tools/changelog-test.py"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import changelog  # noqa: E402

BEFORE = """# Changelog

Intro.

## Unreleased

### Fixed
- An old fix
  on two lines.

### Added
- An old feature.

## 0.1.0 (2026-11)

### Fixed
- Released.
"""
AFTER = """# Changelog

Intro.

## Unreleased

### Fixed
- An old fix
  on two lines.
- Fix A.
- Fix B, see [the CLI](docs/CLI.md#predict)
  and [a page](https://example.org/x).

### Changed
- Faster.
- And smaller.

### Added
- An old feature.

## 0.1.0 (2026-11)

### Fixed
- Released.
"""


class Changelog(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(prefix="folo-changelog-", dir=os.environ.get("FOLO_TEST_TMP"))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "docs").mkdir()
        (self.root / "docs/CLI.md").touch()
        (self.root / "changelog.d").mkdir()
        (self.root / "changelog.d/README.md").write_text("How to write one.\n")
        self.write("CHANGELOG.md", BEFORE)

    def write(self, name: str, text: str) -> None:
        (self.root / name).write_bytes(text.encode())

    def text(self) -> str:
        return (self.root / "CHANGELOG.md").read_bytes().decode()

    def files(self) -> list:
        return sorted(path.name for path in (self.root / "changelog.d").iterdir())

    def run_it(self, check: bool = False) -> tuple:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as said:
            code = changelog.main(self.root, check)
        return code, said.getvalue()

    def test_entries_go_to_the_end_of_their_sections_by_file_name(self) -> None:
        self.write("changelog.d/b-fix.md", "Fixed\n- Fix B, see [the CLI](docs/CLI.md#predict)\n  and [a page](https://example.org/x).\n\n")
        self.write("changelog.d/speed.md", "Changed\n- Faster.\n- And smaller.")
        self.write("changelog.d/a-fix.md", "Fixed\n- Fix A.\n")
        self.assertEqual(self.run_it(check=True), (0, ""))
        self.assertEqual((self.text(), len(self.files())), (BEFORE, 4), "a check changes nothing")
        self.assertEqual(self.run_it(), (0, ""))
        self.assertEqual(self.text(), AFTER)
        self.assertEqual(self.files(), ["README.md"])
        self.assertEqual(self.run_it(), (0, ""))
        self.assertEqual(self.text(), AFTER, "nothing is left to do")

    def test_missing_headings_are_made(self) -> None:
        for before, after in (
            ("# C\n\n## Unreleased\n\n## 0.1.0\n- Old.\n", "# C\n\n## Unreleased\n\n### Fixed\n- F.\n\n### Added\n- A.\n\n## 0.1.0\n- Old.\n"),
            ("# C\n\n## 0.1.0\n\n### Added\n- Old.\n", "# C\n\n## Unreleased\n\n### Fixed\n- F.\n\n### Added\n- A.\n\n## 0.1.0\n\n### Added\n- Old.\n"),
            ("# C\n", "# C\n\n## Unreleased\n\n### Fixed\n- F.\n\n### Added\n- A.\n"),
        ):
            with self.subTest(before):
                self.write("CHANGELOG.md", before)
                self.write("changelog.d/1.md", "Added\n- A.\n")
                self.write("changelog.d/2.md", "Fixed\n- F.\n")
                self.assertEqual(self.run_it(), (0, ""))
                self.assertEqual(self.text(), after)

    def test_a_mistake_is_named_and_stops_everything(self) -> None:
        self.write("changelog.d/good.md", "Fixed\n- Good.\n")
        for name, text, want in (
            ("x.md", "Fixes\n- X.\n", "changelog.d/x.md: the first line must be Fixed, Changed or Added, not 'Fixes'"),
            ("x.md", "- X.\n", "the first line must be"), ("x.md", "", "the first line must be"), ("x.md", "Fixed\n", "the second line must start the entry"),
            ("x.md", "Fixed\n\n- X.\n", "the second line must start the entry"), ("x.md", "Fixed\n- X.\nmore\n", "x.md, line 3: must start with '- ' or two spaces"),
            ("x.md", "Fixed\n- X.\n\n## 0.2.0\n", "x.md, line 4: must start"), ("x.md", "Fixed\n- [X](../docs/CLI.md)\n", "the link ../docs/CLI.md leads nowhere"),
            ("x.md", "Fixed\n- [X](docs/CLL.md#x)\n", "the link docs/CLL.md leads nowhere"), ("x.txt", "Fixed\n- X.\n", "x.txt: only files that end in .md belong here"),
        ):
            for check in (True, False):
                with self.subTest(text=text, check=check):
                    self.write(f"changelog.d/{name}", text)
                    code, said = self.run_it(check)
                    self.assertEqual(code, 1)
                    self.assertIn(want, said)
                    self.assertEqual((self.text(), self.files()), (BEFORE, sorted(["README.md", "good.md", name])))
                    (self.root / "changelog.d" / name).unlink()

    def test_the_real_changelog_only_gains_lines(self) -> None:
        real = (ROOT / "CHANGELOG.md").read_bytes().decode().replace("\r\n", "\n")
        self.write("CHANGELOG.md", real)
        for section in changelog.SECTIONS:
            self.write(f"changelog.d/{section}.md", f"{section}\n- Only in this test: {section}.\n")
        self.assertEqual(self.run_it(), (0, ""))
        new = self.text().split("\n")
        self.assertEqual([line for line in new if line.startswith("- Only in this test")], [f"- Only in this test: {s}." for s in changelog.SECTIONS])
        rest = iter(new)
        self.assertEqual([line for line in real.split("\n") if line not in rest], [], "every line is still there, in the same order")


if __name__ == "__main__":
    unittest.main()
