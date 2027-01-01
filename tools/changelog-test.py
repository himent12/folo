"""The cases of changelog.py: python3 tools/changelog-test.py"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
        folder = tempfile.TemporaryDirectory(prefix="folo-changelog-", dir=os.environ.get("FOLO_TEST_TMP") or None)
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
            ("x.md", "Fixed\n- X.\n\n## 0.2.0\n", "x.md, line 4: must start"), ("x.md", "Fixed\n- X.\n  ## 0.2.0\n", "x.md, line 3: an entry cannot have a heading"), ("x.md", "Fixed\n- [X](../docs/CLI.md)\n", "the link ../docs/CLI.md leads nowhere"),
            ("x.md", "Fixed\n- [X](docs/CLL.md#x)\n", "the link docs/CLL.md leads nowhere"), ("x.md", "Fixed\n- [X](docs/../../CLI.md)\n", "leads nowhere"),
            ("x.md", "Fixed\n- An old fix\n  on two lines.\n", "x.md: is in CHANGELOG.md already"),
            *(("x.md", f"Fixed\n- {link}\n", "changelog.d/good.md will lead nowhere") for link in (
                "[X](changelog.d/good.md)", "[X](docs/../changelog.d/good.md#a)", "[X]( changelog.d/good.md )", "[X](\n  changelog.d/good.md)", "[X](<changelog.d/good.md>)",
                "[X][1]\n\n  [1]: changelog.d/good.md", "[X](https://github.com/o/r/blob/main/changelog.d/good.md)", "A ` here.\n- [X](changelog.d/good.md) and ` there.",
            )),
            ("x.md", "Fixed\n- [X](\n  docs/CLL.md)\n", "the link docs/CLL.md leads nowhere"), ("x.md", "Fixed\n- [X][1]\n\n  [1]: docs/CLL.md\n", "the link docs/CLL.md leads nowhere"),
            *(("x.md", f"Fixed\n- [X][1]\n  \n  [1]:{link}\n", "the link docs/") for link in (
                " docs/CLL.md 't'", "\n  docs/CLL.md", " <docs/C L L.md> (t)", " <docs/C\\> L.md>", " <docs/CLI.md missing>", " docs/CLI.md)",
            )),
            *(("x.md", f"Fixed\n- {link}\n", "the link docs/") for link in ("[X](<docs/CLI.md missing>)", "[X](docs/CLI.md>)", "[X][1]\n- [1]: docs/CLL.md")),
            *(("x.md", f"Fixed\n- X.\n\n  {line}\n", "x.md, line 4: code blocks, HTML and") for line in ("```sh", "~~~", "<!-- X", "<pre>", "---", "- ```")),
            ("x.txt", "Fixed\n- X.\n", "x.txt: only files that end in .md belong here"),
        ):
            for check in (True, False):
                with self.subTest(text=text, check=check):
                    self.write(f"changelog.d/{name}", text)
                    code, said = self.run_it(check)
                    self.assertEqual(code, 1)
                    self.assertIn(want, said)
                    self.assertEqual((self.text(), self.files()), (BEFORE, sorted(["README.md", "good.md", name])))
                    (self.root / "changelog.d" / name).unlink()

    def test_a_link_to_an_entry_with_an_odd_path_is_refused(self) -> None:
        files = ["-good.md", "README.md-extra.md", "good.md"]
        for name in files:
            self.write(f"changelog.d/{name}", f"Fixed\n- {name}.\n")
        for other in ("./good.md", "-good.md", "README.md-extra.md"):
            self.write("changelog.d/x.md", f"Fixed\n- [X](changelog.d/{other})\n")
            for check in (True, False):
                with self.subTest(other=other, check=check):
                    code, said = self.run_it(check)
                    self.assertEqual((code, self.text(), self.files()), (1, BEFORE, sorted([*files, "README.md", "x.md"])))
                    self.assertIn(f"x.md: the link changelog.d/{other} leads nowhere", said)

    def test_a_file_that_is_not_utf8_is_named(self) -> None:
        (self.root / "changelog.d/x.md").write_bytes("Fixed\n- X.\n".encode("utf-16"))  # as the shell of Windows writes it
        code, said = self.run_it(check=True)
        self.assertEqual((code, said), (1, "changelog.d/x.md: is not UTF-8\n"))

    def test_an_error_while_merging_leaves_the_changelog(self) -> None:
        self.write("changelog.d/good.md", "Changed\n- Good.\n")
        with mock.patch.object(changelog, "merge", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_it()
        self.assertEqual((self.text(), self.files()), (BEFORE, ["README.md", "good.md"]))

    def test_right_entries_are_not_refused(self) -> None:
        self.write("changelog.d/a.md", (
            "\ufeffFixed\n- `arr[0](arg)` and ``a`[b](c)`` with [`x`](docs/CLI.md), [how](changelog.d/README.md), [us](mailto:a@b.c),\n"
            "  [source](docs/CLI.md?plain=1#L2), [site](HTTPS://example.org), [all](changelog.d/), [next](\n  docs/CLI.md), [space]( docs/CLI.md \"t\" ).\n"
            "- <https://example.org>, see changelog.d/, **bold** -- and `<pre>`\n  - or --- and a <b>tag</b>.\n"
            "- < 5 ms at the start, later\n  < 2 ms, and a log says\n  [INFO]: server started.\n  [WARN]: don't stop f(x) here.\n"
        ))
        self.write("changelog.d/b.md", "Fixed\n- Issue\n  #12 and ##13, and\n  #### a small heading.\n")
        self.write("changelog.d/c.md", "Fixed\n- Released.\n")  # the same words as in an older version
        self.write("changelog.d/d.md", "Fixed\n- An old fix\n")  # only the start of an older one
        self.assertEqual(self.run_it(), (0, ""))
        self.assertIn("  on two lines.\n- `arr[0](arg)` and", self.text())
        self.assertEqual(self.run_it(check=True), (0, ""), "the result passes the check too")

    def test_a_heading_in_another_form_stops_everything(self) -> None:
        """Markdown reads more forms than the script looks for. An entry could then land in a version that is released."""
        self.write("changelog.d/good.md", "Changed\n- Good.\n")
        for old, new, want in (
            ("## 0.1.0 (2026-11)", " ## 0.1.0 (2026-11)", "line 14: write '## 0.1.0 (2026-11)'"), ("## 0.1.0 (2026-11)", "##\t0.1.0 (2026-11)", "line 14: write"),
            ("## 0.1.0 (2026-11)", "## 0.1.0 (2026-11) ##", "line 14: write"), ("## Unreleased", "## Unreleased ", "line 5: write '## Unreleased'"),
            ("## Unreleased", "## unreleased", "line 5: write '## Unreleased'"), ("## Unreleased", "### Unreleased", "line 5: write '## Unreleased'"),
            ("### Added", "   ### Added", "line 11: write '### Added'"), ("### Added", "## Added", "line 11: write '### Added'"),
            *(("### Added", line + "\n### Added", "line 11: code blocks, HTML and") for line in ("```md", "````", "  ~~~", "<!--", "<pre>")),
            ("## 0.1.0 (2026-11)", "0.1.0\n-----", "line 15: code blocks, HTML and"), ("## 0.1.0 (2026-11)", "0.1.0\n  -", "line 15: code blocks, HTML and"),
            ("### Added", "### Fixed", "line 11: '### Fixed' is there twice"), ("## 0.1.0 (2026-11)", "## Unreleased", "line 14: '## Unreleased' is there twice"),
        ):
            before = BEFORE.replace(old, new, 1)
            self.write("CHANGELOG.md", before)
            for check in (True, False):
                with self.subTest(new=new, check=check):
                    code, said = self.run_it(check)
                    self.assertEqual(code, 1)
                    self.assertIn(f"CHANGELOG.md, {want}", said)
                    self.assertEqual((self.text(), self.files()), (before, ["README.md", "good.md"]))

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
        released = next(line for line in real.split("\n") if line.startswith("## ") and line != "## Unreleased")
        self.assertEqual(self.text()[self.text().index(f"\n{released}\n") :], real[real.index(f"\n{released}\n") :], "what is released stays as it is")


if __name__ == "__main__":
    unittest.main()
