"""Moves the entries of changelog.d/ into CHANGELOG.md. changelog.d/README.md says how to write one.

python3 tools/changelog.py --check    names every mistake in the entries and in the headings of CHANGELOG.md
python3 tools/changelog.py            for a release: puts each entry at the end of its section under Unreleased and
                                      deletes its file. With a mistake anywhere it changes nothing
"""
import posixpath
import re
import sys
from pathlib import Path
from typing import List, Tuple

SECTIONS = ("Fixed", "Changed", "Added")  # in the order of CHANGELOG.md
# What Markdown reads as a heading of level 2 or 3: its level and its text.
HEADING = re.compile(r" {0,3}(#{2,3})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*")
# What can hide such a line or make a heading without #: a code block, HTML, and a line that underlines the one above.
BLOCK = re.compile(r"[ \t]*(?:[-*+>][ \t]+)*(?:```|~~~|<(?=[a-zA-Z/!?])(?!https?:)|(?:=+|-+)[ \t]*$)")
NO_BLOCK = "code blocks, HTML and underlined headings are not possible here, but `code` is"
CODE = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\n\s*(?:\n|[-*+] )).)*?(?<!`)\1(?!`)", re.S)  # within one point of a list
# The target of a link: in angle brackets, where it can hold spaces, or without them.
LINK = re.compile(r"\]\(\s*(?:<((?:\\.|[^<>\\\n])*)>|([^\s)]*))")
# The same for a line [name]: target, which is only a link when nothing but a title follows.
NAMED_LINK = re.compile(
    r"""^[ \t]*(?:[-*+>][ \t]+)*\[(?:\\.|[^\]\\])+\]:\s*(?:<((?:\\.|[^<>\\\n])*)>|(\S+))(?=[ \t]+["'(]|[ \t]*$)""", re.M
)
Entry = Tuple[Path, str, List[str]]  # the file, its section and the lines below it


def read(root: Path) -> Tuple[List[Entry], List[str]]:
    """The entries by file name, and what is wrong with them."""
    found, wrong = [], []
    for path in sorted((root / "changelog.d").iterdir(), key=lambda path: path.name):
        name = f"changelog.d/{path.name}"
        if path.name == "README.md":
            continue
        if path.suffix != ".md" or not path.is_file():
            wrong.append(f"{name}: only files that end in .md belong here")
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")  # some editors on Windows put a mark in front
        except UnicodeDecodeError:
            wrong.append(f"{name}: is not UTF-8")
            continue
        section, *lines = text.rstrip().split("\n")
        if section not in SECTIONS:
            wrong.append(f"{name}: the first line must be {', '.join(SECTIONS[:-1])} or {SECTIONS[-1]}, not {section[:40]!r}")
        if not lines or not lines[0].startswith("- "):
            wrong.append(f"{name}: the second line must start the entry with '- '")
        for i, line in enumerate(lines[1:], 3):
            if not line.startswith(("- ", "  ")):
                wrong.append(f"{name}, line {i}: must start with '- ' or two spaces")
            elif HEADING.fullmatch(line):
                wrong.append(f"{name}, line {i}: an entry cannot have a heading")
        wrong += [f"{name}, line {i}: {NO_BLOCK}" for i, line in enumerate(lines, 2) if BLOCK.match(line)]
        text = CODE.sub("", "\n".join(lines))
        if other := re.search(r"changelog\.d/+(?!README\.md)\w[^\s)>#]*", text):
            wrong.append(f"{name}: {other[0]} will lead nowhere, because the entries are deleted at the release")
        for found_link in (*LINK.finditer(text), *NAMED_LINK.finditer(text)):
            link = (found_link[1] or found_link[2] or "").split("#")[0]
            if not _exists(root, link):
                wrong.append(f"{name}: the link {link} leads nowhere. Links start at the root of the repository, like docs/CLI.md")
        found.append((path, section, lines))
    return found, wrong


def _exists(root: Path, link: str) -> bool:
    """Whether a link leads somewhere. People read an entry in CHANGELOG.md, so its links start at the root of the repository."""
    place = posixpath.normpath(link.split("?")[0])
    if place.startswith("changelog.d/") and place != "changelog.d/README.md":
        return False  # the release deletes it
    return bool(re.match(r"[a-z][a-z0-9+.-]*:", link, re.I)) or (not place.startswith(("../", "/")) and (root / place).exists())


def headings(changelog: str) -> List[str]:
    """What is wrong with the headings that ``merge`` looks for. It only knows their exact form, so no other may be there."""
    wrong, seen, unreleased = [], set(), False
    forms = {"unreleased": "## Unreleased", **{name.lower(): f"### {name}" for name in SECTIONS}}
    for i, line in enumerate(changelog.split("\n"), 1):
        if BLOCK.match(line):
            wrong.append(f"CHANGELOG.md, line {i}: {NO_BLOCK}")
        if not (found := HEADING.fullmatch(line)):
            continue
        level, text = found[1], found[2] or ""
        form = forms.get(text.lower(), f"{level} {text}")
        if form.startswith("## "):
            unreleased = form == "## Unreleased"
        if line != form:
            wrong.append(f"CHANGELOG.md, line {i}: write {form!r}, not {line!r}")
            continue
        if line == "## Unreleased" or (unreleased and line.startswith("### ")):
            if line in seen:
                wrong.append(f"CHANGELOG.md, line {i}: {line!r} is there twice")
            seen.add(line)
    return wrong


def merge(changelog: str, entries: List[Entry]) -> str:
    """The changelog with the entries at the end of their sections. A section that is missing is made. No other line changes."""
    lines = changelog.split("\n")
    if "## Unreleased" not in lines:
        at = next((i for i, line in enumerate(lines) if line.startswith("## ")), len(lines))
        lines[at:at] = ["## Unreleased", ""]
    start = lines.index("## Unreleased") + 1
    for _, section, new in entries:
        end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
        if f"### {section}" not in lines[start:end]:
            later = [f"### {name}" for name in SECTIONS[SECTIONS.index(section) + 1 :]]
            at = next((i for i in range(start, end) if lines[i] in later), end)
            lines[at:at] = [f"### {section}", ""]
        at = lines.index(f"### {section}", start) + 1
        at = next((i for i in range(at, len(lines)) if lines[i].startswith(("## ", "### "))), len(lines))
        while not lines[at - 1]:
            at -= 1
        lines[at:at] = new
    return "\n".join(lines)


def main(root: Path, check: bool) -> int:
    target = root / "CHANGELOG.md"
    text = target.read_text(encoding="utf-8")
    entries, wrong = read(root)
    wrong += headings(text)
    # Such as after a run that was cut off before it had deleted every file.
    unreleased = text.partition("\n## Unreleased\n")[2].partition("\n## ")[0]
    for path, _, lines in entries:
        entry = re.escape("\n".join(lines))
        if lines and re.search(rf"^{entry}$(?!\n  )", unreleased, re.M):  # not only the start of a longer one
            wrong.append(f"changelog.d/{path.name}: is in CHANGELOG.md already, so delete this file")
    if wrong:
        print("\n".join(wrong), file=sys.stderr)
        return 1
    if check or not entries:
        print(f"changelog.d: no mistakes (entries: {len(entries)})")
        return 0
    text = merge(text, entries)  # before the file is opened, which empties it
    with open(target, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    for path, _, _ in entries:
        path.unlink()
    print(f"CHANGELOG.md: done (entries: {len(entries)}), and their files are deleted")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    sys.exit(main(Path(__file__).resolve().parent.parent, check="--check" in sys.argv))
