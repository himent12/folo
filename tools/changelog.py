"""Moves the entries of changelog.d/ into CHANGELOG.md. changelog.d/README.md says how to write one.

python3 tools/changelog.py --check    names every entry with a mistake and changes nothing
python3 tools/changelog.py            for a release: puts each entry at the end of its section under Unreleased and
                                      deletes its file
"""
import re
import sys
from pathlib import Path
from typing import List, Tuple

SECTIONS = ("Fixed", "Changed", "Added")  # in the order of CHANGELOG.md
Entry = Tuple[Path, str, List[str]]  # the file, its section and the lines below it


def read(root: Path) -> Tuple[List[Entry], List[str]]:
    """The entries by file name, and what is wrong with them."""
    found, wrong = [], []
    for path in sorted((root / "changelog.d").iterdir(), key=lambda path: path.name):
        if path.name == "README.md":
            continue
        if path.suffix != ".md" or not path.is_file():
            wrong.append(f"{path.name}: only files that end in .md belong here")
            continue
        section, *lines = path.read_text(encoding="utf-8").rstrip().split("\n")
        if section not in SECTIONS:
            wrong.append(f"{path.name}: the first line must be {', '.join(SECTIONS[:-1])} or {SECTIONS[-1]}, not {section[:40]!r}")
        if not lines or not lines[0].startswith("- "):
            wrong.append(f"{path.name}: the second line must start the entry with '- '")
        wrong += [f"{path.name}, line {i}: must start with '- ' or two spaces" for i, line in enumerate(lines[1:], 3) if not line.startswith(("- ", "  "))]
        # An entry is read in CHANGELOG.md, so its links start at the root of the repository.
        for link in re.findall(r"\]\(([^)#\s]+)", "\n".join(lines)):
            if "://" not in link and (link.startswith(("../", "/")) or not (root / link).exists()):
                wrong.append(f"{path.name}: the link {link} leads nowhere. Links start at the root of the repository, like docs/CLI.md")
        found.append((path, section, lines))
    return found, wrong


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
    entries, wrong = read(root)
    if wrong:
        print("\n".join(f"changelog.d/{text}" for text in wrong), file=sys.stderr)
        return 1
    if check or not entries:
        print(f"changelog.d: no mistakes (entries: {len(entries)})")
        return 0
    target = root / "CHANGELOG.md"
    text = merge(target.read_text(encoding="utf-8"), entries)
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
