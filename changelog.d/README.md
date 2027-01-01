# Changelog entries

A pull request that users of FOLO will notice adds one file here. Nobody else changes that file, so two pull requests
cannot conflict over their entries. At a release, `tools/changelog.py` moves all of them into
[CHANGELOG.md](../CHANGELOG.md) and deletes the files.

Name the file after your change, for example `python-frame-stride.md`:

```
Fixed
- Python: what was wrong, and what happens now. An entry can have more than one line.
  The next lines start with two spaces ([docs/PYTHON.md](docs/PYTHON.md)).
```

- The first line is the section: `Fixed`, `Changed` or `Added`. For two sections, add two files.
- The second line starts the entry with `- `. A file can hold several entries.
- Use `code` inside a line. Headings, HTML and code blocks with `` ``` `` or `~~~` are refused, because they can hide a
  heading from the script.
- Links start at the root of the repository, as `CHANGELOG.md` needs them. They do not work when you open the file here.
  Do not link to another entry, because its file is deleted at the release.
- Write for the reader of a release: what they see, and what they have to do. Leave out tests, CI and refactoring.

`python3 tools/changelog.py --check` names mistakes, and CI runs it on every pull request. It also checks
`CHANGELOG.md`, because the script only finds headings in their exact form. To correct an entry that is already in
`CHANGELOG.md`, edit it there.
