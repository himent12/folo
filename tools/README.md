# tools: CI and development helpers

Small scripts that CI runs and that contributors run by hand. [docs/CI.md](../docs/CI.md) lists what each workflow
runs; [CONTRIBUTING.md](../CONTRIBUTING.md) says which checks a pull request must pass. FOLO Desktop has its own
helpers in `apps/desktop/tools/`.

| file | what it does | who runs it |
|---|---|---|
| [`file-size.sh`](file-size.sh) | fails when a tracked source file (`.rs`, `.ts`, `.py`, `.wgsl`, `.sh`, ...; not `apps/studio/framework/vendor`) has 1000 lines or more, and lists those files | `site.yml`, step "file sizes", on every pull request; AGENTS.md and CONTRIBUTING.md ask for it before a PR |
| [`file-size-test.sh`](file-size-test.sh) | checks line counts, tracked edits, excluded files and recovery from a failed ripgrep scan | by hand when changing the source-size check |
| [`changelog.py`](changelog.py) | `--check` names mistakes in the entries of [`changelog.d/`](../changelog.d/README.md); without it, moves them into `CHANGELOG.md` | `site.yml`, step "changelog entries" (`--check`), on every pull request; by hand for a release ([docs/RELEASE.md](../docs/RELEASE.md#cutting-a-release)) |
| [`changelog-test.py`](changelog-test.py) | the cases of `changelog.py`: order, missing headings, each mistake | `site.yml`, the same step |
| [`test-tmp.sh`](test-tmp.sh) | runs a test command with `FOLO_TEST_TMP`, `TMPDIR`, `TMP` and `TEMP` pointed at one fresh folder, then fails if the run left a `folo-*` entry there | `ci.yml`, job `rust`, steps "test engine" and "test apps"; `desktop.yml`, the "test" steps of both jobs ([docs/CI.md, Test temp dirs](../docs/CI.md#test-temp-dirs)) |
| [`ci-retry.sh`](ci-retry.sh) | runs a command up to `ATTEMPTS` times (default 1), retrying only when the process crashed: it died of SIGILL, SIGTRAP, SIGBUS or SIGSEGV, or a whole line of its output is cargo's Windows crash line (access violation, illegal instruction, stack-buffer overrun), npm's `npm error signal SIG...` or V8's `# Fatal error in` banner; never when the output also shows a failing test, a compile or type error or a QA problem | `ci.yml` (clippy, test engine, test apps), `desktop.yml` (job `desktop`), `web.yml` (check, test, qa), `release.yml` (the "build" steps of `cli` and `desktop`); `ATTEMPTS` is 2 only on self-hosted runners ([docs/CI.md, Unstable self-hosted Windows host](../docs/CI.md#unstable-self-hosted-windows-host)) |
| [`ci-retry-test.sh`](ci-retry-test.sh) | the cases of `ci-retry.sh`: crashes retried once, failing commands that print crash words never | `web.yml`, job `check`, step "ci-retry cases" |
| [`charts/`](charts/README.md) | draws docs figures, checks the README detector table against `charts/data.json` and the matched timing records, and [exports leaderboard charts](charts/README.md#export-your-own-leaderboard) from Studio or CLI results | `site.yml`, step "charts" (`--check`); by hand after changing a number |
| [`bench-ab.ps1`](bench-ab.ps1) | Windows: runs benchmark binaries alternately, round by round, at a process priority and CPU affinity, and reports the CPU time the rest of the machine used during each run and the run's peak working set | by hand, for the CPU sections of the hill-climbs in [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) ([docs/notes/hill/cpu.md](../docs/notes/hill/cpu.md) has the protocol) |
| [`boat.py`](boat.py) | a client for boat.dev CPU sandboxes, as a Python module and a small CLI (`ls`, `run`, `stop`, `rm`) | by hand, by the maintainers ([docs/notes/BOAT.md](../docs/notes/BOAT.md)) |

## Run them by hand

From the repository root, in bash (Git Bash on Windows):

```sh
bash tools/file-size.sh                      # the check CI runs
bash tools/file-size.sh 800                  # the same with another limit, to see what is getting close
bash tools/file-size-test.sh                 # source-size regression cases
python3 tools/changelog.py --check           # the entries in changelog.d/
python3 tools/changelog-test.py              # the cases of changelog.py
bash tools/test-tmp.sh cargo test --workspace
TEST_TMP=/path/to/scratch bash tools/test-tmp.sh cargo test -p folo-cli   # the fresh folder under TEST_TMP
ATTEMPTS=2 bash tools/ci-retry.sh cargo test --workspace
bash tools/ci-retry-test.sh                  # the retry cases
node tools/charts/render.mjs                 # see charts/README.md
```

`file-size.sh` checks the working copies of tracked sources, including unstaged edits. On Windows, Git Bash
uses ripgrep (`rg`) when available to speed up the scan. If ripgrep is missing or fails, the script runs the
full check with `grep`. A file deleted locally is skipped. If the retry fails to read a source file, the
check fails. No additional installation is required.

`test-tmp.sh` creates its folder under `$TEST_TMP`, else `$RUNNER_TEMP`, else `$TMPDIR`, else `/tmp`, and removes it
when nothing was left behind.

`bench-ab.ps1` takes `-Runs "label=path;label=path"`, `-Rounds` (3), `-Threads` (`RAYON_NUM_THREADS`, 0 = unset),
`-Affinity` (a hex mask), `-Priority` (`High`), `-Env "NAME=value;..."` and `-ExeArgs` (`--bench`). `boat.py` needs `requests` and reads its key from `~/.folo/boat.key` (outside the repository)
when it is imported.

[Back to the repository README](../README.md)
