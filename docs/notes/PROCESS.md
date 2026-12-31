# Agent process: orchestrate → implement → play-test & review → write → merge

How the maintainers' agents collaborate on FOLO. It is specific to their setup (T3 Code orchestration tools, a Windows
machine with build output on `D:`, and the four subagent roles below); an external contributor needs only
[AGENTS.md](../../AGENTS.md) and [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Subagent roster

Call `orchestrator_capabilities` once per parent thread before the first `delegate_task`.

**Use only Gemini 4 Neon, GPT-6.3 Astra, and Claude Opus 5.6 (via Claude Code).** Use **Gemini 4 Neon** by default for
everything: orchestration, planning, research, architecture, engine and UI implementation, debugging, testing, app
play-testing, writing, and the required independent Neon PR review. **Claude Opus 5.6** (via Claude Code) is also
allowed for implementation and additional independent PR review. Use **GPT-6.3 Astra** only for required independent PR
reviews (and UI review rubrics alongside Neon). Keep both required independent PR reviews (Neon and Astra) on every PR
regardless of who implements the change; an independent Opus review is additional and does not replace either required
review.

| Model | Assignment | T3 Code `delegate_task` target |
|---|---|---|
| Gemini 4 Neon | Default for all work (orchestration, implementation, play-testing, writing) and required independent PR review | `{ providerInstanceId: "antigravity", model: "gemini-4-neon", options: { thought_level: "high" } }` |
| Claude Opus 5.6 | Allowed for implementation and additional independent PR review (via Claude Code; never self-review) | Via Claude Code (check `orchestrator_capabilities` if delegating in T3 Code) |
| GPT-6.3 Astra | Required independent PR review only (and UI review rubrics alongside Neon) | `{ providerInstanceId: "codex", model: "gpt-6.3-astra", options: { reasoningEffort: "high", serviceTier: "default" } }` |

For complex orchestration, architecture, or kernel work, use Neon with `thought_level: "xhigh"`.

## 1. Main orchestrator

- Plans the wave, breaks work into focused, independent PRs against `main`, and dispatches subagents with disjoint
  worktrees (`isolation: "worktree"` for independent work).
- Assigns work using the roster above. The implementer verifies any work it delegates.
- Dispatches fresh independent Neon and Astra reviewers on every PR, plus a separate Neon play-tester
  for app changes (Studio, Desktop, CLI, MCP).
- Makes the final merge-readiness decision after both reviews, checks the evidence for material findings and
  requires green CI. When authorized, squash-merges the PR and updates `docs/ROADMAP.md`.

## 2. Main code implementer & doer

1. Work in your own git worktree. Create the branch for your task (`git switch -c <area>/<topic>`) if you are not on
   it yet.
2. `export CARGO_TARGET_DIR=D:/folo-build/<branch-with-dashes>` and `export FOLO_TEST_TMP=D:/folo-build/test-tmp` for
   every cargo command (see [AGENTS.md](../../AGENTS.md)).
3. Implement with tests. Before pushing, verify every relevant check is green:
   - Rust workspace: `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`
   - File sizes: `bash tools/file-size.sh`
   - Studio (`apps/studio/`): `npm run check && npm test`
   - Desktop (`apps/desktop/`): `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
     `cargo test --workspace`
   - Docs / Markdown: `(cd site && npm run check && npm run build)`
4. **Always open a PR to `main`:** commit (`area: summary`, with your harness co-author trailer), `git push -u origin
   HEAD`, then open a PR against `main` (`pull_request_create` or `gh pr create --base main --title "area: summary"
   --body-file <file>`). The body states what changed, why, how it was tested, benchmark numbers if hot paths changed,
   and any follow-ups.
5. **Independent code review and play-testing**
   - In every review round, launch the **two required fresh, independent read-only reviewers** against the PR diff (`origin/main..HEAD`):
     1. **Gemini 4 Neon (`high`)** via a fresh `delegate_task`:
        `target = { providerInstanceId: "antigravity", model: "gemini-4-neon", options: { thought_level: "high" } }`
        Never let the implementing agent grade its own PR.
     2. **GPT-6.3 Astra (`high`, standard)** via `delegate_task`:
        `target = { providerInstanceId: "codex", model: "gpt-6.3-astra", options: { reasoningEffort: "high", serviceTier: "default" } }`
   - An independent read-only **Claude Opus 5.6** review via Claude Code may also be added (never by the implementing
     agent), in addition to — never instead of — the required Neon and Astra reviews.
   - Pass `role: "review"`, `isolation: "shared"`, the PR number and URL, the absolute path of your checkout, and the
     branch.
   - Ask both reviewers to inspect the diff against `origin/main` for correctness bugs, soundness (`unsafe`), numerical
     errors, missing tests, API problems, and performance traps without editing files, and to return findings as a
     numbered list with severity (`blocking` / `should-fix` / `nit`), `file:line`, failure scenario, and suggested fix
     — or state `NO BLOCKING FINDINGS` explicitly if there are none.
   - The orchestrator weighs each finding against the actual behavior. Fix real defects and run the smallest
     useful set of checks for the changes. Request another independent review if material risk remains.
     Leave optional improvements for later when they would expand the scope of the PR.
6. Post the final review summary as a PR comment (`pull_request_respond` or `gh pr comment`), noting which findings from
   Neon, Astra, and any additional Opus review were fixed or declined and why.
7. Do **not** merge unless your task says so. Finish with one line: `PR <full URL>, head <SHA>, checks and reviews <state>`.

## 3. PR reviewers & app play-testers

Used in two complementary ways, always as independent subagents that do not silently patch over bugs they find:

- **Dual PR code review (every PR to `main`):** Both **Gemini 4 Neon (`thought_level: "high"`)** and **GPT-6.3 Astra
  (`reasoningEffort: "high"`, `serviceTier: "default"`)** inspect diffs against `origin/main` read-only and report
  blocking, should-fix, and nit findings with exact `file:line` references and concrete failure scenarios. An
  independent **Claude Opus 5.6** (via Claude Code) review may be run as an additional review, never replacing Neon or
  Astra and never by the implementing agent. The orchestrator makes the final readiness call.
- **App play-testing:** Exercise FOLO Studio (`apps/studio/`), FOLO Desktop (`apps/desktop/`), `folo` CLI, and `folo mcp` like
  a real, demanding user — starting servers, running real and `--mock` flows, testing bad inputs, empty/error states,
  disconnects, keyboard navigation, and cross-app parity. Return concrete, reproducible findings (steps, observed vs
  expected, screenshots/logs, severity) for the implementer to fix with regression tests.
  - Use a fresh **Gemini 4 Neon** agent from the roster for both focused checks and multi-step user journeys.

## 4. Writer & creative writer

Use the Gemini 4 Neon target in the roster.

- Owns high-craft writing and creative writing across the repository: `README.md`, user guides (`docs/QUICKSTART.md`,
  `docs/AGENT_COOKBOOK.md`, etc.), `CONTRIBUTING.md`, `CHANGELOG.md`, release announcements, UI/empty-state microcopy,
  and architectural storytelling that makes FOLO clear and enjoyable to read.
- Verifies all technical facts against the code and benchmarks before writing (no invented numbers or features).
- Runs `(cd site && npm run check && npm run build)` and `bash tools/file-size.sh` before opening a docs PR so every
  link, anchor, image, and landing-page section stays valid.

## UI threads
For Studio (`apps/studio/`) and Desktop (`apps/desktop/`), use captures and play-testing to check the affected workflows.
Independent reviewers Gemini 4 Neon (high) and GPT-6.3 Astra (high, standard) score the same rubric from 1 to 10.
Aim for 9 or better on every line. Use the scores to prioritize concrete issues. The orchestrator decides when
the work is ready based on the evidence and the requested scope.
