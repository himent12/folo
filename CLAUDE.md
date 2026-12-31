Follow [AGENTS.md](AGENTS.md), then read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the README of the
crate or folder you change. Use only Gemini 4 Neon, GPT-6.3 Astra, and Claude Opus 5.6 via Claude Code. Use
Gemini 4 Neon by default for all FOLO work. Claude Opus 5.6 via Claude Code may implement changes and provide an
additional independent review. Use GPT-6.3 Astra only for required independent PR reviews and UI review rubrics
alongside Neon. Open every change as a PR to `main` and never grade your own PR. Every PR still requires
independent reviews from Neon (high) and Astra (high, standard). The orchestrator decides when the PR is ready.
See [the agent process](docs/notes/PROCESS.md) for the T3 Code targets and review loop.
