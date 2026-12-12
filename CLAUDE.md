Follow [AGENTS.md](AGENTS.md), then read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the README of the
crate or folder you change. Prefer GPT-6.3 Astra over Gemini 4 Neon for every task except extreme performance
optimization, where Neon is preferred. Open every change as a PR to `main` and keep the two independent reviews
by GPT-6.2 Sol (high, fast) and Gemini 4 Neon (high). The orchestrator decides when the PR is ready. See [the agent process](docs/notes/PROCESS.md) for the T3
Code targets and review loop.
