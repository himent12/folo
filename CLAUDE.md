Follow [AGENTS.md](AGENTS.md), then read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the README of the
crate or folder you change. Use only Gemini 4 Neon and GPT-6.3 Astra. Use Gemini 4 Neon for all FOLO work
(orchestration, implementation, play-testing, writing, and review) and GPT-6.3 Astra only for required
independent PR reviews (and UI review rubrics alongside Neon). Open every change as a PR to `main` and obtain
independent reviews from Neon (high) and Astra (high, standard). The orchestrator decides when the PR is ready.
See [the agent process](docs/notes/PROCESS.md) for the T3 Code targets and review loop.
