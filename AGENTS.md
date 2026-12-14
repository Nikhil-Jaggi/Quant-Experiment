# QuantForge Agent Guidelines

## Git Workflow (Commit & Auto-Push)

- Before committing, verify `ruff check .` and `pytest -v` pass with zero errors.
- At the end of every session (including autonomous and wrapup sessions), commit all verified changes using concise conventional commit messages (e.g., `feat(...): ...`, `docs(...): ...`).
- After committing, **automatically push to `origin/main`** (`git push origin main`) so completed work and daily commits are published without waiting for manual confirmation.
- Never push failing tests, lint errors, or untracked temporary files.
