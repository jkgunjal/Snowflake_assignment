# AI Usage Summary

## Models Used
- **Google Gemini (High reasoning model via Antigravity CLI)** — used for all phases of this assignment: specification reading, pure-Python MiniVM reference VM (`minivm_ref.py`), evaluator (`evaluate`), SSA optimizer (`opt_engine.py`, `optimize`), debugging/validation, and documentation (`PLAN.md`, `AI_USAGE.md`).

## Approximate Token Counts & Estimated Spend
*(Estimates derived from the raw session transcript size, file reads, and turn count across the session; exact provider billing telemetry is not exposed inside the CLI.)*

- **Session Turns**: ~26 agent turns (plus tool outputs and background command logs)
- **Raw Transcript Size**: `transcript.jsonl` (~391 KB) / `transcript_full.jsonl` (~757 KB)
- **Estimated Input / Context Tokens**: ~400,000 – 550,000 tokens total across turns (predominantly cached prefix/context reads)
- **Estimated Output + Reasoning Tokens**: ~45,000 – 70,000 tokens
- **Estimated Total Spend**: ~$1.50 – $3.50 USD equivalent (depending on prompt cache hit rate and API/subscription pricing tier)

## Notes on Workflow
- All work was committed incrementally to `git` (`minivm_ref.py` -> `evaluate` -> `opt_engine.py`/`optimize` -> `O(N)` CSE/LF fixes -> docs & raw logs).
- Raw, unedited session logs from the Antigravity CLI session directory are archived in the repository under `session_logs/`.
