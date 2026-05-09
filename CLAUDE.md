# Operating notes for this project

Read this every session. Sticks across `/clear`.

## Cost discipline (mandatory)
- `/clear` at phase boundaries; PLAN.md holds durable state
- Sonnet 4.6 default; Opus only for architectural turns
- Delegate self-contained tasks to subagents (Agent tool)
- Bound tool output: `| tail -10`, `head_limit=`, Read `offset+limit`
- One Write beats many Edits when rewriting >50% of a file
- Never re-read files just written
- Brief PLAN.md appends: date, what, why
- Watch meter; input >200k = compact/clear immediately

## Architecture invariants (do not violate)
- Capital risk cap: 20% of liquid net worth (user-set hard limit)
- Quarter-Kelly sizing
- Strict validation in every data module: raises typed error on any anomaly
- Atomic writes: `.tmp` → `os.replace`
- Idempotent: re-running a fetch adds zero rows
- No paid data purchase until free pullers proven and a specific gap identified
- Linux-portable code; no Windows-only paths
- Dukascopy volume features are FORBIDDEN (audit: -0.0063 correlation with COMEX)

## Reference
- PLAN.md = full plan + decision log + audit results
- `tests/` = unit + smoke tests; run before declaring task complete
- `data/raw/` = canonical raw data; never written by feature/model code
- `data/processed/` = derived; safe to regenerate
