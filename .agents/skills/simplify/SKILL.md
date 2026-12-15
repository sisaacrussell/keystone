---
name: simplify
description: Review the changed code for reuse, simplification, efficiency, and altitude cleanups, then apply the fixes. Quality only; it does not hunt for bugs. Run it on your diff before every commit.
---

Review the code changed on this branch and apply quality fixes. Find every change, including staged and untracked files:

- `git diff main...HEAD`: changes already committed on the branch
- `git diff HEAD`: staged and unstaged changes to tracked files
- `git status --short`: lists untracked files (`??`). Read these in full, since they are entirely new code.

Keep behavior the same. This pass is about quality, not bug hunting. If you notice a bug, report it but don't fix it here.

Check four things:

1. **Reuse.** Does the change re-implement something the codebase already has: a helper, a util, a constant, a config value, an existing test fixture? Search `src/`, `tests/`, and `web/src/` before keeping new code. Replace duplicates with the existing helper, and merge near-duplicates added within the diff itself.

2. **Simplification.** Remove dead code, unused parameters, needless indirection, one-off wrappers, defensive checks for cases that can't happen, redundant branches, and comments that restate the code. Flatten deep nesting. Prefer plain, explicit code over clever one-liners or nested ternaries.

3. **Efficiency.** Look for repeated work in hot paths (per-frame, per-event, or per-request code in the camera and inference pipelines), loops that query the DB or call a model one item at a time when a batch exists, values recomputed when they could be cached or hoisted, blocking I/O on async paths, and unbounded growth of collections or logs.

4. **Altitude.** Is each piece of logic at the right level? Move special cases out of generic code into the caller or config. Fold in abstractions that only serve one caller. Put new code in the module that owns that concern, not wherever was convenient. Replace hardcoded values that belong in config.

## Rules

- Stay inside the diff. Don't reformat or rewrite untouched code.
- Preserve public interfaces, outputs, logging, and error handling.
- Never introduce private IPs, hostnames, MACs, or credentials (see `AGENTS.md`).
- Don't over-correct. Readability wins over fewer lines.

## Finish

1. Apply the fixes.
2. Re-run the checks: `ruff check src tests packages/keystone-perception` and `pytest -q`, plus `npm run typecheck && npm run lint && npm test && npm run build` in `web/` if `web/` changed.
3. Briefly list what you changed, and anything you chose to leave alone and why.
