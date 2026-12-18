# Keystone Agent Guide

Operational and development rules for working in this repository.

## Development workflow

- **Work on branches/PRs targeting `main`.** Do not commit unreviewed work directly to production.
- **Simplify before committing:** after writing code and before every commit, run the `simplify` skill (`.agents/skills/simplify/SKILL.md`, which Claude Code also loads as `/simplify`) on your changes. It covers reuse, simplification, efficiency, and altitude. Then run the checks below.
- **Run local checks before pushing:**
  - Python: `ruff check src tests packages/keystone-perception` and `pytest -q`
  - Dashboard (`web/`): whenever files under `web/` change, run `npm run typecheck && npm run lint && npm test && npm run build` inside `web/` and commit the updated `src/keystone/ui/index.html` bundle.
- **Keep `packages/keystone-perception/` free of Protect code:** it is a standalone Apache-2.0 package (`keystone_perception`) for single-event perception. UniFi Protect protocol code (UCP4, pgvector, AI Port) and face recognition (InsightFace) stay in `src/keystone/`. The perception server's YOLOX and int8 CLIP loaders live in this package behind the `[onnx]` extra (`keystone_perception.local_models`); other model downloads stay in `src/keystone/`. Its core must import without `onnxruntime` (the `perception-core` CI job checks this). `src/keystone/{taxonomy,text_utils,color,wildlife,vlm}.py` are compatibility shims; new code imports from `keystone_perception`.
- **Keep `ram_tags.txt` mappings valid:** every tag emitted into Protect `ramTags` or `keyTags` must exist verbatim in `src/keystone/data/ram_tags.txt` (enforced by `tests/test_search.py`).
- **Keep this repo open-source-safe:** never commit private LAN/VLAN IPs, hostnames, MAC addresses, credentials, keys, tokens, or personal environment details into tracked files. Use RFC 5737 documentation IPs (`192.0.2.x`) in examples.

## Documentation

- **User docs live in `docs/content/docs/`** and publish to https://keystone.armstr.ng/docs/ (Fumadocs, built as a static export and served by the `keystone-docs` Cloudflare Worker in `docs/worker/`). When a change affects installs, configuration, CLI flags, defaults or anything users see, update the matching page in the same pull request. The README is a short landing page that links to the docs; don't grow it back into a manual.
- **Check docs changes:** whenever files under `docs/` change, run `npm ci && npm run check` inside `docs/` (typecheck, build and a link check that fails on broken pages or anchors). Use `npm run dev` to preview at http://localhost:3000/docs/.
- **Deploys go through `main`:** the Docs workflow deploys the site when a pull request that touches `docs/` merges. The Worker's cron job then updates the Ask AI search index, so never upload to it by hand.

## Releasing

- **Prepare releases with `scripts/release.py X.Y.Z`** on a branch from `origin/main`. `APP_VERSION` in `src/keystone/brand.py` is the only copy of the version that `pyproject.toml` and the workflows read; the script also writes the copies that must be committed (the installer tags on the docs site's Proxmox and Linux page, the Home Assistant app's `config.yaml` and `CHANGELOG.md`, and the dashboard test fixture), and tests fail when they drift. Don't edit version strings by hand.
- **Write the release notes in the new `CHANGELOG.md` section** (or pass `--notes FILE`). CI fails until the section is filled in.
- **Merging the `Release X.Y.Z` pull request publishes the release.** After CI passes on `main`, the Release workflow tags the commit, publishes the GitHub release from `CHANGELOG.md`, and starts the Docker and Homebrew builds for the tag. Don't push release tags or create releases by hand.

## Deploying to production (mandatory)

Multiple workstations and agents may work on this repository concurrently. **Never push local working trees, tarballs, or `rsync` copies directly into a production host or edit `/opt/keystone` directly.**

Always deploy strictly through GitHub `origin/main`:

1. Merge your changes into `main` (rebasing/merging cleanly if `origin/main` moved) and wait for GitHub Actions CI (`lint-and-test` + `dashboard`) to pass.
2. Trigger the target host's locked deployer (`keystone-deploy`), which:
   - serializes concurrent deploys with `flock`,
   - pulls directly from `origin/main` using a read-only deploy key,
   - enforces monotonic fast-forward ordering (so a stale workstation can never overwrite a newer deploy),
   - extracts into an immutable release directory, syncs dependencies when `pyproject.toml` changes (preserving `onnxruntime-openvino`), swaps the `current` symlink atomically, restarts the service, and auto-rolls back if health checks fail.
3. For target-host SSH/container coordinates and rollback commands, consult your infrastructure guide (e.g. a sibling `homeserver/AGENTS.md` or a gitignored `AGENTS.local.md` if present).
