# Bottleneck study: scripts, summaries and visualization

This folder is a filtered copy of the results root `experiments/bottleneck_20261123T011513Z` (which is gitignored).
`README.md` here is that root's README; its paths are relative to this folder.

Included: analysis and experiment scripts, job scripts, the per-step code patches, per-run `config.json` /
`summary.json` files, the aggregate tables behind the pages (`all_requests.csv`, `timeline_*.csv`, `figures.json`),
the page builders and pages.

Not included (too large for git; on the instance and on one laptop): raw per-request files (`*.jsonl`), per-copy
timelines and recorded routing (`*.npz`), and all `*.log` files (ignored by the repository's `.gitignore`).

Visualization: open `step35_loaded_page/standalone/index.html` in a browser (it loads d3 from cdnjs, so it needs
network access), or look at `step35_loaded_page/standalone/page.png`. It is a local render of the baseline page
"Original runtime: MLP head against no head"; rebuild it with `step35_loaded_page/render_check.py OUT_DIR`.

Runtime code: the prototype changes to `residency/` on this branch are the cumulative state of the study
(`instance_backup_20261126/worktree_patches/cs2430-bottleneck7.patch`). Every new behaviour is behind a flag that is
off by default; the "original runtime" results were measured with all of them off.

Scripts that talk to the instance read its address from `VPR_HOST`.
