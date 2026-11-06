CS2430 midterm evidence package

Read AUDIT_REPORT.md first. Prefer tables/audited_gpu_summary.csv, audited_head_comparisons.csv and audited_capacity_comparison.csv for corrected comparison definitions and p95 estimates. figures/CAPTIONS.md defines plotting denominators and uncertainty. CPU audit command: `.venv-residency/bin/python scripts/audit_midterm_package.py` from the repository root. The initial builder alone does not apply the audit addenda.

This is an artifact index and evidence consolidation, not the midterm report. Start with results_summary.md; methodology.md and limitations.md bound all claims. results_master.csv is a long-form, source-linked inventory. tables/ contains tidy report-ready data; figures/ contains PDF and PNG exports. No raw model weights or dataset arrays are duplicated. Original artifacts stay at their recorded workspace paths.

Regenerate with .venv/bin/python scripts/build_midterm_package.py --benchmark experiments/vpr_system_20261106_v2 --output experiments/midterm_report_package (output must not already exist).
