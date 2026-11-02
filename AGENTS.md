# AGENTS.md — CS2430 Research Project

## Project

This repository contains a Harvard CS2430 research project investigating whether EAGLE-3 speculative draft representations can predict target-model MoE expert activations and improve GPU expert residency decisions.

- Target: Qwen3-30B-A3B
- Draft: EAGLE-3
- Framework: vLLM 0.32.0
- Environment: AWS EC2, NVIDIA L40S (48 GB)
- Python environment: `.venv`
- Model weights: `models/`
- Experimental outputs: `experiments/`

Read the relevant code and documentation before making assumptions about the implementation.

## Working Guidelines

- Inspect the repository and `git status` before modifying files.
- Prefer minimal, targeted changes over unnecessary rewrites.
- Follow existing code conventions and preserve compatibility with the current environment.
- Work autonomously on routine coding tasks without asking for approval at every step.
- Run lightweight tests after changes and report their results.
- Never fabricate experimental results or claim tests passed without running them.
- Explain important design decisions and methodological tradeoffs.

## Research Requirements

- Prioritize reproducibility: deterministic seeds, documented configurations, and traceable datasets.
- Prevent train/validation/test leakage, including related prompt families.
- Preserve prompt IDs and correct alignment between draft traces and target routing.
- Make data collection resumable and avoid overwriting existing experiment outputs.
- Compare predictors and cache policies under equivalent memory budgets.
- Distinguish offline prediction metrics from actual inference latency and throughput.
- Do not change experimental methodology silently.

## GPU and AWS Cost Safety

**Never launch expensive GPU workloads without explicit user approval.**

This includes vLLM inference, model loading, training, benchmarking, and large data collection runs.

Before proposing an experiment, explain its purpose, estimated runtime/cost, and expected outputs.

Lightweight CPU-only checks, code inspection, editing, and unit tests are permitted.

Do not download large model weights or modify installed vLLM instrumentation without approval.

## Git and Data Safety

- Never delete model weights, raw traces, or experimental results without approval.
- Never overwrite unrelated uncommitted changes.
- Do not commit credentials, model weights, or large generated datasets.
- Do not push, force-push, or rewrite Git history without approval.
- Keep generated experimental outputs out of version control unless requested.

## Task Completion

After each substantial task, briefly report:
1. What changed and why.
2. Which tests were run and their results.
3. Any remaining issues or recommended next steps.
