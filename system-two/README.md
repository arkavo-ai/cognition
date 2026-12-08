# system-two

Local System Two escalation (`E2B-S2` and stronger Apache-2.0 local comparison arms such as `Gemma 4 12B`) receiving text-rendered structured state from System One via `evaluation/decision_eval/render.py` with JSON-schema constrained decoding.

- [`escalate_eval.py`](escalate_eval.py): measures System One escalation AUROC/AUPRC on ambiguity, ≥ 95%-recall escalation rate vs the ≤ 1.3× base-rate cap, selective accuracy vs coverage, and real local System Two escalation benefit on unanimous items escalated by System One.
