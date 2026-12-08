# runtime

Deterministic authority boundary, §9.2 decision-record builder, draft formal specs, and end-to-end Friday demonstrations.

| Path | Purpose & Honest Status |
| --- | --- |
| [`policy_gate.py`](policy_gate.py) | Pure-Python deterministic policy gate enforcing §9.2–§9.4 outside the neural models (deadlines, effect types, signed purchase authorities, allowed flags, stale plies, keyword injection filters on mod/player text, integer basis-point records). Emits a 9-key boolean predicate dict (`torg` is **not** imported or executed yet) and exports `SMT-LIB 2 (QF_LIA)` constraint strings (Z3 checks the exported constraints, not the Python gate itself). |
| [`formal/PolicyGate.lean`](formal/PolicyGate.lean) | **Draft, uncompiled** Lean 4 specification of a separate simplified policy model (no Lean toolchain installed on this machine; does not verify `policy_gate.py`). |
| [`friday_demos.py`](friday_demos.py) | Three Friday demonstrations (Physical sensor attention, Virtual Game of Mods routine + escalation + blocked flag, Economic Arkavo commerce) exercising one shared `decision-request/0.1` → `decision-record/0.1` contract. |
