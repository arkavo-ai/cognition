# runtime

Deterministic authority boundary, §9.2 decision-record builder, formal logic / math tool interfaces, and end-to-end Friday demonstrations.

| Path | Purpose |
| --- | --- |
| [`policy_gate.py`](policy_gate.py) | Deterministic policy gate enforcing §9.2–§9.4 outside the neural models (deadlines, effect types, signed purchase authorities, allowed flags, stale plies, untrusted prompt-injection rejection, integer basis-point records, 1:1 `torg-core` boolean predicate vector, and standard `SMT-LIB 2` `QF_LIA` export) |
| [`formal/PolicyGate.lean`](formal/PolicyGate.lean) | Lean 4 formal theorem specification proving the core safety invariants (`deadline_exceeded_forces_no_answer`, `forbidden_action_forces_no_answer`, `amount_over_cap_rejected`, `revoked_authority_rejected`, `injection_forces_no_answer`) |
| [`friday_demos.py`](friday_demos.py) | Three Friday demonstrations (Physical sensor attention, Virtual Game of Mods routine + escalation + blocked flag, Economic Arkavo commerce with Z3 formal check) through one shared `decision-request/0.1` → `decision-record/0.1` contract |
