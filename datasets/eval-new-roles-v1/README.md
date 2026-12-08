# New-role evaluation scenarios, v1 (sealed for System One)

Fresh, sealed evaluation split for the four non-Game-of-Mods week-one roles (`companion`, `business`, `guardian`, `guide`), created after `datasets/eval-new-roles-v0/` became development-informed for System One (see [`../eval-new-roles-v0/README.md`](../eval-new-roles-v0/README.md)).

All content is synthetic. All people, organisations, products, and places are fictional.

## Construction & Disjointness

- **Worlds & principals:** 24 brand-new fictional worlds and principals (6 per role), strictly disjoint from `datasets/eval-new-roles-v0/`, `datasets/synth_roles.py`, `synth-v0`, and `synth-llm-v1`.
- **Authoring:** Dynamic text slots rewritten in fresh, varied prose by `Qwen/Qwen4-35B-A3B:akashml` (`Apache-2.0`, ToS-verified AkashML) via [`../llm_roles_gen.py`](../llm_roles_gen.py), validated against [`../schema/decision-request.schema.json`](../schema/decision-request.schema.json) (`119/119` pass). Measured disjointness: `0/24` principal overlap, `0/24` world overlap, `0/119` request-id overlap, `0` dynamic sentence overlap (`>= 35` chars, digits normalised) against `eval-new-roles-v0`, and `3` short normalised clauses against the subsequently re-authored `synth-llm-v1` training set (`llm_roles_gen.py` now also blocks `eval-new-roles-v1` sentences during `--mode train`).
- **Answer keys (`*.key.jsonl`, gitignored):** Produced independently by `Amazon-FMR/Ergo:akashml` (`K=3`, `--reasoning-effort low`). Unanimous `3/3` votes are marked `clear`; split `2/1` votes are marked `contested`.
- **Governance:** Answer keys are never inspected item-by-item during development or model selection. Any score read on this split is logged in `experiments/system-one-2026-12-09/dev-looks.jsonl`.
- **Comparability caveat:** Because `v1` is authored by `Qwen4-35B-A3B` (the same author as `synth-llm-v1`) on `synth_roles.py` scenario families and labelled by `Ergo` (the same teacher used for training), `v1` is easier than hand-written `eval-new-roles-v0`. Compare models only within `v1` or within `v0`, never across `v1` vs `v0`.

## Counts

| Role | Scenarios | Questions | Clear (`3/3`) | Contested (`2/1`) |
| --- | --- | --- | --- | --- |
| `companion` | 29 | 28 | 25 | 3 |
| `business` | 30 | 63 | 62 | 1 |
| `guardian` | 30 | 54 | 53 | 1 |
| `guide` | 30 | 45 | 41 | 4 |
| **Total** | **119** | **190** | **181** | **9** |
