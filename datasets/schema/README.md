# Decision contract, draft 0.1

The shared interface between Arkavo apps and the cognition stack (plan §9).
An app sends a **decision request**: one observation, one or more questions, and a deadline. System One answers each
question with a **decision record**.

| File | Contents |
| --- | --- |
| [`common.schema.json`](common.schema.json) | Shared definitions: ids, digests, basis points, consumer, subject, clocks, rules, decision types |
| [`decision-request.schema.json`](decision-request.schema.json) | The request: deadline, observation (text slots, entities, witness set, embeddings, history, features) and questions |
| [`decision-record.schema.json`](decision-record.schema.json) | The record: model, full distribution, outcome, optional proposal, input digest |
| [`examples/`](examples/) | One worked request and record per consumer |
| [`validate.py`](validate.py) | Schema checks, cross-checks JSON Schema can't express, and cases that must be rejected |

Run the checks:

```sh
uv run --with 'jsonschema>=4.23,<5' python datasets/schema/validate.py
```

## Rules the schema enforces

- **No floating-point numbers anywhere.**
  - Probabilities are integer basis points (0–10000).
  - Money is integer minor units.
  - Positions are integer millimetres or axial hex coordinates.
  - Sensor embeddings travel by digest, never inline.

  This lets the record travel as market's deterministic CBOR and lets games replay exactly.
- **A model answers with an option id from the request**, never a free value. Choice lists options and Score lists
  ordered levels. Noul is an implicit yes/no.
- **Every text slot declares its provenance:** `authored`, `mod` (which must name the mod id, version and author),
  `player_speech`, `user_text`, `system` or `synthetic`. Mod and user text is untrusted.
- **Every request has a deadline and names its fallback.** The bound is any of `ms`, `ticks` or `compute_units`.
  Replayed game decisions use `compute_units`, because wall-clock time is not deterministic.
- **The decision type declares the effect.** `deny_or_flag_only`, `propose_to_authority` (which needs an
  `authority_ref`), `advisory_to_deterministic_code`, or `state_change_in_replayed_log` (which needs a `verification`
  mode). No effect grants authority *(proposed)*.
- **The record carries the full distribution**, summing to exactly 10000, plus the threshold, the outcome, and the
  fallback that ran when there was no answer. It carries a digest of the input, never the input.
- **`input_digest`** is the sha256 of the request's [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785) (JCS) canonical
  JSON, after removing the two non-deterministic envelope fields, `request_id` and `clock.wall_unix_s`. A host that
  recomputes a replayed decision then reproduces the digest. Use a JCS library: default encoders differ (Swift's
  `JSONEncoder` escapes `/`, for example). Integers stay within ±(2^53 − 1), and map keys are ASCII ids.

## Worked examples

| Example | Shows |
| --- | --- |
| `game-of-mods.should-speak` | Noul; entities in a millimetre frame; witness set; tick clock and decision counter; advisory to game code |
| `game-of-mods.trust-shift` | Score over E2B-S1's five `trust_shift` levels; history; an abstain below threshold that applies `same` |
| `creator.cohost-safety` | Choice under a 100 ms deadline; deny-or-flag only; escalation to System Two |
| `market.purchase-proposal` | A proposal that points to a signed purchase authority, with integer money |
| `roadfall.side-game-move` | Options from the engine's legal-move list; compute-unit deadline; rules tags; value head; expected ply |
| `roadfall.practice-reply` | A MORROW reply as a state change in a replayed log, excluded from credited runs (option C); mirrored hex frame; episode key |
| `sensor.attention` | Embeddings referenced by digest; prediction-error features |
| `viewer.playback-check` | A missed deadline: `no_answer` with the defined fallback |

The examples use fixture data only.

## Detector evidence

Where a model acts as a detector, market's existing evidence shape is derived from the record:

- `detector` comes from `model.id`, and `version` from `model.version`.
- `result` comes from `outcome.choice`.
- `confidenceBp` is the chosen option's `bp`.
- `checkedAt` comes from `clock.wall_unix_s`.

## Open items

- **Replayed opponent moves:** Roadfall's options for a model-chosen MORROW move are undecided (plan §9.2).
  `verification` covers each one:
  - `recomputed` is option A;
  - `recorded_enveloped` is option B;
  - `excluded_from_credited` is option C;
  - `host_issued` covers picks the host makes at ticket time (plan §9.3).
- **Replay envelope:** only `request_id` and wall time are excluded from the digest. Whether `session_id` or the
  consumer version also belong outside it depends on how Roadfall's host replays.
- **CBOR:** a deterministic CBOR profile for market is not written yet.
- **Plan §9.7 fields not yet in the schema:**
  - continuous actions (MCP's 4-d control);
  - multi-agent structure: simultaneous or sequential turns, and other agents' pending decisions;
  - a consequence signal in history, beyond the outcome text.
- **Owner rulings needed:** the decision types (`effect`, `consumer`) and the field names are a draft for Monday's
  review.
