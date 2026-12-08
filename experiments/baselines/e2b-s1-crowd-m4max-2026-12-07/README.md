# E2B-S1 whole-decision baseline, M4 Max Studio, 2026-12-07

**Status:** provisional. An iOS Simulator was running alongside (`load-before.txt`), each row has only 10 measured
decisions per NPC, and p95 at that size is close to the maximum. Rerun on a quiet machine before using these numbers as gates. The M6 mini run is in
[`e2b-s1-crowd-m6mini-2026-12-07`](../e2b-s1-crowd-m6mini-2026-12-07/).

**What ran.** `arkavo-bench --s1-crowd` ([`run.sh`](run.sh)) with the real System One pack (v3). Each decision asks all
four Game of Mods keys (`should_speak`, `trust_shift`, `ambient_topic`, `should_update_goals`), which takes 7 probes on
a prefix the cache hasn't seen. That is the worst case: in the game, an approach asks only `should_speak`, and a
conversation's end asks two keys. The level cache is off, as `SystemOneDecider` ships. Situations come from the
development split, not the sealed acceptance set.

The binary was built on 2026-12-06 after #518 (the crowd decision speed-up) and before #520 (kill-switch
retirement). A rebuild at HEAD failed at 15:01 with "missing Metal Toolchain". By about 15:20,
`xcodebuild -showComponent MetalToolchain` reported it installed, so a rebuild at HEAD is now possible. It has not been
redone yet because the disk is nearly full. Provenance, including
the binary's sha256, is in [`provenance.txt`](provenance.txt). `load-*.txt` lists the top processes by CPU before and
after the run.

## Whole decision, 1 NPC

| Condition | p50 | p95 | Max |
| --- | --- | --- | --- |
| E2B idle | 312.5 ms | 422.9 ms | 422.9 ms |
| One dialogue stream generating | 613.6 ms | 852.7 ms | 852.7 ms |

## Dialogue first-token time

| Condition | p50 | Max |
| --- | --- | --- |
| Dialogue alone | 37.6 ms | 42.2 ms |
| With 1 NPC deciding | 79.3 ms | 192.0 ms |
| With 4 NPCs deciding | 122.2 ms | 382.3 ms |

Per-turn time rises from 121.7 ms alone to 218.0 ms with one NPC deciding.

Peak Metal memory is 4.6 GiB with dialogue alone, 6.6–6.7 GiB with one NPC and about 11 GiB with four.

Full tables are in `*.log` and `*.json`. One row per measured decision is in `*-decisions.jsonl`.

The same loop on an iPhone 16 Pro Max is in
[`e2b-s1-crowd-iphone16promax-2026-12-07`](../e2b-s1-crowd-iphone16promax-2026-12-07/).

## What this sets for System One

- **The latency target is per decision.** System One's ≤ 20 ms covers a whole decision, and E2B-S1's 1-NPC idle p95
  here is 423 ms for four keys.
- **Contention is a product problem today.** Running E2B-S1 doubles dialogue first-token time at p50 and multiplies
  its maximum by 4.5 with one NPC. The plan's contention row measures this against a System One running beside
  dialogue.
