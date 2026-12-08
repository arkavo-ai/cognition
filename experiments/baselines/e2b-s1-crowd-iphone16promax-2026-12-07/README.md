# E2B-S1 whole-decision baseline, iPhone 16 Pro Max, 2026-12-07

**Status:** first device measurement. Each row has 10 measured decisions per NPC, and the dialogue-alone row has only
7 turns, so p95 is close to the maximum. The phone was plugged in at 100% battery, Low Power Mode was off, and the
thermal state stayed nominal from start to finish in every run.

**Device.** iPhone 16 Pro Max (`iPhone17,2`, A18 Pro GPU), iOS 27.2.1, 8 GB RAM. Metal recommends a working set of at
most 5.33 GiB. The app had 3.26 GiB available before loading the model.

**What ran.** The same loop as the Mac run [`e2b-s1-crowd-m4max-2026-12-07`](../e2b-s1-crowd-m4max-2026-12-07/), ported
into arkavo-agent's iOS harness app (`ArkavoiOS`, "S1" mode). Everything matches the Mac run:

- the same Gemma-4 E2B Q4_K_M checkpoint (sha256 `740185b2…`);
- the real System One pack v3;
- the same development situations, with a median of 492 warm tokens;
- the same four Game of Mods keys (7 probes);
- 12 ticks with 2 warm-up;
- a store of 4, 4 decisions at once, and the level cache off.

Each condition was a separate app launch.

## Whole decision, 4 keys

| Condition | NPCs | p50 | p95 / max | Mac M4 Max p50 | iPhone ÷ Mac |
| --- | --- | --- | --- | --- | --- |
| E2B idle | 1 | 1,566 ms | 1,942 ms | 313 ms | 5.0× |
| E2B idle | 2 | 2,632 ms | 3,212 / 3,336 ms | 532 ms | 4.9× |
| One dialogue stream generating | 1 | 4,431 ms | 6,306 ms | 614 ms | 7.2× |

## Dialogue first-token time

| Condition | p50 | Max | Mac p50 / max |
| --- | --- | --- | --- |
| Dialogue alone | 269 ms | 273 ms | 38 / 42 ms |
| With 1 NPC deciding | 533 ms | 869 ms | 79 / 192 ms |

Per-turn time (24 tokens) rises from 683 ms alone to 1,212 ms with one NPC deciding.

## Memory

| | Value |
| --- | --- |
| Model load (E2B + System One) | 3.8–4.4 s |
| Metal memory after loading | 2.99 GiB |
| Peak Metal memory | 3.72 GiB with dialogue alone; 3.83 GiB with 1 NPC; 4.03 GiB with 1 NPC and dialogue; 4.12 GiB with 2 NPCs |
| Lowest available app memory | 1.99 GiB |

The iOS runtime caps its reusable activation buffers at 0.50 GiB; the Mac allows 2 GiB.

## Deviations from a stock build

The phone run used arkavo-agent `67466529` (main, #520 included) plus local, uncommitted changes on the branch
`bench/s1-crowd-ios`:

1. **The engine's wired-memory safety gate was relaxed on iOS.** Its default keeps at least 3 GiB of RAM free, which
   sets a 4.44 GiB limit on wired memory on this phone. With 1.84 GiB already wired by iOS, mapping the 2.89 GiB model
   would reach 4.73 GiB, so the stock engine refused to load E2B on this phone. That rests on one phone and one reading of wired memory, taken with other Arkavo apps installed; other 8 GB iPhones may sit either side of the line. The bench lowered the floor to
   2 GiB, on iOS only, as the user approved.
2. **No memory entitlements.** The app ran without `increased-memory-limit`, because this Mac has no Xcode account to
   provision it. It still fit: the memory-mapped weights do not count against the app's memory limit.
3. **Two stale calls fixed.** The harness's Qwen binds were updated to the current `bind(budget:maxSeq:)` signature;
   these code paths were not run here.

## What this sets for System One

- **The gap is wider on the phone.** E2B-S1 takes about 1.6 s for a 4-key decision with nothing else running and
  4.4 s beside one dialogue stream. A ≤ 20 ms System One would be roughly 80× and 220× faster than that.
- **Running both models on the phone hurts each of them.** Dialogue first-token time doubles, from 269 to 533 ms, and
  decisions slow by 2.8× when they share the GPU. On the phone, a separate small System One is the only way to keep
  dialogue responsive while characters decide.
- **The engine's iOS memory gate needs a decision.** As shipped, it blocked loading E2B on this 8 GB iPhone, and likely does on others, though one reading does not show it. That is for
  arkavo-agent's owner to rule on, not this bench.
