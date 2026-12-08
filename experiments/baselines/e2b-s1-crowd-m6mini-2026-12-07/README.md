# E2B-S1 whole-decision baseline, M6 Mac mini, 2026-12-07

**Status:** provisional, for the same reasons as the M4 Max run: there are only 10 measured decisions per NPC, so the
p95 sits close to the maximum. A Screen Sharing session was also open and used about 70% of one CPU core throughout.

**What ran.** `arkavo-bench --s1-crowd` with the same three runs and settings as the
[M4 Max baseline](../e2b-s1-crowd-m4max-2026-12-07/): four Game of Mods keys, 7 probes per decision, 12 ticks and the
level cache off. There are two differences:

- **Build:** arkavo-agent `67466529` (main, built clean). The M4 Max binary predates #520.
- **Pack:** the **synthetic** pack, because the real v3 pack is not on the M6. It has the same shapes, so it times the
  same, but its answers mean nothing; no decision content from this run is used.

Machine: Mac18,5, 32 GiB, macOS 27.2.1, Low Power Mode off. The run was done by a Claude session on the M6 and
relayed here. Its provenance, the printed tables and the summary rows are in [`provenance.txt`](provenance.txt),
[`tables.log`](tables.log) and `*.rows.json`. The per-decision logs stayed on the M6.

## Whole decision, 1 NPC

| Condition | M6 p50 | M6 p95 | M4 Max p50 | M4 Max p95 |
| --- | --- | --- | --- | --- |
| E2B idle | 227.8 ms | 410.0 ms | 312.5 ms | 422.9 ms |
| One dialogue stream generating | 698.2 ms | 987.0 ms | 613.6 ms | 852.7 ms |

## Dialogue first-token time

| Condition | M6 p50 / max | M4 Max p50 / max |
| --- | --- | --- |
| Dialogue alone | 37.7 / 40.4 ms | 37.6 / 42.2 ms |
| With 1 NPC deciding | 54.0 / 127.4 ms | 79.3 / 192.0 ms |
| With 4 NPCs deciding | 105.8 / 316.2 ms | 122.2 / 382.3 ms |

Per-turn time is 174.0 ms with dialogue alone and 250.1 ms with one NPC deciding. On the M4 Max the same figures are
121.7 ms and 218.0 ms.

## What it shows

- **The M6 is about as fast as the M4 Max for this load.** It is faster idle at p50, slower once dialogue competes,
  and the p95 values are within noise of each other at n = 10. Neither machine gets a whole four-key decision under
  400 ms at p95.
- **Throughput tops out at about 4.8 decisions per second** from 2 NPCs up. Eight NPCs give the same rate as four, so
  each decision gets slower: p50 is 1.46 s at 8 NPCs. That is the ceiling a 20 ms System One has to remove.
- **Contention is the same story as the M4 Max.** A decision with dialogue running takes 3.1× its idle p50, and
  dialogue first-token time rises by 1.4–2.8× at p50.
- **Peak Metal memory** is about 7 GiB with one NPC and 11.7 GiB with four. That fits in 32 GiB, but it is most of
  the budget a game can spare.
