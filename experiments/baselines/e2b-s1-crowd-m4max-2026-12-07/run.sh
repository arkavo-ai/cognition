#!/bin/zsh
set -eu
# Usage: ARKAVO_AGENT=/path/to/arkavo-agent ./run.sh
# As recorded on 2026-12-07, this ran the existing release binary: a rebuild failed
# because the Metal Toolchain was missing. Rebuild first with
#   swift build -c release --product arkavo-bench
AA=${ARKAVO_AGENT:?set ARKAVO_AGENT to the arkavo-agent checkout}
OUT=${0:A:h}
cd $AA
{ echo "arkavo_agent_commit=$(git rev-parse HEAD)"; echo "branch=$(git branch --show-current)"; echo "dirty=$(git status --porcelain | grep -v '^??' | wc -l | tr -d ' ')";
  echo "host=$(sysctl -n hw.model) $(sysctl -n machdep.cpu.brand_string) mem=$(sysctl -n hw.memsize)"; echo "os=$(sw_vers -productVersion)"; echo "started=$(date -u +%FT%TZ)";
  echo "pack=experiments/e2b-s1/runs/system-one-pack-v3"; } > $OUT/provenance.txt
ps -Ao %cpu,comm | sort -nr | head -12 | awk '{pct=$1; $1=""; n=split($0,p,"/"); printf "%5s%%  %s\n", pct, p[n]}' > $OUT/load-before.txt || true
{ echo "binary=.build/release/arkavo-bench built 2026-12-06 11:41 (after #518 6530f0d2, before #520 67466529); rebuild failed: Metal Toolchain missing"; echo "binary_sha256=$(shasum -a 256 .build/release/arkavo-bench | cut -d" " -f1)"; } >> $OUT/provenance.txt
export E2B_S1_PACK=$AA/experiments/e2b-s1/runs/system-one-pack-v3
run() { local name=$1; shift; env "$@" S1_CROWD_JSON=$OUT/$name.json S1_CROWD_DECISIONS=$OUT/$name-decisions.jsonl .build/release/arkavo-bench --s1-crowd > $OUT/$name.log 2>&1; }
run dialogue-alone S1_CROWD_NPCS=0 S1_CROWD_GENERATE=1
run decisions-idle S1_CROWD_NPCS=1,2,4,8 S1_CROWD_GENERATE=0
run decisions-with-dialogue S1_CROWD_NPCS=1,2,4 S1_CROWD_GENERATE=1
ps -Ao %cpu,comm | sort -nr | head -12 | awk '{pct=$1; $1=""; n=split($0,p,"/"); printf "%5s%%  %s\n", pct, p[n]}' > $OUT/load-after.txt || true
echo "finished=$(date -u +%FT%TZ)" >> $OUT/provenance.txt
