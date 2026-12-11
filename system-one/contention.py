"""System One beside E2B dialogue on one Mac: each alone, then together (plan §8, Wednesday).

  uv run --with mlx --with tokenizers --with numpy python system-one/contention.py <run-dir> \\
      --arkavo-agent ../arkavo-agent --out experiments/system-one-2026-12-09/contention-m4max

Phases: System One alone (20 s), E2B dialogue alone (arkavo-bench --s1-crowd, 0 NPCs, 1 dialogue stream), then both:
System One decides continuously while the same dialogue run executes. System One's decisions use static texts
encoded at load and dynamic slots encoded every time.
"""
import argparse, json, os, pathlib, platform, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("run", type=pathlib.Path)
ap.add_argument("--arkavo-agent", type=pathlib.Path, required=True)
ap.add_argument("--out", type=pathlib.Path, required=True)
ap.add_argument("--nli-pack", action="store_true", help="run runtime_nli_mlx.py on a v2 pack instead of runtime_mlx.py")
ap.add_argument("--coreml-pack", action="store_true", help="run runtime_nli_coreml.py on a Core ML pack (e.g. CPU_AND_NE)")
ap.add_argument("--compute-unit", choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU"], default="CPU_AND_NE")
ap.add_argument("--bench-requests", type=pathlib.Path, default=pathlib.Path("datasets/e2b-s1/character.requests.jsonl"))
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
here = pathlib.Path(__file__).resolve().parent
aa = args.arkavo_agent.resolve()
bench = aa / ".build/release/arkavo-bench"


def top():
    return subprocess.run("ps -Ao %cpu,comm | sort -nr | head -8", shell=True, capture_output=True, text=True).stdout


def s1_loop(name, during=None, seconds=20.0):
    stop = args.out / f".stop-{name}"
    stop.unlink(missing_ok=True)
    if args.coreml_pack:
        cmd = [sys.executable, str(here / "runtime_nli_coreml.py"), "--pack", str(args.run),
               "--compute-unit", args.compute_unit,
               "--bench", str(args.bench_requests), "--limit", "150",
               "--loop", str(stop), "--json", str(args.out / f"{name}.json")]
    elif args.nli_pack:
        cmd = [sys.executable, str(here / "runtime_nli_mlx.py"), "--pack", str(args.run),
               "--bench", str(args.bench_requests), "--limit", "150",
               "--loop", str(stop), "--json", str(args.out / f"{name}.json")]
    else:
        cmd = [sys.executable, str(here / "runtime_mlx.py"), str(args.run), "--loop", str(stop),
               "--json", str(args.out / f"{name}.json")]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    if during:
        during()
    else:
        time.sleep(seconds)
    stop.touch()
    p.wait()
    stop.unlink(missing_ok=True)


def dialogue(name):
    out_json = (args.out / f"{name}.json").resolve()
    env = dict(os.environ, S1_CROWD_NPCS="0", S1_CROWD_GENERATE="1", S1_CROWD_JSON=str(out_json),
               E2B_S1_PACK=str(aa / "experiments/e2b-s1/runs/system-one-pack-v3"))
    with open(args.out / f"{name}.log", "w") as log:
        subprocess.run([str(bench), "--s1-crowd"], cwd=aa, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    # Sanitize machine identity and absolute local paths before committing artifacts
    data = json.loads(out_json.read_text())
    if "host" in data:
        data["host"] = "redacted"
    if isinstance(data.get("pack"), str) and str(aa) in data["pack"]:
        data["pack"] = data["pack"].replace(str(aa), "<arkavo-agent>")
    out_json.write_text(json.dumps(data, indent=2) + "\n")


(args.out / "load-before.txt").write_text(top())
s1_loop("system-one-alone")
dialogue("dialogue-alone")
s1_loop("system-one-with-dialogue", during=lambda: dialogue("dialogue-with-system-one"))
(args.out / "load-after.txt").write_text(top())
prov = {"run": str(args.run), "bench_sha256": subprocess.run(["shasum", "-a", "256", str(bench)], capture_output=True, text=True).stdout.split()[0],
        "arkavo_agent_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=aa, capture_output=True, text=True).stdout.strip(),
        "host": subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True).stdout.strip(), "os": platform.mac_ver()[0],
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
(args.out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
for n in ("system-one-alone", "system-one-with-dialogue"):
    print(n, (args.out / f"{n}.json").read_text().strip())
for n in ("dialogue-alone", "dialogue-with-system-one"):
    row = json.loads((args.out / f"{n}.json").read_text())["rows"][0]
    print(n, {k: round(row[k], 1) for k in ("ttftP50Ms", "ttftMaxMs", "turnP50Ms", "turns")})
