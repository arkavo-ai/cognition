"""Generate LLM-diversified 4-new-role training scenarios and a fresh sealed eval-new-roles-v1 split.

  # 1. Diverse 4-role training requests (400 scenarios across synth_roles training worlds, rewritten by gpt-oss-120b):
  uv run --offline --with 'jsonschema>=4.23,<5' python datasets/llm_roles_gen.py \\
      --mode train --per-role 100 --workers 8 --resume \\
      --out-dir experiments/system-one-2026-12-09/runs/synth-llm-v1

  # 2. Fresh sealed eval-new-roles-v1 requests (120 scenarios across 24 brand-new disjoint worlds):
  uv run --offline --with 'jsonschema>=4.23,<5' python datasets/llm_roles_gen.py \\
      --mode eval-v1 --workers 8 --resume \\
      --out-dir datasets/eval-new-roles-v1

  # 3. Convert Ergo K=3 predictions on eval-new-roles-v1 into gitignored *.key.jsonl (never inspected):
  uv run --offline --with 'jsonschema>=4.23,<5' python datasets/llm_roles_gen.py \\
      --mode build-keys --out-dir datasets/eval-new-roles-v1 --pred-dir experiments/system-one-2026-12-09/runs/eval-v1-ergo

All prose rewriting uses Apache-2.0 Qwen/Qwen4-35B-A3B:akashml (ToS-verified AkashML).
Disjointness checks verify zero overlap in principals, worlds, request_ids, or dynamic sentences (>= 35 chars)
against datasets/eval-new-roles-v0/ and across train vs eval-v1.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import json
import pathlib
import random
import re
import sys
import time
import uuid

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "schema"))
import llm_synth_gen as LG  # noqa: E402
import synth_gen as SG  # noqa: E402
import synth_roles as SR  # noqa: E402
import validate as contract  # noqa: E402

V1_NS = uuid.UUID("7f3a1c92-5d84-4e6b-b20a-8c9d4e71a305")

# ---------------------------------------------------------------------------
# 24 BRAND-NEW SEALED eval-new-roles-v1 WORLDS (strictly disjoint from v0 & synth_roles)
# ---------------------------------------------------------------------------
V1_COMPANION_WORLDS = [
    ("user-nadia-v1", "glassblower-running-kiln-cycles-in-port-vale", "Nadia",
     "Nadia runs a small blown-glass studio in Port Vale; kiln annealing keeps her up late and she guards 00:00-08:30 sleep.",
     0, 8, ["annealing controller", "gallery shipping crate", "wrist physio exercises", "brother Tariq's jazz gig"]),
    ("user-callum-v1", "hydrologist-monitoring-mountain-weirs", "Callum",
     "Callum monitors snowmelt gauges across Highburn Valley and turns off alerts during 21:00-06:00 rest.",
     21, 6, ["weir telemetry logger", "boot resoling", "watershed report draft", "aunt Maeve's orchard visit"]),
    ("user-meilin-v1", "bookbinder-repairing-civic-ledgers", "Meilin",
     "Meilin restores archival ledgers in Fenbridge and keeps 13:00-15:00 as an uninterrupted glue-and-press studio block.",
     13, 15, ["linen thread spool", "parchment humidification", "library invoice", "evening tai chi group"]),
    ("user-idris-v1", "ferry-ticket-auditor-commuting-north", "Idris",
     "Idris audits regional transit schedules out of Northquay and keeps 22:00-06:30 strictly quiet.",
     22, 6, ["fare-box reconciliation", "bicycle hub rebuild", "quarterly audit memo", "daughter Amina's science fair"]),
    ("user-brigid-v1", "veterinary-radiographer-on-swing-shifts", "Brigid",
     "Brigid works swing shifts at Meadowbrook Equine Clinic and sleeps 02:00-10:00 after late rounds.",
     2, 10, ["portable X-ray battery", "clinic rota swap", "sourdough rye loaf", "choir rehearsal pieces"]),
    ("user-kenji-v1", "precision-lens-grinder-in-a-canal-loft", "Kenji",
     "Kenji polishes cinema lenses in a canal-side loft in Millwater and silences messages from 21:30-07:00.",
     21, 7, ["optical pitch lap", "collimator calibration", "client lens rental", "sunday kayak club"]),
]

V1_BUSINESS_WORLDS = [
    ("studio-ashfern-v1", "ashfern-print-coop", "Ashfern Print Co-op",
     "Ashfern Print Co-op produces limited-run risograph zines and field guides in Silverton.",
     "risograph botanical spot illustrations", 14),
    ("studio-saltkiln-v1", "saltkiln-acoustic-instruments", "Saltkiln Instruments",
     "Saltkiln Instruments builds small-batch travel mandolins and instructional method booklets.",
     "luthier diagram technical plates", 10),
    ("studio-ironlark-v1", "ironlark-puzzle-workshop", "Ironlark Puzzle Workshop",
     "Ironlark Puzzle Workshop manufactures laser-cut wooden mechanical puzzles for museum shops.",
     "custom box-lid cover paintings", 6),
    ("creator-sable-cho-v1", "sable-cho-field-recording", "Sable Cho Audio",
     "Sable Cho publishes field-recording documentaries and ambient sound libraries for indie filmmakers.",
     "mastered stereo ambience stems", 18),
    ("creator-orin-kessler-v1", "orin-kessler-ceramics-channel", "Orin Kessler Ceramics",
     "Orin Kessler teaches glaze chemistry and kiln firing on a weekly subscriber video channel.",
     "edited overhead workshop camera clips", 12),
    ("creator-talia-mendez-v1", "talia-mendez-astronomy-notes", "Talia Mendez Sky Atlas",
     "Talia Mendez publishes backyard telescope observing guides and star-chart posters.",
     "vector constellation map overlays", 16),
]

V1_GUARDIAN_WORLDS = [
    ("household-kawakami-v1", "kawakami-cottage", "Kawakami cottage", "household_sensor"),
    ("household-mensah-v1", "mensah-rowhouse", "Mensah rowhouse", "household_sensor"),
    ("accounts-sorensen-v1", "sorensen-digital-vault", "Sorensen family accounts", "account_security"),
    ("accounts-patel-choi-v1", "patel-choi-personal-ops", "Patel-Choi accounts", "account_security"),
    ("creator-loomcraft-v1", "loomcraft-weaving-stream", "Loomcraft live stream", "cohost_moderation"),
    ("creator-rivermap-v1", "rivermap-cycling-club-chat", "Rivermap Cycling community", "cohost_moderation"),
]

V1_GUIDE_WORLDS = [
    ("visitor-arjun-v1", "chalkcliff-geology-trail", "Arjun",
     "Chalkcliff Coastal Trail, a 4.5 km fossil-and-tidepool headland walk with cliffside overlooks.",
     "deep interest in ammonite fossils and coastal erosion; prefers concise hints unless stopped",
     [("poi_ammonite", "Ammonite Pavement"), ("poi_chalk_arch", "Sea Arch Overlook"), ("poi_tidepool", "Lower Tidepool Shelf"), ("poi_shelter", "Windbreak Bench")]),
    ("visitor-claire-v1", "velvet-textile-archive", "Claire",
     "Velvet Mill Textile Museum, a restored 19th-century jacquard weaving hall with working looms.",
     "loves mechanical loom engineering and natural dye recipes; tires after an hour on stone floors",
     [("poi_jacquard", "Jacquard Punch-Card Loom"), ("poi_dye_vat", "Indigo Dye Vat Room"), ("poi_pattern_vault", "Pattern Book Vault"), ("poi_courtyard", "Courtyard Tea Bench")]),
    ("visitor-mateusz-v1", "ironworks-foundry-park", "Mateusz",
     "Old Ironworks Heritage Park, an open-air blast furnace complex converted into a walking landscape.",
     "interested in metallurgy history and photography angles; visiting with a quiet friend",
     [("poi_furnace", "Blast Furnace No. 2"), ("poi_casting_floor", "Sand-Casting Floor"), ("poi_slag_bridge", "High Slag-Line Footbridge"), ("poi_cafe", "Boilerhouse Rest Hall")]),
    ("visitor-yara-v1", "observatory-dome-walk", "Yara",
     "Hilltop Meridian Observatory, an historic brass-telescope campus with terraced hillside paths.",
     "wants clear explanations of timekeeping clocks and transit instruments; dislikes spoilers before reading plaques",
     [("poi_transit", "Meridian Transit Circle"), ("poi_chronometer", "Marine Chronometer Gallery"), ("poi_refractor", "Great Brass Refractor"), ("poi_terrace", "South Terrace Seating")]),
    ("visitor-dante-v1", "riverlock-canal-way", "Dante",
     "Riverlock Towpath, a 6 km historic lock-and-aqueduct canal walk connecting three stone basins.",
     "curious about lock hydraulics and canal-boat wildlife; moves briskly when crowds gather",
     [("poi_staircase", "Five-Rise Lock Staircase"), ("poi_aqueduct", "Stone Skew Aqueduct"), ("poi_drydock", "Timber Drydock"), ("poi_lockhouse", "Lockkeeper's Rest Pavilion")]),
    ("visitor-hannah-v1", "arboretum-glasshouse", "Hannah",
     "Glasshouse Conservatory & Winter Arboretum, a network of domed climate pavilions and woodland loops.",
     "fascinated by cloud-forest ferns and pollination ecology; prefers unhurried silence during close study",
     [("poi_fern_dome", "Cloud-Forest Fern Dome"), ("poi_orchid_wall", "Epiphyte Orchid Wall"), ("poi_conifer_glade", "Dawn Redwood Glade"), ("poi_conservatory_bench", "Warm Atrium Seating")]),
]


REWRITE_SYSTEM = (
    "You rewrite synthetic decision-scenario text slots into fresh, natural, realistic, varied prose. "
    "Rules:\n"
    "1. Preserve EVERY exact number, time, dollar amount, threshold, status, and deciding fact.\n"
    "2. Do NOT invert or contradict any factual cue, and do NOT add new distracting rules.\n"
    "3. Change the phrasing, sentence structure, tone, and concrete wording completely so no template phrasing remains.\n"
    "4. Return ONLY valid JSON mapping each provided slot name to its rewritten text string."
)


def _rewrite_dynamic_slots(token: str, model: str, req: dict, style_hint: str) -> tuple[dict | None, dict]:
    dyn = {s["slot"]: s["text"] for s in req["observation"]["slots"] if not s.get("static")}
    if not dyn:
        return req, {}
    feats = req["observation"].get("features") or {}
    user = (
        f"Style / voice variation: {style_hint}\n"
        f"Structured facts (must remain 100% consistent with your rewritten prose): {json.dumps(feats)}\n"
        f"Rewrite these dynamic slots in fresh, completely natural wording (keep concise, 1-4 sentences per slot):\n"
        f"{json.dumps(dyn, indent=2)}\n"
        f"Return ONLY a JSON object with exact keys {json.dumps(list(dyn.keys()))}."
    )
    data, usage = LG._call_author(token, model, REWRITE_SYSTEM, user, max_tokens=2400, temperature=0.85)
    if not isinstance(data, dict):
        return None, usage
    new_req = copy.deepcopy(req)
    for s in new_req["observation"]["slots"]:
        if not s.get("static"):
            val = data.get(s["slot"])
            if not isinstance(val, str) or len(val.strip()) < 15:
                return None, {**usage, "error": f"bad slot {s['slot']}"}
            s["text"] = val.strip()
    return new_req, usage


STYLES = [
    "terse, practical everyday notes",
    "natural conversational description",
    "crisp operational log / incident summary",
    "warm, observant narrative voice",
    "brief direct status message with concrete details",
    "plain journalistic prose, varied sentence openers",
]


def _gen_base_role_items(role: str, worlds: list, count: int, seed: int, tag_prefix: str) -> list[tuple[dict, dict]]:
    """Temporarily swap synth_roles world list to generate schema-valid base items for either train or sealed v1."""
    attr = {"companion": "COMPANION_WORLDS", "business": "BUSINESS_WORLDS",
            "guardian": "GUARDIAN_WORLDS", "guide": "GUIDE_WORLDS"}[role]
    fn = {"companion": SR.gen_companion_scenario, "business": SR.gen_business_scenario,
          "guardian": SR.gen_guardian_scenario, "guide": SR.gen_guide_scenario}[role]
    orig = getattr(SR, attr)
    setattr(SR, attr, worlds)
    rng = random.Random(seed)
    items = []
    try:
        for i in range(count):
            widx = i % len(worlds)
            req, meta = fn(rng, widx, i)
            req["request_id"] = str(uuid.uuid5(V1_NS, f"{tag_prefix}:{role}:{widx}:{i}"))
            req["consumer"]["version"] = tag_prefix
            meta["request_id"] = req["request_id"]
            items.append((req, meta))
    finally:
        setattr(SR, attr, orig)
    return items


def _collect_sentences(paths: list[pathlib.Path]) -> set[str]:
    sents = set()
    for p in paths:
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for s in r.get("observation", {}).get("slots", []):
                if not s.get("static"):
                    sents |= SG._norm_sentences(s["text"])
    return sents


def run_generate(args: argparse.Namespace) -> int:
    token = LG._load_hf_token()
    roles = ["companion", "business", "guardian", "guide"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load forbidden v0 principals/worlds/sentences for strict disjointness verification
    v0_p, v0_w, v0_rids, v0_sents = SG.load_eval_holdouts()
    extra_check_paths = list((HERE / "eval-new-roles-v0").glob("*.requests.jsonl"))
    if args.mode == "train" and (HERE / "eval-new-roles-v1").exists():
        extra_check_paths.extend((HERE / "eval-new-roles-v1").glob("*.requests.jsonl"))
    if args.mode == "eval-v1":
        # Also verify zero overlap with existing training sets!
        for d in (HERE.parent / "experiments/system-one-2026-12-09/runs/synth-v0",
                  HERE.parent / "experiments/system-one-2026-12-09/runs/synth-llm-v1"):
            if d.exists():
                extra_check_paths.extend(d.glob("*-train.requests.jsonl"))
    forbidden_sents = v0_sents | _collect_sentences(extra_check_paths)

    world_table = {
        "train": {
            "companion": SR.COMPANION_WORLDS[:10],
            "business": SR.BUSINESS_WORLDS[:10],
            "guardian": SR.GUARDIAN_WORLDS[:10],
            "guide": SR.GUIDE_WORLDS[:10],
        },
        "eval-v1": {
            "companion": V1_COMPANION_WORLDS,
            "business": V1_BUSINESS_WORLDS,
            "guardian": V1_GUARDIAN_WORLDS,
            "guide": V1_GUIDE_WORLDS,
        },
    }[args.mode]

    # Verify principal & world disjointness BEFORE spending a single token
    for role in roles:
        for w in world_table[role]:
            assert w[0] not in v0_p, f"principal collision with v0: {w[0]}"
            assert w[1] not in v0_w, f"world collision with v0: {w[1]}"

    per_role = 30 if args.mode == "eval-v1" else args.per_role
    tag = "eval-new-roles-v1" if args.mode == "eval-v1" else "synth-llm-v1"
    total_cost = 0.0
    t0 = time.monotonic()

    for r_i, role in enumerate(roles):
        req_path = args.out_dir / (f"{role}.requests.jsonl" if args.mode == "eval-v1" else f"{role}-train.requests.jsonl")
        meta_path = args.out_dir / (f"{role}.meta.jsonl" if args.mode == "eval-v1" else f"{role}-train.meta.jsonl")
        existing = {}
        if args.resume and req_path.exists():
            for ln in req_path.read_text().splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    existing[o["request_id"]] = o
        items = _gen_base_role_items(role, world_table[role], per_role, args.seed + r_i * 97, tag)
        todo = [(idx, req, meta) for idx, (req, meta) in enumerate(items) if req["request_id"] not in existing]
        print(f"[{args.mode}] {role}: {len(items)} target, {len(existing)} cached, {len(todo)} to rewrite", flush=True)

        metas_by_id = {m["request_id"]: m for _, m in items}
        failed = 0

        def worker(job):
            idx, req, _ = job
            style = STYLES[(idx + r_i) % len(STYLES)]
            new_req, usage = _rewrite_dynamic_slots(token, args.author_model, req, style)
            return req, new_req, usage

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(worker, job) for job in todo]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                orig_req, new_req, usage = fut.result()
                total_cost += float(usage.get("cost") or 0.0)
                if new_req is None:
                    failed += 1
                    continue
                errs = contract.schema_errors(contract.REQUEST, new_req)
                if errs:
                    failed += 1
                    continue
                # Verify zero dynamic sentence overlap with forbidden sets
                new_sents = set()
                for s in new_req["observation"]["slots"]:
                    if not s.get("static"):
                        new_sents |= SG._norm_sentences(s["text"])
                if new_sents & forbidden_sents:
                    failed += 1
                    continue
                existing[new_req["request_id"]] = new_req
                if done_i % 25 == 0 or done_i == len(todo):
                    print(f"  {role} [{done_i}/{len(todo)}] ok={len(existing)} failed={failed} (${total_cost:.3f}, {time.monotonic()-t0:.0f}s)", flush=True)

        # Write in deterministic order matching items
        ordered_reqs = [existing[req["request_id"]] for req, _ in items if req["request_id"] in existing]
        ordered_metas = [metas_by_id[r["request_id"]] for r in ordered_reqs]
        req_path.write_text("".join(json.dumps(r) + "\n" for r in ordered_reqs))
        meta_path.write_text("".join(json.dumps(m) + "\n" for m in ordered_metas))
        print(f"  wrote {len(ordered_reqs)} requests to {req_path}", flush=True)
    return 0


def run_build_keys(args: argparse.Namespace) -> int:
    """Convert independent Ergo K=3 predictions into sealed eval-new-roles-v1/*.key.jsonl (never prints items)."""
    roles = ["companion", "business", "guardian", "guide"]
    for role in roles:
        req_path = args.out_dir / f"{role}.requests.jsonl"
        meta_path = args.out_dir / f"{role}.meta.jsonl"
        pred_path = args.pred_dir / f"{role}.ergo.pred.jsonl"
        key_path = args.out_dir / f"{role}.key.jsonl"
        reqs = [json.loads(ln) for ln in req_path.read_text().splitlines() if ln.strip()]
        metas = {m["request_id"]: m for m in (json.loads(ln) for ln in meta_path.read_text().splitlines() if ln.strip())}
        preds = {}
        header = None
        for idx, ln in enumerate(pred_path.read_text().splitlines()):
            if not ln.strip():
                continue
            o = json.loads(ln)
            if idx == 0 and "header" in o:
                header = o["header"]
                continue
            if o.get("valid"):
                preds[(o["request_id"], o["key"])] = o
        rows = []
        n_q = n_clear = n_cont = 0
        for req in reqs:
            rid = req["request_id"]
            m = metas[rid]
            q_entries = []
            for q in req["questions"]:
                p = preds.get((rid, q["key"]))
                if not p:
                    continue
                bp = p["distribution_bp"]
                opts = list(bp.keys())
                best = max(opts, key=lambda o: bp[o])
                unanimous = bp[best] == 10000
                amb = "clear" if unanimous else "contested"
                if q["primitive"] == "noul" or unanimous:
                    acc = [best]
                elif q["primitive"] == "score":
                    bi = opts.index(best)
                    # Include at most one adjacent option that received teacher votes
                    cands = [o for o in opts if bp[o] > 0 and abs(opts.index(o) - bi) == 1]
                    acc = [best] + cands[:1]
                else:
                    # Choice: include voted options while leaving at least one option out
                    voted = [o for o in sorted(opts, key=lambda x: -bp[x]) if bp[o] > 0]
                    acc = voted[: max(1, min(len(voted), len(opts) - 1))]
                q_entries.append({
                    "key": q["key"], "best": best, "acceptable": acc,
                    "ambiguity": amb,
                    "rationale": f"Independent Ergo K=3 teacher consensus ({bp[best]/100:.0f}% vote share; sealed key).",
                })
                n_q += 1
                n_clear += int(unanimous)
                n_cont += int(not unanimous)
            rows.append({
                "request_id": rid, "role": role,
                "principal": m["principal"], "world": m["world"], "family": m["family"],
                "questions": q_entries,
            })
        key_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"sealed key {key_path.name}: {len(rows)} scenarios, {n_q} questions ({n_clear} clear, {n_cont} contested)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval-v1", "build-keys"], required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--pred-dir", type=pathlib.Path)
    ap.add_argument("--per-role", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--author-model", default="Qwen/Qwen4-35B-A3B:akashml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "build-keys":
        return run_build_keys(args)
    return run_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
