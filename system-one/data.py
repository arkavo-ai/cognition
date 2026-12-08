"""Turn decision requests, teacher targets and the encoder cache into arrays for training and prediction."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "decision_eval"))
from render import options_of  # noqa: E402

SLOTS = ["world", "persona", "journey", "memory", "context"]  # Game of Mods slot order
SLOTS_V2 = ["world", "persona", "journey", "memory", "context", "observation", "facts"]  # multi-role canonical slots
STATIC = {"world", "persona"}
PRIMITIVES = {"noul": 0, "choice": 1, "score": 2}
MAX_OPTIONS = 12
SOFT_FOCUS_BETA = 25.0

_SLOT_BUCKET = {
    "world": "world", "persona": "persona", "journey": "journey", "goal": "journey",
    "memory": "memory", "context": "context", "state": "context", "other": "context",
    "observation": "observation", "offer": "observation",
}


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))


def canonical_slots(request: dict, multi_role: bool = False) -> dict[str, str]:
    """Extract canonical slots from a decision request.

    In legacy mode (multi_role=False), preserves exact original Game of Mods slot mapping.
    In multi-role mode (multi_role=True), joins duplicate slots, maps offer/goal/state into the
    7 canonical buckets, and renders structured observation features/entities/witness/history
    line-by-line (with sorted keys for cross-language parity) into the `facts` slot so soft
    focus can attend directly to deciding facts.
    """
    obs = request["observation"]
    if not multi_role:
        return {s["slot"]: s["text"] for s in obs.get("slots", [])}
    buckets: dict[str, list[str]] = {}
    for s in obs.get("slots", []):
        dst = _SLOT_BUCKET.get(s["slot"], "context")
        if s.get("text"):
            buckets.setdefault(dst, []).append(s["text"])
    fact_lines: list[str] = []
    if obs.get("features"):
        for k, v in sorted(obs["features"].items()):
            fact_lines.append(f"{k} = {_compact(v)}")
    if obs.get("entities"):
        for e in obs["entities"]:
            parts = [f"{e['id']} ({e['kind']})"]
            if "spatial" in e:
                sp = e["spatial"]
                parts.append(f"at {sp['position']} {sp['units']} in {sp['frame']}")
            if e.get("attributes"):
                parts.append(_compact(e["attributes"]))
            fact_lines.append("Entity: " + " ".join(parts))
    if obs.get("witness"):
        fact_lines.append("Perceived: " + ", ".join(obs["witness"]))
    if obs.get("history"):
        for h in obs["history"]:
            fact_lines.append(f"History: {h['action']} -> {h['outcome']}")
    if fact_lines:
        buckets["facts"] = ["\n".join(fact_lines)]
    return {k: "\n".join(vs) for k, vs in buckets.items()}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: pathlib.Path):
        meta = json.loads((path / "index.json").read_text())
        self.index = meta["index"]
        self.pooled = np.load(path / "pooled.npy").astype(np.float32)
        self.tokens = np.load(path / "tokens.npy", mmap_mode="r")
        self.dim = self.pooled.shape[1]

    pool = "cls"

    def vec(self, text: str) -> np.ndarray:
        if self.pool == "mean":
            t = self.toks(text)
            v = t.mean(axis=0)
            return v / (np.linalg.norm(v) + 1e-6)
        return self.pooled[self.index[sha(text)][0]]

    def toks(self, text: str) -> np.ndarray:
        _, off, n = self.index[sha(text)]
        return np.asarray(self.tokens[off: off + n], dtype=np.float32)


@dataclass
class Batch:
    slots: np.ndarray        # [B, S, D] pooled slot vectors
    slot_mask: np.ndarray    # [B, S]
    question: np.ndarray     # [B, D]
    options: np.ndarray      # [B, K, D]
    option_mask: np.ndarray  # [B, K]
    primitive: np.ndarray    # [B]
    key: np.ndarray          # [B] catalog key id
    target: np.ndarray       # [B, K] teacher distribution (zeros where unknown)
    request_ids: list
    question_keys: list
    option_ids: list
    slot_texts: list          # [B][S] text or None, for the token-level core
    principals: list
    option_texts: list = None
    question_texts: list = None
    f_opt: np.ndarray | None = None  # [B, K, F] similarity features per option (see add_similarity)
    f_q: np.ndarray | None = None    # [B, Fq] similarity features of the question
    prior: np.ndarray | None = None  # [B, K] log of the per-(character, key) training prior
    focus_vecs: np.ndarray | None = None  # [B, F_slots, D] soft-focused line embeddings
    focus_mask: np.ndarray | None = None  # [B, F_slots] 1 where focus slot present
    split_vote: np.ndarray | None = None  # [B] 1 where teacher K>1 votes disagreed (escalation target)
    slot_names: list | None = None        # canonical slot order used by this batch


def add_prior(b: "Batch", train_targets: pathlib.Path) -> None:
    """Per-(character, key) option frequencies from training targets, falling back to the key's; as log-probs."""
    import collections
    mass, n = collections.defaultdict(lambda: collections.defaultdict(float)), collections.Counter()
    for line in train_targets.read_text().splitlines():
        row = json.loads(line)
        for t in row["targets"]:
            if t["eligible"] and t["distribution_bp"]:
                for k in (catalog_key(t["key"]), (row["principal"], catalog_key(t["key"]))):
                    n[k] += 1
                    for o, bp in zip(t["options"], t["distribution_bp"]):
                        mass[k][o] += bp / 10000
    b.prior = np.full(b.target.shape, -30.0, np.float32)
    for i, (who, key, opts) in enumerate(zip(b.principals, b.question_keys, b.option_ids)):
        ck = catalog_key(key)
        k = (who, ck) if n[(who, ck)] else ck
        p = np.array([mass[k][o] / n[k] if n[k] else 0.0 for o in opts]) + 1e-3
        b.prior[i, : len(opts)] = np.log(p / p.sum())


def catalog_key(k: str) -> str:
    return k.split(".")[0]


def load(requests: pathlib.Path, cache: Cache, keys: dict, targets: pathlib.Path | None = None,
         static_only: bool = False, multi_role: bool = False) -> Batch:
    return load_many([requests], cache, keys, [targets] if targets else None, static_only=static_only, multi_role=multi_role)


def is_split_vote(t: dict) -> bool:
    if "split_vote" in t:
        return bool(t["split_vote"])
    votes = t.get("votes")
    if isinstance(votes, dict):
        return sum(1 for c in votes.values() if c > 0) > 1
    if isinstance(votes, list):
        return len(set(votes)) > 1
    bp = t.get("distribution_bp") or []
    return sum(1 for b in bp if b > 0) > 1


def load_many(request_paths: list[pathlib.Path], cache: Cache, keys: dict, target_paths: list[pathlib.Path] | None = None,
              static_only: bool = False, multi_role: bool = False) -> Batch:
    """One row per question across one or more request files. With targets, only eligible questions are kept."""
    slot_names = SLOTS_V2 if multi_role else SLOTS
    tmap = {}
    if target_paths:
        for tp in target_paths:
            for line in tp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for t in row["targets"]:
                    if t["eligible"] and t["distribution_bp"]:
                        tmap[(row["request_id"], t["key"])] = t
    rows = []
    for rp in request_paths:
        for line in rp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_slot = canonical_slots(r, multi_role=multi_role)
            if static_only:
                by_slot = {k: v for k, v in by_slot.items() if k in STATIC}
            for q in r["questions"]:
                t = tmap.get((r["request_id"], q["key"])) if target_paths else None
                if target_paths and t is None:
                    continue
                opts = options_of(q)
                if len(opts) > MAX_OPTIONS:
                    raise SystemExit(f"{q['key']} has {len(opts)} options; raise MAX_OPTIONS")
                rows.append((r["request_id"], by_slot, q, opts, t, r["subject"]["id"]))
    B, S, K, D = len(rows), len(slot_names), MAX_OPTIONS, cache.dim
    out = Batch(np.zeros((B, S, D), np.float32), np.zeros((B, S), np.float32), np.zeros((B, D), np.float32),
                np.zeros((B, K, D), np.float32), np.zeros((B, K), np.float32), np.zeros(B, np.int32),
                np.zeros(B, np.int32), np.zeros((B, K), np.float32), [], [], [], [], [], [], [],
                split_vote=np.zeros(B, np.float32), slot_names=list(slot_names))
    for i, (rid, by_slot, q, opts, t, who) in enumerate(rows):
        out.principals.append(who)
        out.option_texts.append([text for _, text in opts] if q["primitive"] != "noul" else [])
        qtext = q.get("text") or q["key"].replace("_", " ")
        out.question_texts.append(qtext)
        for j, name in enumerate(slot_names):
            if name in by_slot:
                out.slots[i, j] = cache.vec(by_slot[name])
                out.slot_mask[i, j] = 1
        out.question[i] = cache.vec(qtext)
        out.primitive[i] = PRIMITIVES[q["primitive"]]
        out.key[i] = keys.setdefault(catalog_key(q["key"]), len(keys))
        for k, (oid, text) in enumerate(opts):
            out.option_mask[i, k] = 1
            if q["primitive"] != "noul":
                out.options[i, k] = cache.vec(text)
        if t is not None:
            assert t["options"] == [o for o, _ in opts], (rid, q["key"])
            out.target[i, : len(opts)] = np.array(t["distribution_bp"], np.float32) / 10000
            out.split_vote[i] = float(is_split_vote(t))
        out.request_ids.append(rid)
        out.question_keys.append(q["key"])
        out.option_ids.append([o for o, _ in opts])
        out.slot_texts.append([by_slot.get(n) for n in slot_names])
    return out


def add_similarity(b: Batch, cache: Cache) -> None:
    """Features from the encoder's own geometry, with no learned projection in between.

    For each option (and for the question), against each slot: cosine with the slot's CLS vector, and the max and mean
    cosine over the slot's token states. The option-to-question cosine is appended. Absent slots give zeros.
    """
    norm_toks, norm_cls = {}, {}

    def toks(t):
        if t not in norm_toks:
            m = cache.toks(t)
            norm_toks[t] = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-6)
        return norm_toks[t]

    def cls(t):
        if t not in norm_cls:
            v = cache.pooled[cache.index[sha(t)][0]].astype(np.float32)
            norm_cls[t] = v / (np.linalg.norm(v) + 1e-6)
        return norm_cls[t]

    slot_names = b.slot_names or SLOTS
    S, K = len(slot_names), MAX_OPTIONS
    b.f_opt = np.zeros((len(b.primitive), K, S * 3 + 1), np.float32)
    b.f_q = np.zeros((len(b.primitive), S * 3), np.float32)
    for i in range(len(b.primitive)):
        q = cls(b.question_texts[i])
        vecs = [cls(t) for t in b.option_texts[i]]
        for j, text in enumerate(b.slot_texts[i]):
            if text is None:
                continue
            T, c = toks(text), cls(text)
            sq = T @ q
            b.f_q[i, j * 3: j * 3 + 3] = (c @ q, sq.max(), sq.mean())
            for k, o in enumerate(vecs):
                so = T @ o
                b.f_opt[i, k, j * 3: j * 3 + 3] = (c @ o, so.max(), so.mean())
        for k, o in enumerate(vecs):
            b.f_opt[i, k, -1] = o @ q


FOCUS_SLOTS = ["journey", "memory", "context"]
FOCUS_SLOTS_V2 = ["persona", "journey", "memory", "context", "observation", "facts"]
_line_ids: dict[str, np.ndarray] = {}


_tok = None


def line_ids(text: str) -> np.ndarray:
    """Line number of every token of `text` as encoded (with <s> and </s>, which get -1)."""
    if text not in _line_ids:
        global _tok
        if _tok is None:
            from encoder_mlx import tokenizer as _encoder_tokenizer
            _tok = _encoder_tokenizer()
        enc = _tok.encode(text)
        starts = np.array([text.count("\n", 0, a) if b > a else -1 for a, b in enc.offsets])
        _line_ids[text] = starts
    return _line_ids[text]


def add_focus(b: Batch, cache: Cache, soft: bool = False, beta: float = SOFT_FOCUS_BETA) -> None:
    """Question-focused line features, appended to f_opt and f_q.

    When soft=False (legacy), picks the argmax line per focus slot.
    When soft=True, uses softmax(beta * late_interaction_scores) across lines in each focus slot,
    eliminating tie-flip discontinuities and also computing L2-normalised soft-focused line embeddings
    (`b.focus_vecs`, `b.focus_mask`) so Noul, Score and Escalation can read semantic content directly.
    """
    slot_names = b.slot_names or SLOTS
    focus_slots = FOCUS_SLOTS_V2 if len(slot_names) == len(SLOTS_V2) else FOCUS_SLOTS
    B = len(b.primitive)
    extra_o = np.zeros((B, MAX_OPTIONS, len(focus_slots) * 4), np.float32)
    extra_q = np.zeros((B, len(focus_slots)), np.float32)
    fvecs = np.zeros((B, len(focus_slots), cache.dim), np.float32) if soft else None
    fmask = np.zeros((B, len(focus_slots)), np.float32) if soft else None

    norm_toks, norm_cls = {}, {}

    def get_toks(t: str) -> np.ndarray:
        if t not in norm_toks:
            m = cache.toks(t)
            norm_toks[t] = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-6)
        return norm_toks[t]

    def get_cls(t: str) -> np.ndarray:
        if t not in norm_cls:
            v = cache.pooled[cache.index[sha(t)][0]].astype(np.float32)
            norm_cls[t] = v / (np.linalg.norm(v) + 1e-6)
        return norm_cls[t]

    slot_line_cache: dict[str, tuple[np.ndarray, list[int], list[np.ndarray], list[np.ndarray], list[str]]] = {}

    def slot_lines(text: str):
        if text not in slot_line_cache:
            T = get_toks(text)
            lid = line_ids(text)
            assert len(lid) == len(T), (len(lid), len(T))
            lines = [int(l) for l in np.unique(lid) if l >= 0]
            raw_lines = text.split("\n")
            line_toks = [T[lid == l] for l in lines]
            line_means = [m.mean(axis=0) for m in line_toks]
            line_strs = [raw_lines[l].lower() if l < len(raw_lines) else "" for l in lines]
            slot_line_cache[text] = (T, lines, line_toks, line_means, line_strs)
        return slot_line_cache[text]

    for i in range(B):
        ovs = [get_cls(t) for t in b.option_texts[i]]
        Qt = get_toks(b.question_texts[i])[1:-1]
        if len(Qt) == 0:
            Qt = get_toks(b.question_texts[i])
        for j, name in enumerate(focus_slots):
            text = b.slot_texts[i][slot_names.index(name)]
            if text is None:
                continue
            T, lines, line_toks, line_means, line_strs = slot_lines(text)
            if not lines:
                continue
            sim_qt = Qt @ T.T
            lid = line_ids(text)
            scores = np.array([sim_qt[:, lid == l].max(axis=1).mean() for l in lines], dtype=np.float32)
            if not soft:
                best_idx = int(np.argmax(scores))
                extra_q[i, j] = float(scores[best_idx])
                L = line_toks[best_idx]
                line = line_strs[best_idx]
                line_sp = line.replace("_", " ")
                for k, o in enumerate(ovs):
                    so = L @ o
                    oid, otext = b.option_ids[i][k].lower(), b.option_texts[i][k].lower()
                    extra_o[i, k, j * 4: j * 4 + 4] = (
                        so.max(), so.mean(), float(oid.replace("_", " ") in line_sp), float(otext in line),
                    )
            else:
                z = beta * (scores - scores.max())
                w = np.exp(z)
                w /= w.sum() + 1e-12
                extra_q[i, j] = float((w * scores).sum())
                v = np.zeros(cache.dim, dtype=np.float32)
                for wl, lm in zip(w, line_means):
                    v += wl * lm
                fvecs[i, j] = v / (np.linalg.norm(v) + 1e-6)
                fmask[i, j] = 1.0
                for k, o in enumerate(ovs):
                    oid_sp = b.option_ids[i][k].lower().replace("_", " ")
                    otext = b.option_texts[i][k].lower()
                    f_max = f_mean = f_id = f_txt = 0.0
                    for wl, L, ls in zip(w, line_toks, line_strs):
                        if wl < 1e-5:
                            continue
                        so = L @ o
                        f_max += wl * float(so.max())
                        f_mean += wl * float(so.mean())
                        if oid_sp in ls.replace("_", " "):
                            f_id += wl
                        if otext in ls:
                            f_txt += wl
                    extra_o[i, k, j * 4: j * 4 + 4] = (f_max, f_mean, f_id, f_txt)
    b.f_opt = np.concatenate([b.f_opt, extra_o], axis=-1)
    b.f_q = np.concatenate([b.f_q, extra_q], axis=-1)
    if soft:
        b.focus_vecs = fvecs
        b.focus_mask = fmask
