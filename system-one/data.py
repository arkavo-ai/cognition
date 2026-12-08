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
STATIC = {"world", "persona"}
PRIMITIVES = {"noul": 0, "choice": 1, "score": 2}
MAX_OPTIONS = 12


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
         static_only: bool = False) -> Batch:
    """One row per question. With targets, only eligible questions that have a distribution are kept."""
    tmap = {}
    if targets:
        for line in targets.read_text().splitlines():
            row = json.loads(line)
            for t in row["targets"]:
                if t["eligible"] and t["distribution_bp"]:
                    tmap[(row["request_id"], t["key"])] = t
    rows = []
    for line in requests.read_text().splitlines():
        r = json.loads(line)
        by_slot = {s["slot"]: s["text"] for s in r["observation"]["slots"]}
        if static_only:
            by_slot = {k: v for k, v in by_slot.items() if k in STATIC}
        for q in r["questions"]:
            t = tmap.get((r["request_id"], q["key"])) if targets else None
            if targets and t is None:
                continue
            opts = options_of(q)
            if len(opts) > MAX_OPTIONS:
                raise SystemExit(f"{q['key']} has {len(opts)} options; raise MAX_OPTIONS")
            rows.append((r["request_id"], by_slot, q, opts, t, r["subject"]["id"]))
    B, S, K, D = len(rows), len(SLOTS), MAX_OPTIONS, cache.dim
    out = Batch(np.zeros((B, S, D), np.float32), np.zeros((B, S), np.float32), np.zeros((B, D), np.float32),
                np.zeros((B, K, D), np.float32), np.zeros((B, K), np.float32), np.zeros(B, np.int32),
                np.zeros(B, np.int32), np.zeros((B, K), np.float32), [], [], [], [], [], [], [])
    for i, (rid, by_slot, q, opts, t, who) in enumerate(rows):
        out.principals.append(who)
        out.option_texts.append([text for _, text in opts] if q["primitive"] != "noul" else [])
        out.question_texts.append(q["text"])
        for j, name in enumerate(SLOTS):
            if name in by_slot:
                out.slots[i, j] = cache.vec(by_slot[name])
                out.slot_mask[i, j] = 1
        out.question[i] = cache.vec(q["text"])
        out.primitive[i] = PRIMITIVES[q["primitive"]]
        out.key[i] = keys.setdefault(catalog_key(q["key"]), len(keys))
        for k, (oid, text) in enumerate(opts):
            out.option_mask[i, k] = 1
            if q["primitive"] != "noul":
                out.options[i, k] = cache.vec(text)
        if t is not None:
            assert t["options"] == [o for o, _ in opts], (rid, q["key"])
            out.target[i, : len(opts)] = np.array(t["distribution_bp"], np.float32) / 10000
        out.request_ids.append(rid)
        out.question_keys.append(q["key"])
        out.option_ids.append([o for o, _ in opts])
        out.slot_texts.append([by_slot.get(n) for n in SLOTS])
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

    S, K = len(SLOTS), MAX_OPTIONS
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
_line_ids: dict[str, np.ndarray] = {}


def line_ids(text: str) -> np.ndarray:
    """Line number of every token of `text` as encoded (with <s> and </s>, which get -1)."""
    if text not in _line_ids:
        from tokenizers import Tokenizer
        global _tok
        if "_tok" not in globals():
            snap = pathlib.Path.home() / ".cache/huggingface/hub/models--ibm-granite--granite-embedding-30m-english/snapshots/9b5b096411652ec1189c68fcfb90d0a82c5b45af"
            _tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        enc = _tok.encode(text)
        starts = np.array([text.count("\n", 0, a) if b > a else -1 for a, b in enc.offsets])
        _line_ids[text] = starts
    return _line_ids[text]


def add_focus(b: Batch, cache: Cache) -> None:
    """Question-focused line features, appended to f_opt and f_q.

    In each dynamic slot, the focus line is the line that best matches the question by late interaction. Each
    option is scored against that line's tokens (max and mean cosine), and the question gets the focus score itself.
    This lets a question about one goal read that goal's line, which slot-wide pooling averages away.
    """
    extra_o = np.zeros((len(b.primitive), MAX_OPTIONS, len(FOCUS_SLOTS) * 4), np.float32)
    extra_q = np.zeros((len(b.primitive), len(FOCUS_SLOTS)), np.float32)
    for i in range(len(b.primitive)):
        qv = cache.pooled[cache.index[sha(b.question_texts[i])][0]].astype(np.float32)
        qv /= np.linalg.norm(qv) + 1e-6
        ovs = []
        for t in b.option_texts[i]:
            v = cache.pooled[cache.index[sha(t)][0]].astype(np.float32)
            ovs.append(v / (np.linalg.norm(v) + 1e-6))
        for j, name in enumerate(FOCUS_SLOTS):
            text = b.slot_texts[i][SLOTS.index(name)]
            if text is None:
                continue
            T = cache.toks(text)
            T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
            lid = line_ids(text)
            assert len(lid) == len(T), (len(lid), len(T))
            # Late interaction: each question token takes its best match in the line; the line's score is the mean.
            # (Mean similarity to the question vector favours short header lines.)
            Qt = cache.toks(b.question_texts[i])[1:-1]
            Qt = Qt / (np.linalg.norm(Qt, axis=1, keepdims=True) + 1e-6)
            sim_qt = Qt @ T.T                                       # [question tokens, slot tokens]
            lines = [l for l in np.unique(lid) if l >= 0]
            scores = [sim_qt[:, lid == l].max(axis=1).mean() for l in lines]
            best = lines[int(np.argmax(scores))]
            extra_q[i, j] = max(scores)
            L = T[lid == best]
            line = text.split("\n")[best].lower()
            for k, o in enumerate(ovs):
                so = L @ o
                # Exact match of the option's id or text in the focus line (a standard reading-comprehension cue).
                oid, otext = b.option_ids[i][k].lower(), b.option_texts[i][k].lower()
                extra_o[i, k, j * 4: j * 4 + 4] = (so.max(), so.mean(), float(oid.replace("_", " ") in line.replace("_", " ")),
                                                   float(otext in line))
    b.f_opt = np.concatenate([b.f_opt, extra_o], axis=-1)
    b.f_q = np.concatenate([b.f_q, extra_q], axis=-1)
