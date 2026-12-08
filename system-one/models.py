"""System One candidates. Each maps a batch to [B, K] option logits; Noul questions use column 0 as "yes"."""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

N_SLOTS = 5


class Heads(nn.Module):
    """Choice and Score score each option by its text embedding against the decision state; Noul is one logit."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.option = nn.Linear(dim, hidden)
        self.option_bias = nn.Linear(dim, 1)
        self.noul = nn.Linear(hidden, 1)
        self.scale = 1 / math.sqrt(hidden)

    def __call__(self, z: mx.array, x: dict) -> mx.array:
        o = self.option(x["options"])                                     # [B, K, H]
        opt_logits = (o @ z[..., None]).squeeze(-1) * self.scale + self.option_bias(x["options"]).squeeze(-1)
        yes = self.noul(z)                                                # [B, 1]
        noul_logits = mx.concatenate([yes, mx.zeros((z.shape[0], opt_logits.shape[1] - 1))], axis=1)
        return mx.where((x["primitive"] == 0)[:, None], noul_logits, opt_logits)


class MLP(nn.Module):
    """Baseline: pooled slot vectors, concatenated, through an MLP conditioned on the question."""

    def __init__(self, dim: int, hidden: int, keys: int, dropout: float, **_):
        super().__init__()
        self.situation = nn.Sequential(nn.Linear(N_SLOTS * dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.question = nn.Linear(dim, hidden)
        self.key = nn.Embedding(keys, hidden)
        self.mix = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden))
        self.heads = Heads(dim, hidden)

    def __call__(self, x: dict) -> mx.array:
        b = x["slots"].shape[0]
        h = self.situation((x["slots"] * x["slot_mask"][..., None]).reshape(b, -1))
        q = self.question(x["question"]) + self.key(x["key"])
        return self.heads(self.mix(mx.concatenate([h, q, h * q], axis=-1)), x)


class Core(nn.Module):
    """Typed-slot cross-attention + recurrent core (plan §4.1), over pooled slot vectors.

    Each slot vector gets a learned slot-type embedding. A small set of learned queries, plus one query built from the
    question, attend over the typed slots for a few rounds; a GRU cell carries the decision state between rounds and,
    at run time, between ticks (T = 1 in this week's data, so the state starts at zero).
    """

    def __init__(self, dim: int, hidden: int, keys: int, dropout: float, rounds: int = 2, queries: int = 4,
                 heads: int = 4, **_):
        super().__init__()
        self.inp = nn.Linear(dim, hidden)
        self.slot_type = nn.Embedding(N_SLOTS, hidden)
        self.question = nn.Linear(dim, hidden)
        self.key = nn.Embedding(keys, hidden)
        self.queries = mx.random.normal((queries, hidden)) * 0.02
        self.attn = [nn.MultiHeadAttention(hidden, heads) for _ in range(rounds)]
        self.self_attn = [nn.MultiHeadAttention(hidden, heads) for _ in range(rounds)]
        self.norm_q = [nn.LayerNorm(hidden) for _ in range(rounds)]
        self.norm_s = [nn.LayerNorm(hidden) for _ in range(rounds)]
        self.norm_kv = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.heads = Heads(dim, hidden)
        self.hidden = hidden

    def __call__(self, x: dict, state: mx.array | None = None) -> mx.array:
        b = x["slots"].shape[0]
        kv = self.norm_kv(self.inp(x["slots"]) + self.slot_type(mx.arange(N_SLOTS))[None])
        mask = mx.where(x["slot_mask"] > 0, 0.0, -1e9)[:, None, None, :]   # [B, 1, 1, S]
        q_vec = self.question(x["question"]) + self.key(x["key"])           # [B, H]
        q = mx.concatenate([q_vec[:, None], mx.broadcast_to(self.queries[None], (b,) + self.queries.shape)], axis=1)
        h = state if state is not None else mx.zeros((b, self.hidden))
        for attn, self_attn, norm, norm_s in zip(self.attn, self.self_attn, self.norm_q, self.norm_s):
            q = q + self.drop(attn(norm(q), kv, kv, mask=mask))
            # The learned queries reach the question query only through this self-attention.
            qs = norm_s(q)
            # An explicit (all-zero) mask selects MLX's full attention kernel, which has a backward pass at this length.
            q = q + self.drop(self_attn(qs, qs, qs, mask=mx.zeros((1, 1, q.shape[1], q.shape[1]))))
            h = self.gru(q[:, :1], hidden=h)[:, -1]                          # recurrent decision state
        return self.heads(self.out(mx.concatenate([h, q[:, 0]], axis=-1)), x)


class Sim(nn.Module):
    """Similarity features (data.add_similarity) through a small key-conditioned interaction, plus option bias.

    Tests whether the encoder's own text-to-text geometry, used directly, carries the situational signal that a
    randomly initialised bilinear head could not recover from 818 situations.
    """

    def __init__(self, dim: int, hidden: int, keys: int, dropout: float, f_opt: int = 16, f_q: int = 15, rank: int = 32, **_):
        super().__init__()
        self.f = nn.Linear(f_opt, rank)
        self.key = nn.Embedding(keys, rank)
        self.out = nn.Linear(rank, 1)
        self.option_bias = nn.Linear(dim, 1)
        self.qf = nn.Linear(f_q, rank)
        self.qkey = nn.Embedding(keys, rank)
        self.qout = nn.Linear(rank, 1)
        self.noul_bias = nn.Embedding(keys, 1)
        self.drop = nn.Dropout(dropout)

    def __call__(self, x: dict) -> mx.array:
        g = self.drop(nn.gelu(self.f(x["f_opt"])))                                  # [B, K, R]
        opt = (g * self.key(x["key"])[:, None]).sum(-1) + self.out(g).squeeze(-1) + self.option_bias(x["options"]).squeeze(-1)
        gq = self.drop(nn.gelu(self.qf(x["f_q"])))                                  # [B, R]
        yes = (gq * self.qkey(x["key"])).sum(-1, keepdims=True) + self.qout(gq) + self.noul_bias(x["key"])
        noul = mx.concatenate([yes, mx.zeros((yes.shape[0], opt.shape[1] - 1))], axis=1)
        return mx.where((x["primitive"] == 0)[:, None], noul, opt)


class SimQ(nn.Module):
    """`Sim` conditioned on the question's text instead of a key id, with an ordinal Score head.

    Every key-specific weight is a function of the (standardised) question vector, so a question never seen in
    training, such as every new-role key, still gets an answer. Score is one scalar per situation with cutpoints
    derived from the question (cumulative logit), because level names carry no similarity signal.
    """

    def __init__(self, dim: int, hidden: int, keys: int, dropout: float, f_opt: int = 16, f_q: int = 15, rank: int = 32,
                 max_options: int = 12, ordinal: bool = True, **_):
        super().__init__()
        self.f = nn.Linear(f_opt, rank)
        self.qw = nn.Linear(dim, rank)          # question -> option-feature weighting
        self.out = nn.Linear(rank, 1)
        self.option_bias = nn.Linear(dim, 1)
        self.qf = nn.Linear(f_q, rank)
        self.qw2 = nn.Linear(dim, rank)         # question -> situation-feature weighting (Noul, Score)
        self.qout = nn.Linear(rank, 1)
        self.noul_bias = nn.Linear(dim, 1)
        self.cut0 = nn.Linear(dim, 1)
        self.cut_gaps = nn.Linear(dim, max_options - 1)
        self.drop = nn.Dropout(dropout)
        self.ordinal = ordinal

    def __call__(self, x: dict) -> mx.array:
        q = x["question"]
        g = self.drop(nn.gelu(self.f(x["f_opt"])))
        opt = (g * self.qw(q)[:, None]).sum(-1) + self.out(g).squeeze(-1) + self.option_bias(x["options"]).squeeze(-1)
        gq = self.drop(nn.gelu(self.qf(x["f_q"])))
        sit = (gq * self.qw2(q)).sum(-1, keepdims=True) + self.qout(gq)               # [B, 1]
        k = opt.shape[1]
        noul = mx.concatenate([sit + self.noul_bias(q), mx.zeros((sit.shape[0], k - 1))], axis=1)
        out = mx.where((x["primitive"] == 0)[:, None], noul, opt)
        if not self.ordinal:
            return out
        # Cumulative logit: P(level <= j) = sigmoid(c_j - s), with increasing cutpoints c_j from the question.
        cuts = self.cut0(q) + mx.cumsum(nn.softplus(self.cut_gaps(q)), axis=1)        # [B, K-1]
        levels = x["option_mask"].sum(-1, keepdims=True)                                 # [B, 1]
        j = mx.arange(k)[None]
        cdf = mx.sigmoid(mx.concatenate([cuts, mx.zeros((cuts.shape[0], 1))], axis=1) - sit)
        cdf = mx.where(j >= levels - 1, 1.0, cdf)
        pmf = cdf - mx.concatenate([mx.zeros((cdf.shape[0], 1)), cdf[:, :-1]], axis=1)
        score = mx.log(mx.maximum(pmf, 1e-6))
        return mx.where((x["primitive"] == 2)[:, None], score, out)


def build(name: str, **kw) -> nn.Module:
    if name == "simq-flat":
        return SimQ(ordinal=False, **kw)
    return {"mlp": MLP, "core": Core, "sim": Sim, "simq": SimQ}[name](**kw)
