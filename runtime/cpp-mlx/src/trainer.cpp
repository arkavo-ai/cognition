#include "trainer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "encoder.hpp"
#include "json.hpp"
#include "mlx/mlx.h"
#include "system_one.hpp"
#include "tokenizer.hpp"

namespace mx = mlx::core;
namespace fs = std::filesystem;

namespace s1 {

namespace {

std::vector<Json> load_jsonl(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open JSONL: " + path);
  std::vector<Json> out;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    bool all_ws = true;
    for (char c : line) {
      if (c != ' ' && c != '\t' && c != '\r') { all_ws = false; break; }
    }
    if (!all_ws) out.push_back(Json::parse(line));
  }
  return out;
}

std::string to_lower(const std::string& s) {
  std::string out = s;
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string replace_underscores(std::string s) {
  for (char& c : s) if (c == '_') c = ' ';
  return s;
}

std::vector<std::string> split_lines(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t nl = s.find('\n', start);
    if (nl == std::string::npos) { out.push_back(s.substr(start)); break; }
    out.push_back(s.substr(start, nl - start));
    start = nl + 1;
  }
  return out;
}

inline float dot384(const float* a, const float* b) {
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int i = 0; i < 384; i += 4) {
    a0 += a[i] * b[i];
    a1 += a[i + 1] * b[i + 1];
    a2 += a[i + 2] * b[i + 2];
    a3 += a[i + 3] * b[i + 3];
  }
  return (a0 + a1) + (a2 + a3);
}

mx::array gelu_exact(const mx::array& x) {
  static constexpr float INV_SQRT2 = 0.70710678118654752440f;
  return mx::multiply(mx::multiply(x, mx::array(0.5f)),
                      mx::add(mx::array(1.0f), mx::erf(mx::multiply(x, mx::array(INV_SQRT2)))));
}

mx::array apply_dropout(const mx::array& x, float p, bool training) {
  if (!training || p <= 0.0f) return x;
  mx::array keep = mx::random::bernoulli(mx::array(1.0f - p), x.shape());
  return mx::multiply(mx::where(keep, x, mx::array(0.0f)), mx::array(1.0f / (1.0f - p)));
}

struct CachedText {
  std::vector<float> cls;     // [384]
  std::vector<float> tokens;  // [T * 384]
  std::vector<int32_t> lines; // [T]
  int T = 0;
};

struct Dataset {
  int N = 0;
  int K = SystemOne::MAX_OPTIONS;
  int D = SystemOne::DIM;
  int f_opt_dim = 16;
  int f_q_dim = 15;

  std::vector<float> options;     // [N, K, D]
  std::vector<float> option_mask; // [N, K]
  std::vector<float> real_mask;   // [N, K] (option_mask & primitive != 0)
  std::vector<float> f_opt;       // [N, K, f_opt_dim]
  std::vector<float> f_q;         // [N, f_q_dim]
  std::vector<float> target;      // [N, K]
  std::vector<int32_t> primitive; // [N]
  std::vector<int32_t> key_id;    // [N]
  // Keep slots/questions for exact mu/sd parity with train.py.
  std::vector<float> all_embed_rows; // flattened [M, D] of present slots + questions + real options
};

struct SplitRow {
  std::unordered_map<std::string, std::string> by_slot;
  std::string q_key;
  std::string q_text;
  int32_t prim_id;
  int32_t key_id;
  std::vector<OptionSpec> opts;
  std::vector<float> target_probs;
};

std::vector<SplitRow> parse_split(
    const std::string& req_path,
    const std::string& tgt_path,
    std::unordered_map<std::string, int32_t>& key_map) {
  auto reqs = load_jsonl(req_path);
  auto tgts = load_jsonl(tgt_path);

  std::map<std::pair<std::string, std::string>, Json> tmap;
  for (const auto& row : tgts) {
    const std::string& rid = row.at("request_id").as_string();
    for (const auto& t : row.at("targets").as_array()) {
      if (t.at("eligible").as_bool() && t.contains("distribution_bp") && t.at("distribution_bp").is_array()) {
        tmap.emplace(std::make_pair(rid, t.at("key").as_string()), t);
      }
    }
  }

  std::vector<SplitRow> rows;
  for (const auto& r : reqs) {
    const std::string& rid = r.at("request_id").as_string();
    std::unordered_map<std::string, std::string> by_slot;
    for (const auto& s : r.at("observation").at("slots").as_array()) {
      by_slot[s.at("slot").as_string()] = s.at("text").as_string();
    }
    for (const auto& q : r.at("questions").as_array()) {
      const std::string& qk = q.at("key").as_string();
      auto it = tmap.find({rid, qk});
      if (it == tmap.end()) continue;

      const std::string& ps = q.at("primitive").as_string();
      int32_t pid = (ps == "noul") ? 0 : (ps == "choice" ? 1 : 2);
      std::string ck = SystemOne::catalog_key(qk);
      auto kit = key_map.find(ck);
      int32_t kid = 0;
      if (kit == key_map.end()) {
        kid = static_cast<int32_t>(key_map.size());
        key_map[ck] = kid;
      } else {
        kid = kit->second;
      }

      auto opts = SystemOne::options_of(q);
      if (static_cast<int>(opts.size()) > SystemOne::MAX_OPTIONS) {
        throw std::runtime_error("Too many options for request " + rid + " key " + qk +
                                 ": " + std::to_string(opts.size()));
      }
      std::vector<float> probs;
      for (const auto& bp : it->second.at("distribution_bp").as_array()) {
        probs.push_back(static_cast<float>(bp.as_double()) / 10000.0f);
      }
      if (probs.size() != opts.size()) {
        throw std::runtime_error("distribution_bp length mismatch for request " + rid +
                                 " key " + qk + ": got " + std::to_string(probs.size()) +
                                 ", expected " + std::to_string(opts.size()));
      }
      rows.push_back({by_slot, qk, q.at("text").as_string(), pid, kid, std::move(opts), std::move(probs)});
    }
  }
  return rows;
}

std::unordered_map<std::string, CachedText> encode_all_unique(
    const RobertaTokenizer& tok,
    const GraniteEncoder& enc,
    const std::vector<std::string>& unique_texts) {
  // Sort by string length for tight padding batches.
  std::vector<std::string> sorted = unique_texts;
  std::sort(sorted.begin(), sorted.end(), [](const std::string& a, const std::string& b) {
    return a.size() < b.size();
  });

  std::unordered_map<std::string, CachedText> cache;
  cache.reserve(sorted.size() * 2);

  constexpr size_t BATCH = 32;
  for (size_t i = 0; i < sorted.size(); i += BATCH) {
    size_t end = std::min(sorted.size(), i + BATCH);
    std::vector<Tokenized> toks;
    std::vector<std::vector<int32_t>> ids;
    toks.reserve(end - i);
    ids.reserve(end - i);
    for (size_t j = i; j < end; ++j) {
      toks.push_back(tok.encode(sorted[j]));
      ids.push_back(toks.back().ids);
    }

    auto [h_raw, mask] = enc.encode_batch(ids);
    (void)mask;
    mx::array h_f32 = mx::astype(h_raw, mx::float32);
    mx::array norms = mx::sqrt(mx::sum(mx::multiply(h_f32, h_f32), -1, true));
    mx::array h_norm = mx::divide(h_f32, mx::add(norms, mx::array(1e-6f)));
    mx::array cls_raw = mx::squeeze(mx::slice(h_f32, {0, 0, 0}, {h_f32.shape(0), 1, 384}), 1);
    mx::array cls_norm = mx::divide(cls_raw, mx::add(mx::sqrt(mx::sum(mx::multiply(cls_raw, cls_raw), -1, true)), mx::array(1e-6f)));
    mx::eval({h_norm, cls_norm});

    const float* hp = h_norm.data<float>();
    const float* cp = cls_norm.data<float>();
    const int max_t = h_norm.shape(1);
    for (size_t j = 0; j < end - i; ++j) {
      int T = static_cast<int>(toks[j].ids.size());
      CachedText ct;
      ct.T = T;
      ct.lines = std::move(toks[j].lines);
      ct.cls.assign(cp + j * 384, cp + (j + 1) * 384);
      ct.tokens.resize(static_cast<size_t>(T) * 384);
      std::memcpy(ct.tokens.data(), hp + (j * static_cast<size_t>(max_t)) * 384,
                  static_cast<size_t>(T) * 384 * sizeof(float));
      cache.emplace(sorted[i + j], std::move(ct));
    }
  }
  return cache;
}

Dataset build_dataset(
    const std::vector<SplitRow>& rows,
    const std::unordered_map<std::string, CachedText>& cache,
    const std::vector<std::string>& slots,
    const std::vector<std::string>& focus_slots,
    bool use_focus,
    bool collect_embed_stats) {
  Dataset ds;
  ds.N = static_cast<int>(rows.size());
  const int S = static_cast<int>(slots.size());
  const int F = static_cast<int>(focus_slots.size());
  const int base_o = S * 3 + 1;
  const int base_q = S * 3;
  ds.f_opt_dim = use_focus ? (base_o + F * 4) : base_o;
  ds.f_q_dim = use_focus ? (base_q + F) : base_q;

  ds.options.assign(static_cast<size_t>(ds.N) * ds.K * ds.D, 0.0f);
  ds.option_mask.assign(static_cast<size_t>(ds.N) * ds.K, 0.0f);
  ds.real_mask.assign(static_cast<size_t>(ds.N) * ds.K, 0.0f);
  ds.f_opt.assign(static_cast<size_t>(ds.N) * ds.K * ds.f_opt_dim, 0.0f);
  ds.f_q.assign(static_cast<size_t>(ds.N) * ds.f_q_dim, 0.0f);
  ds.target.assign(static_cast<size_t>(ds.N) * ds.K, 0.0f);
  ds.primitive.resize(ds.N);
  ds.key_id.resize(ds.N);

  for (int i = 0; i < ds.N; ++i) {
    const auto& r = rows[i];
    ds.primitive[i] = r.prim_id;
    ds.key_id[i] = r.key_id;
    const CachedText& qe = cache.at(r.q_text);
    const float* qv = qe.cls.data();

    if (collect_embed_stats) {
      ds.all_embed_rows.insert(ds.all_embed_rows.end(), qe.cls.begin(), qe.cls.end());
    }

    for (size_t k = 0; k < r.opts.size(); ++k) {
      ds.option_mask[static_cast<size_t>(i) * ds.K + k] = 1.0f;
      ds.target[static_cast<size_t>(i) * ds.K + k] = r.target_probs[k];
      if (r.prim_id != 0) {
        ds.real_mask[static_cast<size_t>(i) * ds.K + k] = 1.0f;
        const CachedText& oe = cache.at(r.opts[k].text);
        std::memcpy(ds.options.data() + (static_cast<size_t>(i) * ds.K + k) * ds.D,
                    oe.cls.data(), ds.D * sizeof(float));
        if (collect_embed_stats) {
          ds.all_embed_rows.insert(ds.all_embed_rows.end(), oe.cls.begin(), oe.cls.end());
        }
        ds.f_opt[(static_cast<size_t>(i) * ds.K + k) * ds.f_opt_dim + S * 3] = dot384(oe.cls.data(), qv);
      }
    }

    for (int j = 0; j < S; ++j) {
      auto sit = r.by_slot.find(slots[j]);
      if (sit == r.by_slot.end()) continue;
      const CachedText& se = cache.at(sit->second);
      if (collect_embed_stats) {
        ds.all_embed_rows.insert(ds.all_embed_rows.end(), se.cls.begin(), se.cls.end());
      }
      const float* sc = se.cls.data();
      const float* st = se.tokens.data();
      const int T = se.T;

      float q_cls = dot384(qv, sc);
      float q_max = -std::numeric_limits<float>::infinity();
      float q_sum = 0.0f;
      for (int t = 0; t < T; ++t) {
        float d = dot384(qv, st + static_cast<size_t>(t) * 384);
        if (d > q_max) q_max = d;
        q_sum += d;
      }
      ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + j * 3 + 0] = q_cls;
      ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + j * 3 + 1] = q_max;
      ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + j * 3 + 2] = q_sum / static_cast<float>(T);

      if (r.prim_id != 0) {
        for (size_t k = 0; k < r.opts.size(); ++k) {
          const float* ov = cache.at(r.opts[k].text).cls.data();
          float o_cls = dot384(ov, sc);
          float o_max = -std::numeric_limits<float>::infinity();
          float o_sum = 0.0f;
          for (int t = 0; t < T; ++t) {
            float d = dot384(ov, st + static_cast<size_t>(t) * 384);
            if (d > o_max) o_max = d;
            o_sum += d;
          }
          float* fo = ds.f_opt.data() + (static_cast<size_t>(i) * ds.K + k) * ds.f_opt_dim;
          fo[j * 3 + 0] = o_cls;
          fo[j * 3 + 1] = o_max;
          fo[j * 3 + 2] = o_sum / static_cast<float>(T);
        }
      }
    }

    if (use_focus) {
      const int Tq = std::max(0, qe.T - 2);
      if (Tq > 0) {
        for (int j = 0; j < F; ++j) {
          auto sit = r.by_slot.find(focus_slots[j]);
          if (sit == r.by_slot.end()) continue;
          const CachedText& se = cache.at(sit->second);
          const float* st = se.tokens.data();
          const int T = se.T;
          std::map<int32_t, std::vector<int>> line_tokens;
          for (int t = 0; t < T; ++t) {
            if (se.lines[t] >= 0) line_tokens[se.lines[t]].push_back(t);
          }
          if (line_tokens.empty()) continue;

          std::vector<float> sim_qt(static_cast<size_t>(Tq) * T);
          for (int qr = 0; qr < Tq; ++qr) {
            const float* qrow = qe.tokens.data() + static_cast<size_t>(qr + 1) * 384;
            float* srow = sim_qt.data() + static_cast<size_t>(qr) * T;
            for (int c = 0; c < T; ++c) srow[c] = dot384(qrow, st + static_cast<size_t>(c) * 384);
          }

          int32_t best_line = line_tokens.begin()->first;
          float best_score = -std::numeric_limits<float>::infinity();
          for (const auto& [lid, cols] : line_tokens) {
            float sum_max = 0.0f;
            for (int qr = 0; qr < Tq; ++qr) {
              const float* srow = sim_qt.data() + static_cast<size_t>(qr) * T;
              float m = -std::numeric_limits<float>::infinity();
              for (int c : cols) if (srow[c] > m) m = srow[c];
              sum_max += m;
            }
            float sc = sum_max / static_cast<float>(Tq);
            if (sc > best_score) { best_score = sc; best_line = lid; }
          }
          ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + base_q + j] = best_score;

          if (r.prim_id == 0) continue;
          const auto& cols = line_tokens.at(best_line);
          auto text_lines = split_lines(sit->second);
          std::string line_lower = (best_line >= 0 && static_cast<size_t>(best_line) < text_lines.size())
                                       ? to_lower(text_lines[best_line])
                                       : "";
          std::string line_spaced = replace_underscores(line_lower);
          for (size_t k = 0; k < r.opts.size(); ++k) {
            const float* ov = cache.at(r.opts[k].text).cls.data();
            float lmax = -std::numeric_limits<float>::infinity();
            float lsum = 0.0f;
            for (int c : cols) {
              float d = dot384(ov, st + static_cast<size_t>(c) * 384);
              if (d > lmax) lmax = d;
              lsum += d;
            }
            float lmean = lsum / static_cast<float>(cols.size());
            float id_hit = (line_spaced.find(replace_underscores(to_lower(r.opts[k].id))) != std::string::npos) ? 1.0f : 0.0f;
            float text_hit = (line_lower.find(to_lower(r.opts[k].text)) != std::string::npos) ? 1.0f : 0.0f;
            float* fo = ds.f_opt.data() + (static_cast<size_t>(i) * ds.K + k) * ds.f_opt_dim;
            fo[base_o + j * 4 + 0] = lmax;
            fo[base_o + j * 4 + 1] = lmean;
            fo[base_o + j * 4 + 2] = id_hit;
            fo[base_o + j * 4 + 3] = text_hit;
          }
        }
      }
    }
  }
  return ds;
}

// Forward pass of Sim over parameter vector (13 arrays) for MLX value_and_grad.
// Params: 0:f_w, 1:f_b, 2:key_w, 3:out_w, 4:out_b, 5:opt_bias_w, 6:opt_bias_b,
//         7:qf_w, 8:qf_b, 9:qkey_w, 10:qout_w, 11:qout_b, 12:noul_bias_w
mx::array sim_log_probs(
    const std::vector<mx::array>& p,
    const mx::array& options,
    const mx::array& f_opt,
    const mx::array& f_q,
    const mx::array& omask,
    const mx::array& prim,
    const mx::array& key_ids,
    float dropout,
    bool training) {
  const int b = f_opt.shape(0);
  const int k = f_opt.shape(1);

  mx::array g = apply_dropout(gelu_exact(mx::add(mx::matmul(f_opt, mx::transpose(p[0])), p[1])), dropout, training);
  mx::array k_emb = mx::expand_dims(mx::take(p[2], key_ids, 0), 1);
  mx::array opt = mx::add(
      mx::add(mx::sum(mx::multiply(g, k_emb), -1),
              mx::squeeze(mx::add(mx::matmul(g, mx::transpose(p[3])), p[4]), -1)),
      mx::squeeze(mx::add(mx::matmul(options, mx::transpose(p[5])), p[6]), -1));

  mx::array gq = apply_dropout(gelu_exact(mx::add(mx::matmul(f_q, mx::transpose(p[7])), p[8])), dropout, training);
  mx::array qk_emb = mx::take(p[9], key_ids, 0);
  mx::array yes = mx::add(
      mx::add(mx::sum(mx::multiply(gq, qk_emb), -1, true),
              mx::add(mx::matmul(gq, mx::transpose(p[10])), p[11])),
      mx::take(p[12], key_ids, 0));
  mx::array noul = mx::concatenate({yes, mx::zeros({b, k - 1}, mx::float32)}, 1);

  mx::array logits = mx::where(mx::expand_dims(mx::equal(prim, mx::array(0, mx::int32)), 1), noul, opt);
  logits = mx::where(mx::greater(omask, mx::array(0.0f)), logits, mx::array(-1e9f));
  return mx::subtract(logits, mx::logsumexp(logits, -1, true));
}

struct EvalStats {
  double noul_nll = 0, choice_nll = 0, score_nll = 0;
  double noul_agree = 0, choice_agree = 0, score_agree = 0;
  double select = 0, nll = 0;
};

EvalStats evaluate_split(const std::vector<mx::array>& params, const Dataset& ds) {
  mx::array options(ds.options.data(), {ds.N, ds.K, ds.D}, mx::float32);
  mx::array f_opt(ds.f_opt.data(), {ds.N, ds.K, ds.f_opt_dim}, mx::float32);
  mx::array f_q(ds.f_q.data(), {ds.N, ds.f_q_dim}, mx::float32);
  mx::array omask(ds.option_mask.data(), {ds.N, ds.K}, mx::float32);
  mx::array prim(ds.primitive.data(), {ds.N}, mx::int32);
  mx::array key_ids(ds.key_id.data(), {ds.N}, mx::int32);

  mx::array lp = sim_log_probs(params, options, f_opt, f_q, omask, prim, key_ids, 0.0f, false);
  mx::eval(lp);
  const float* lpp = lp.data<float>();

  double nll_sum[3] = {0, 0, 0};
  double agr_sum[3] = {0, 0, 0};
  int cnt[3] = {0, 0, 0};
  double tot_nll = 0;

  for (int i = 0; i < ds.N; ++i) {
    int pr = ds.primitive[i];
    double row_nll = 0.0;
    int pred_best = 0, tgt_best = 0;
    float pred_max = -1e30f, tgt_max = -1e30f;
    for (int k = 0; k < ds.K; ++k) {
      float lp_v = lpp[static_cast<size_t>(i) * ds.K + k];
      float tg_v = ds.target[static_cast<size_t>(i) * ds.K + k];
      row_nll -= static_cast<double>(tg_v) * static_cast<double>(lp_v);
      if (lp_v > pred_max) { pred_max = lp_v; pred_best = k; }
      if (tg_v > tgt_max) { tgt_max = tg_v; tgt_best = k; }
    }
    nll_sum[pr] += row_nll;
    agr_sum[pr] += (pred_best == tgt_best) ? 1.0 : 0.0;
    cnt[pr] += 1;
    tot_nll += row_nll;
  }

  EvalStats st;
  st.noul_nll = nll_sum[0] / std::max(1, cnt[0]);
  st.choice_nll = nll_sum[1] / std::max(1, cnt[1]);
  st.score_nll = nll_sum[2] / std::max(1, cnt[2]);
  st.noul_agree = agr_sum[0] / std::max(1, cnt[0]);
  st.choice_agree = agr_sum[1] / std::max(1, cnt[1]);
  st.score_agree = agr_sum[2] / std::max(1, cnt[2]);
  st.nll = tot_nll / std::max(1, ds.N);
  st.select = (st.noul_nll + st.choice_nll + st.score_nll) / 3.0;
  return st;
}

}  // namespace

int run_train(const TrainConfig& cfg) {
  auto t0 = std::chrono::steady_clock::now();
  mx::random::seed(cfg.seed);
  std::mt19937 rng(static_cast<uint32_t>(cfg.seed));

  std::string pdir = cfg.pack_dir;
  while (!pdir.empty() && pdir.back() == '/') pdir.pop_back();
  std::string ddir = cfg.data_dir;
  while (!ddir.empty() && ddir.back() == '/') ddir.pop_back();

  std::vector<std::string> slots = {"world", "persona", "journey", "memory", "context"};
  std::vector<std::string> focus_slots = {"journey", "memory", "context"};

  RobertaTokenizer tok;
  tok.load(pdir + "/tokenizer.json");
  GraniteEncoder enc;
  enc.load(pdir + "/encoder.safetensors", cfg.encoder_bits, mx::float16);

  std::unordered_map<std::string, int32_t> key_map;
  auto train_rows = parse_split(ddir + "/stage2-train.requests.jsonl", ddir + "/stage2-train.targets.jsonl", key_map);
  auto held_rows = parse_split(ddir + "/stage2-heldout.requests.jsonl", ddir + "/stage2-heldout.targets.jsonl", key_map);

  // Collect all unique texts and encode in MLX C++.
  std::unordered_map<std::string, bool> seen;
  std::vector<std::string> unique_texts;
  auto add_text = [&](const std::string& t) {
    if (!seen[t]) { seen[t] = true; unique_texts.push_back(t); }
  };
  for (const auto* split : {&train_rows, &held_rows}) {
    for (const auto& r : *split) {
      for (const auto& [_, txt] : r.by_slot) add_text(txt);
      add_text(r.q_text);
      if (r.prim_id != 0) for (const auto& o : r.opts) add_text(o.text);
    }
  }

  std::cout << "C++ MLX trainer: encoding " << unique_texts.size() << " unique texts (bits="
            << cfg.encoder_bits << ")...\n";
  auto cache = encode_all_unique(tok, enc, unique_texts);

  auto train_ds = build_dataset(train_rows, cache, slots, focus_slots, cfg.focus, true);
  auto held_ds = build_dataset(held_rows, cache, slots, focus_slots, cfg.focus, false);

  // Compute standardisation stats strictly on training split (matching train.py).
  std::vector<float> fm(train_ds.f_opt_dim, 0.0f), fs(train_ds.f_opt_dim, 0.0f);
  int opt_cnt = 0;
  for (int i = 0; i < train_ds.N; ++i) {
    for (int k = 0; k < train_ds.K; ++k) {
      if (train_ds.real_mask[static_cast<size_t>(i) * train_ds.K + k] > 0.0f) {
        const float* row = train_ds.f_opt.data() + (static_cast<size_t>(i) * train_ds.K + k) * train_ds.f_opt_dim;
        for (int f = 0; f < train_ds.f_opt_dim; ++f) fm[f] += row[f];
        ++opt_cnt;
      }
    }
  }
  for (int f = 0; f < train_ds.f_opt_dim; ++f) fm[f] /= static_cast<float>(opt_cnt);
  for (int i = 0; i < train_ds.N; ++i) {
    for (int k = 0; k < train_ds.K; ++k) {
      if (train_ds.real_mask[static_cast<size_t>(i) * train_ds.K + k] > 0.0f) {
        const float* row = train_ds.f_opt.data() + (static_cast<size_t>(i) * train_ds.K + k) * train_ds.f_opt_dim;
        for (int f = 0; f < train_ds.f_opt_dim; ++f) {
          float d = row[f] - fm[f];
          fs[f] += d * d;
        }
      }
    }
  }
  for (int f = 0; f < train_ds.f_opt_dim; ++f) fs[f] = std::max(std::sqrt(fs[f] / static_cast<float>(opt_cnt)), 0.05f);

  std::vector<float> qm(train_ds.f_q_dim, 0.0f), qs(train_ds.f_q_dim, 0.0f);
  int q_cnt = 0;
  for (int i = 0; i < train_ds.N; ++i) {
    if (train_ds.primitive[i] == 0) {
      const float* row = train_ds.f_q.data() + static_cast<size_t>(i) * train_ds.f_q_dim;
      for (int f = 0; f < train_ds.f_q_dim; ++f) qm[f] += row[f];
      ++q_cnt;
    }
  }
  for (int f = 0; f < train_ds.f_q_dim; ++f) qm[f] /= static_cast<float>(q_cnt);
  for (int i = 0; i < train_ds.N; ++i) {
    if (train_ds.primitive[i] == 0) {
      const float* row = train_ds.f_q.data() + static_cast<size_t>(i) * train_ds.f_q_dim;
      for (int f = 0; f < train_ds.f_q_dim; ++f) {
        float d = row[f] - qm[f];
        qs[f] += d * d;
      }
    }
  }
  for (int f = 0; f < train_ds.f_q_dim; ++f) qs[f] = std::max(std::sqrt(qs[f] / static_cast<float>(q_cnt)), 0.05f);

  // mu, sd over train slots + questions + real options.
  int emb_rows = static_cast<int>(train_ds.all_embed_rows.size() / 384);
  std::vector<float> mu(384, 0.0f), sd(384, 0.0f);
  for (int r = 0; r < emb_rows; ++r) {
    const float* p = train_ds.all_embed_rows.data() + static_cast<size_t>(r) * 384;
    for (int d = 0; d < 384; ++d) mu[d] += p[d];
  }
  for (int d = 0; d < 384; ++d) mu[d] /= static_cast<float>(emb_rows);
  for (int r = 0; r < emb_rows; ++r) {
    const float* p = train_ds.all_embed_rows.data() + static_cast<size_t>(r) * 384;
    for (int d = 0; d < 384; ++d) {
      float diff = p[d] - mu[d];
      sd[d] += diff * diff;
    }
  }
  for (int d = 0; d < 384; ++d) sd[d] = std::sqrt(sd[d] / static_cast<float>(emb_rows)) + 1e-6f;

  auto apply_norm = [&](Dataset& ds) {
    for (int i = 0; i < ds.N; ++i) {
      for (int f = 0; f < ds.f_q_dim; ++f) {
        float v = (ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + f] - qm[f]) / qs[f];
        ds.f_q[static_cast<size_t>(i) * ds.f_q_dim + f] = std::clamp(v, -8.0f, 8.0f);
      }
      for (int k = 0; k < ds.K; ++k) {
        bool real = ds.real_mask[static_cast<size_t>(i) * ds.K + k] > 0.0f;
        float* fo = ds.f_opt.data() + (static_cast<size_t>(i) * ds.K + k) * ds.f_opt_dim;
        float* op = ds.options.data() + (static_cast<size_t>(i) * ds.K + k) * ds.D;
        for (int f = 0; f < ds.f_opt_dim; ++f) {
          fo[f] = real ? std::clamp((fo[f] - fm[f]) / fs[f], -8.0f, 8.0f) : 0.0f;
        }
        for (int d = 0; d < ds.D; ++d) {
          op[d] = real ? ((op[d] - mu[d]) / sd[d]) : 0.0f;
        }
      }
    }
  };
  apply_norm(train_ds);
  apply_norm(held_ds);

  // Initialize Sim parameters (matching mlx.nn.Linear / Embedding uniform/normal init).
  const int keys_cap = static_cast<int>(key_map.size()) + 8;
  const int R = cfg.rank;
  const int FO = train_ds.f_opt_dim;
  const int FQ = train_ds.f_q_dim;
  auto init_linear_w = [&](int out_d, int in_d) {
    float s = std::sqrt(1.0f / static_cast<float>(in_d));
    return mx::random::uniform(mx::array(-s), mx::array(s), {out_d, in_d}, mx::float32);
  };
  auto init_linear_b = [&](int out_d, int in_d) {
    float s = std::sqrt(1.0f / static_cast<float>(in_d));
    return mx::random::uniform(mx::array(-s), mx::array(s), {out_d}, mx::float32);
  };
  auto init_emb = [&](int rows_n, int dims) {
    float s = std::sqrt(1.0f / static_cast<float>(dims));
    return mx::multiply(mx::random::normal({rows_n, dims}, mx::float32), mx::array(s));
  };

  std::vector<mx::array> params = {
      init_linear_w(R, FO),    // 0: f.weight
      init_linear_b(R, FO),    // 1: f.bias
      init_emb(keys_cap, R),   // 2: key.weight
      init_linear_w(1, R),     // 3: out.weight
      init_linear_b(1, R),     // 4: out.bias
      init_linear_w(1, 384),   // 5: option_bias.weight
      init_linear_b(1, 384),   // 6: option_bias.bias
      init_linear_w(R, FQ),    // 7: qf.weight
      init_linear_b(R, FQ),    // 8: qf.bias
      init_emb(keys_cap, R),   // 9: qkey.weight
      init_linear_w(1, R),     // 10: qout.weight
      init_linear_b(1, R),     // 11: qout.bias
      init_emb(keys_cap, 1),   // 12: noul_bias.weight
  };
  std::vector<int> argnums(params.size());
  std::iota(argnums.begin(), argnums.end(), 0);

  // AdamW state.
  std::vector<mx::array> m_state, v_state;
  size_t total_params = 0;
  for (const auto& p : params) {
    m_state.push_back(mx::zeros_like(p));
    v_state.push_back(mx::zeros_like(p));
    total_params += p.size();
  }
  mx::eval(params);
  mx::eval(m_state);
  mx::eval(v_state);

  std::vector<int> order(train_ds.N);
  std::iota(order.begin(), order.end(), 0);

  double best_select = std::numeric_limits<double>::infinity();
  int best_epoch = -1;
  EvalStats best_held;
  std::vector<mx::array> best_params;
  int step = 0;
  constexpr float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;

  // Pre-allocate batch staging buffers.
  std::vector<float> b_opt, b_fopt, b_fq, b_omask, b_tgt;
  std::vector<int32_t> b_prim, b_key;

  for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
    std::shuffle(order.begin(), order.end(), rng);
    for (int start = 0; start < train_ds.N; start += cfg.batch_size) {
      int bs = std::min(cfg.batch_size, train_ds.N - start);
      b_opt.resize(static_cast<size_t>(bs) * train_ds.K * train_ds.D);
      b_fopt.resize(static_cast<size_t>(bs) * train_ds.K * FO);
      b_fq.resize(static_cast<size_t>(bs) * FQ);
      b_omask.resize(static_cast<size_t>(bs) * train_ds.K);
      b_tgt.resize(static_cast<size_t>(bs) * train_ds.K);
      b_prim.resize(bs);
      b_key.resize(bs);

      for (int bi = 0; bi < bs; ++bi) {
        int idx = order[start + bi];
        std::memcpy(b_opt.data() + static_cast<size_t>(bi) * train_ds.K * train_ds.D,
                    train_ds.options.data() + static_cast<size_t>(idx) * train_ds.K * train_ds.D,
                    static_cast<size_t>(train_ds.K) * train_ds.D * sizeof(float));
        std::memcpy(b_fopt.data() + static_cast<size_t>(bi) * train_ds.K * FO,
                    train_ds.f_opt.data() + static_cast<size_t>(idx) * train_ds.K * FO,
                    static_cast<size_t>(train_ds.K) * FO * sizeof(float));
        std::memcpy(b_fq.data() + static_cast<size_t>(bi) * FQ,
                    train_ds.f_q.data() + static_cast<size_t>(idx) * FQ,
                    static_cast<size_t>(FQ) * sizeof(float));
        std::memcpy(b_omask.data() + static_cast<size_t>(bi) * train_ds.K,
                    train_ds.option_mask.data() + static_cast<size_t>(idx) * train_ds.K,
                    static_cast<size_t>(train_ds.K) * sizeof(float));
        std::memcpy(b_tgt.data() + static_cast<size_t>(bi) * train_ds.K,
                    train_ds.target.data() + static_cast<size_t>(idx) * train_ds.K,
                    static_cast<size_t>(train_ds.K) * sizeof(float));
        b_prim[bi] = train_ds.primitive[idx];
        b_key[bi] = train_ds.key_id[idx];
      }

      mx::array x_opt(b_opt.data(), {bs, train_ds.K, train_ds.D}, mx::float32);
      mx::array x_fopt(b_fopt.data(), {bs, train_ds.K, FO}, mx::float32);
      mx::array x_fq(b_fq.data(), {bs, FQ}, mx::float32);
      mx::array x_omask(b_omask.data(), {bs, train_ds.K}, mx::float32);
      mx::array x_tgt(b_tgt.data(), {bs, train_ds.K}, mx::float32);
      mx::array x_prim(b_prim.data(), {bs}, mx::int32);
      mx::array x_key(b_key.data(), {bs}, mx::int32);

      auto loss_fn = [&](const std::vector<mx::array>& p) -> mx::array {
        mx::array lp = sim_log_probs(p, x_opt, x_fopt, x_fq, x_omask, x_prim, x_key, cfg.dropout, true);
        return mx::negative(mx::mean(mx::sum(mx::multiply(x_tgt, lp), -1)));
      };

      auto vag = mx::value_and_grad(loss_fn, argnums);
      auto [loss, grads] = vag(params);
      (void)loss;

      ++step;
      float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
      float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
      float step_size = cfg.lr / bc1;

      for (size_t pi = 0; pi < params.size(); ++pi) {
        m_state[pi] = mx::add(mx::multiply(mx::array(beta1), m_state[pi]),
                              mx::multiply(mx::array(1.0f - beta1), grads[pi]));
        v_state[pi] = mx::add(mx::multiply(mx::array(beta2), v_state[pi]),
                              mx::multiply(mx::array(1.0f - beta2), mx::multiply(grads[pi], grads[pi])));
        mx::array v_hat = mx::divide(v_state[pi], mx::array(bc2));
        mx::array update = mx::divide(m_state[pi], mx::add(mx::sqrt(v_hat), mx::array(eps)));
        // Decoupled AdamW weight decay (matching mlx.optimizers.AdamW).
        params[pi] = mx::subtract(
            mx::multiply(params[pi], mx::array(1.0f - cfg.lr * cfg.weight_decay)),
            mx::multiply(mx::array(step_size), update));
      }
      mx::eval(params);
      mx::eval(m_state);
      mx::eval(v_state);
    }

    EvalStats hs = evaluate_split(params, held_ds);
    if (hs.select < best_select) {
      best_select = hs.select;
      best_epoch = epoch;
      best_held = hs;
      best_params = params;
    }
  }

  fs::create_directories(cfg.out_dir);
  const std::vector<std::string> names = {
      "f.weight", "f.bias", "key.weight", "out.weight", "out.bias",
      "option_bias.weight", "option_bias.bias", "qf.weight", "qf.bias",
      "qkey.weight", "qout.weight", "qout.bias", "noul_bias.weight"};
  std::unordered_map<std::string, mx::array> out_tensors;
  for (size_t i = 0; i < names.size(); ++i) out_tensors.emplace(names[i], best_params[i]);
  out_tensors.emplace("norm.mu", mx::array(mu.data(), {384}, mx::float32));
  out_tensors.emplace("norm.sd", mx::array(sd.data(), {384}, mx::float32));
  out_tensors.emplace("norm.fm", mx::array(fm.data(), {FO}, mx::float32));
  out_tensors.emplace("norm.fs", mx::array(fs.data(), {FO}, mx::float32));
  out_tensors.emplace("norm.qm", mx::array(qm.data(), {FQ}, mx::float32));
  out_tensors.emplace("norm.qs", mx::array(qs.data(), {FQ}, mx::float32));
  mx::save_safetensors(cfg.out_dir + "/head.safetensors", out_tensors);

  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("C++ MLX trained sim%s: %zu params, best epoch %d, held-out select %.3f | "
              "agree choice %.3f noul %.3f score %.3f | %.1f s -> %s/head.safetensors\n",
              cfg.focus ? ":focus" : "", total_params, best_epoch, best_select,
              best_held.choice_agree, best_held.noul_agree, best_held.score_agree,
              secs, cfg.out_dir.c_str());
  return 0;
}

}  // namespace s1
