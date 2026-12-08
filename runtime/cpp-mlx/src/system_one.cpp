#include "system_one.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace mx = mlx::core;

namespace s1 {

namespace {

std::string read_file_str(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::string to_lower(const std::string& s) {
  std::string out = s;
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string replace_underscores(std::string s) {
  for (char& c : s) {
    if (c == '_') c = ' ';
  }
  return s;
}

std::vector<std::string> split_lines(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t nl = s.find('\n', start);
    if (nl == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, nl - start));
    start = nl + 1;
  }
  return out;
}

mx::array gelu_exact(const mx::array& x) {
  static auto compiled_gelu = mx::compile(
      [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        const mx::array& v = in[0];
        static constexpr float INV_SQRT2 = 0.70710678118654752440f;
        return {mx::multiply(mx::multiply(v, mx::array(0.5f)),
                             mx::add(mx::array(1.0f), mx::erf(mx::multiply(v, mx::array(INV_SQRT2)))))};
      },
      /*shapeless=*/true);
  return compiled_gelu({x})[0];
}

const mx::array& req_tensor(const std::unordered_map<std::string, mx::array>& m, const std::string& k) {
  auto it = m.find(k);
  if (it == m.end()) throw std::runtime_error("Missing head tensor: " + k);
  return it->second;
}

void compact_json_to(std::string& out, const Json& v) {
  if (v.is_null()) {
    out += "null";
  } else if (v.is_bool()) {
    out += v.as_bool() ? "true" : "false";
  } else if (v.is_int()) {
    out += std::to_string(v.as_int());
  } else if (v.is_double()) {
    double d = v.as_double();
    if (!std::isfinite(d)) d = 0.0;
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
    std::string sci(buf, res.ptr);
    bool neg = !sci.empty() && sci[0] == '-';
    if (neg) sci.erase(0, 1);
    size_t epos = sci.find('e');
    if (epos == std::string::npos) {
      out += neg ? "-" + sci : sci;
    } else {
      int e10 = std::stoi(sci.substr(epos + 1));
      std::string digits;
      digits.reserve(epos);
      for (size_t i = 0; i < epos; ++i) {
        if (sci[i] != '.') digits.push_back(sci[i]);
      }
      while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
      std::string s;
      if (e10 < -4 || e10 >= 16) {
        s = digits.substr(0, 1);
        if (digits.size() > 1) {
          s.push_back('.');
          s += digits.substr(1);
        }
        char eb[16];
        std::snprintf(eb, sizeof(eb), "e%+03d", e10);
        s += eb;
      } else if (e10 < 0) {
        s = "0." + std::string(static_cast<size_t>(-e10 - 1), '0') + digits;
      } else if (static_cast<int>(digits.size()) <= e10 + 1) {
        s = digits + std::string(static_cast<size_t>(e10 + 1 - static_cast<int>(digits.size())), '0') + ".0";
      } else {
        s = digits.substr(0, static_cast<size_t>(e10 + 1)) + "." + digits.substr(static_cast<size_t>(e10 + 1));
      }
      out += neg ? "-" + s : s;
    }
  } else if (v.is_string()) {
    out += v.dump();
  } else if (v.is_array()) {
    out.push_back('[');
    bool first = true;
    for (const auto& item : v.as_array()) {
      if (!first) out += ", ";
      first = false;
      compact_json_to(out, item);
    }
    out.push_back(']');
  } else if (v.is_object()) {
    out.push_back('{');
    bool first = true;
    for (const auto& [k, val] : v.as_object()) {
      if (!first) out += ", ";
      first = false;
      out += Json(k).dump();
      out += ": ";
      compact_json_to(out, val);
    }
    out.push_back('}');
  }
}

std::string compact_json(const Json& v) {
  std::string out;
  compact_json_to(out, v);
  return out;
}

std::string bucket_for_slot(const std::string& name) {
  if (name == "world") return "world";
  if (name == "persona") return "persona";
  if (name == "journey" || name == "goal") return "journey";
  if (name == "memory") return "memory";
  if (name == "observation" || name == "offer") return "observation";
  return "context";
}

std::unordered_map<std::string, std::string> extract_canonical_slots(const Json& request, bool multi_role) {
  std::unordered_map<std::string, std::string> by_slot;
  const Json& obs = request.at("observation");
  if (!multi_role) {
    if (obs.contains("slots")) {
      for (const auto& s : obs.at("slots").as_array()) {
        by_slot[s.at("slot").as_string()] = s.at("text").as_string();
      }
    }
    return by_slot;
  }
  if (obs.contains("slots")) {
    for (const auto& s : obs.at("slots").as_array()) {
      const std::string& txt = s.at("text").as_string();
      if (txt.empty()) continue;
      std::string dst = bucket_for_slot(s.at("slot").as_string());
      auto it = by_slot.find(dst);
      if (it == by_slot.end()) {
        by_slot.emplace(std::move(dst), txt);
      } else {
        it->second.push_back('\n');
        it->second += txt;
      }
    }
  }
  std::vector<std::string> fact_lines;
  if (obs.contains("features") && obs.at("features").is_object()) {
    for (const auto& [k, v] : obs.at("features").as_object()) {
      fact_lines.push_back(k + " = " + compact_json(v));
    }
  }
  if (obs.contains("entities") && obs.at("entities").is_array()) {
    for (const auto& e : obs.at("entities").as_array()) {
      std::string line = "Entity: " + e.at("id").as_string() + " (" + e.at("kind").as_string() + ")";
      if (e.contains("spatial") && e.at("spatial").is_object()) {
        const Json& sp = e.at("spatial");
        line += " at " + compact_json(sp.at("position")) + " " + sp.at("units").as_string() + " in " + sp.at("frame").as_string();
      }
      if (e.contains("attributes") && e.at("attributes").is_object() && !e.at("attributes").as_object().empty()) {
        line += " " + compact_json(e.at("attributes"));
      }
      fact_lines.push_back(std::move(line));
    }
  }
  if (obs.contains("witness") && obs.at("witness").is_array() && !obs.at("witness").as_array().empty()) {
    std::string line = "Perceived: ";
    bool first = true;
    for (const auto& w : obs.at("witness").as_array()) {
      if (!first) line += ", ";
      first = false;
      line += w.as_string();
    }
    fact_lines.push_back(std::move(line));
  }
  if (obs.contains("history") && obs.at("history").is_array()) {
    for (const auto& h : obs.at("history").as_array()) {
      fact_lines.push_back("History: " + h.at("action").as_string() + " -> " + h.at("outcome").as_string());
    }
  }
  if (!fact_lines.empty()) {
    std::string joined;
    for (size_t i = 0; i < fact_lines.size(); ++i) {
      if (i > 0) joined.push_back('\n');
      joined += fact_lines[i];
    }
    by_slot["facts"] = std::move(joined);
  }
  return by_slot;
}

mx::array linear_f32(const mx::array& x, const mx::array& w, const mx::array& b) {
  return mx::add(mx::matmul(x, mx::transpose(w)), b);
}

mx::array softplus_f32(const mx::array& x) {
  return mx::logaddexp(mx::array(0.0f), x);
}

}  // namespace

void SimHead::load(const std::string& head_safetensors_path) {
  auto [t, meta] = mx::load_safetensors(head_safetensors_path);
  (void)meta;
  f_w = mx::astype(req_tensor(t, "f.weight"), mx::float32);
  f_b = mx::astype(req_tensor(t, "f.bias"), mx::float32);
  key_w = mx::astype(req_tensor(t, "key.weight"), mx::float32);
  out_w = mx::astype(req_tensor(t, "out.weight"), mx::float32);
  out_b = mx::astype(req_tensor(t, "out.bias"), mx::float32);
  opt_bias_w = mx::astype(req_tensor(t, "option_bias.weight"), mx::float32);
  opt_bias_b = mx::astype(req_tensor(t, "option_bias.bias"), mx::float32);
  qf_w = mx::astype(req_tensor(t, "qf.weight"), mx::float32);
  qf_b = mx::astype(req_tensor(t, "qf.bias"), mx::float32);
  qkey_w = mx::astype(req_tensor(t, "qkey.weight"), mx::float32);
  qout_w = mx::astype(req_tensor(t, "qout.weight"), mx::float32);
  qout_b = mx::astype(req_tensor(t, "qout.bias"), mx::float32);
  noul_bias_w = mx::astype(req_tensor(t, "noul_bias.weight"), mx::float32);

  mu = mx::astype(req_tensor(t, "norm.mu"), mx::float32);
  sd = mx::astype(req_tensor(t, "norm.sd"), mx::float32);
  fm = mx::astype(req_tensor(t, "norm.fm"), mx::float32);
  fs = mx::astype(req_tensor(t, "norm.fs"), mx::float32);
  qm = mx::astype(req_tensor(t, "norm.qm"), mx::float32);
  qs = mx::astype(req_tensor(t, "norm.qs"), mx::float32);

  f_opt_dim = fm.shape(0);
  f_q_dim = qm.shape(0);

  mx::eval({f_w, f_b, key_w, out_w, out_b, opt_bias_w, opt_bias_b,
            qf_w, qf_b, qkey_w, qout_w, qout_b, noul_bias_w,
            mu, sd, fm, fs, qm, qs});
}

mx::array SimHead::forward(const mx::array& options,
                           const mx::array& f_opt,
                           const mx::array& f_q,
                           const mx::array& primitive,
                           const mx::array& key_ids) const {
  const int q = f_opt.shape(0);
  const int k = f_opt.shape(1);

  mx::array g = gelu_exact(mx::add(mx::matmul(f_opt, mx::transpose(f_w)), f_b));
  mx::array k_emb = mx::expand_dims(mx::take(key_w, key_ids, 0), 1);
  mx::array term1 = mx::sum(mx::multiply(g, k_emb), -1);
  mx::array term2 = mx::squeeze(mx::add(mx::matmul(g, mx::transpose(out_w)), out_b), -1);
  mx::array term3 = mx::squeeze(mx::add(mx::matmul(options, mx::transpose(opt_bias_w)), opt_bias_b), -1);
  mx::array opt = mx::add(mx::add(term1, term2), term3);

  mx::array gq = gelu_exact(mx::add(mx::matmul(f_q, mx::transpose(qf_w)), qf_b));
  mx::array qk_emb = mx::take(qkey_w, key_ids, 0);
  mx::array y1 = mx::sum(mx::multiply(gq, qk_emb), -1, true);
  mx::array y2 = mx::add(mx::matmul(gq, mx::transpose(qout_w)), qout_b);
  mx::array y3 = mx::take(noul_bias_w, key_ids, 0);
  mx::array yes = mx::add(mx::add(y1, y2), y3);
  mx::array noul = mx::concatenate({yes, mx::zeros({q, k - 1}, mx::float32)}, 1);

  mx::array is_noul = mx::expand_dims(mx::equal(primitive, mx::array(0, mx::int32)), 1);
  return mx::where(is_noul, noul, opt);
}

void SimAttnHead::load(const std::string& head_safetensors_path) {
  auto [t, meta] = mx::load_safetensors(head_safetensors_path);
  (void)meta;
  auto f32 = [&](const std::string& k) { return mx::astype(req_tensor(t, k), mx::float32); };
  f_w = f32("f.weight"); f_b = f32("f.bias");
  qw_w = f32("qw.weight"); qw_b = f32("qw.bias");
  out_w = f32("out.weight"); out_b = f32("out.bias");
  opt_bias_w = f32("option_bias.weight"); opt_bias_b = f32("option_bias.bias");
  qf_w = f32("qf.weight"); qf_b = f32("qf.bias");
  qw2_w = f32("qw2.weight"); qw2_b = f32("qw2.bias");
  qout_w = f32("qout.weight"); qout_b = f32("qout.bias");
  noul_bias_w = f32("noul_bias.weight"); noul_bias_b = f32("noul_bias.bias");

  proj_w = f32("proj.weight"); proj_b = f32("proj.bias");
  slot_emb_w = f32("slot_emb.weight");
  mem_norm_w = f32("mem_norm.weight"); mem_norm_b = f32("mem_norm.bias");
  mem_gate_w = f32("mem_gate.weight"); mem_gate_b = f32("mem_gate.bias");
  q_proj_w = f32("q_proj.weight"); q_proj_b = f32("q_proj.bias");
  q_norm_w = f32("q_norm.weight"); q_norm_b = f32("q_norm.bias");
  opt_proj_w = f32("opt_proj.weight"); opt_proj_b = f32("opt_proj.bias");
  sit_mix_w = f32("sit_mix.weight"); sit_mix_b = f32("sit_mix.bias");
  sit_norm_w = f32("sit_norm.weight"); sit_norm_b = f32("sit_norm.bias");

  noul_sem_w = f32("noul_sem.weight"); noul_sem_b = f32("noul_sem.bias");
  score_sem_w = f32("score_sem.weight"); score_sem_b = f32("score_sem.bias");
  cut0_w = f32("cut0.weight"); cut0_b = f32("cut0.bias");
  cut_gaps_w = f32("cut_gaps.weight"); cut_gaps_b = f32("cut_gaps.bias");
  esc_in_w = f32("esc_in.weight"); esc_in_b = f32("esc_in.bias");
  esc_out_w = f32("esc_out.weight"); esc_out_b = f32("esc_out.bias");

  mu = f32("norm.mu"); sd = f32("norm.sd");
  fm = f32("norm.fm"); fs = f32("norm.fs");
  qm = f32("norm.qm"); qs = f32("norm.qs");

  f_opt_dim = fm.shape(0);
  f_q_dim = qm.shape(0);
  sem_dim = proj_w.shape(0);

  mx::eval({f_w, f_b, qw_w, qw_b, out_w, out_b, opt_bias_w, opt_bias_b,
            qf_w, qf_b, qw2_w, qw2_b, qout_w, qout_b, noul_bias_w, noul_bias_b,
            proj_w, proj_b, slot_emb_w, mem_norm_w, mem_norm_b, mem_gate_w, mem_gate_b,
            q_proj_w, q_proj_b, q_norm_w, q_norm_b, opt_proj_w, opt_proj_b,
            sit_mix_w, sit_mix_b, sit_norm_w, sit_norm_b,
            noul_sem_w, noul_sem_b, score_sem_w, score_sem_b,
            cut0_w, cut0_b, cut_gaps_w, cut_gaps_b, esc_in_w, esc_in_b, esc_out_w, esc_out_b,
            mu, sd, fm, fs, qm, qs});
}

mx::array SimAttnHead::forward(const mx::array& slots_raw,
                               const mx::array& slot_mask,
                               const mx::array& focus_raw,
                               const mx::array& focus_mask,
                               const mx::array& q_raw,
                               const mx::array& o_raw,
                               const mx::array& omask,
                               const mx::array& real,
                               const mx::array& f_opt_raw,
                               const mx::array& f_q_raw,
                               const mx::array& primitive) const {
  const int B = q_raw.shape(0);
  const int K = o_raw.shape(1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(sem_dim));
  mx::array zero = mx::array(0.0f);
  mx::array lo = mx::array(-clip);
  mx::array hi = mx::array(clip);

  mx::array f_opt = mx::where(mx::greater(real, zero), mx::clip(mx::divide(mx::subtract(f_opt_raw, fm), fs), lo, hi), zero);
  mx::array f_q = mx::clip(mx::divide(mx::subtract(f_q_raw, qm), qs), lo, hi);
  mx::array q = mx::divide(mx::subtract(q_raw, mu), sd);
  mx::array options = mx::where(mx::greater(real, zero), mx::divide(mx::subtract(o_raw, mu), sd), zero);
  mx::array slots = mx::where(mx::greater(mx::expand_dims(slot_mask, -1), zero), mx::divide(mx::subtract(slots_raw, mu), sd), zero);
  mx::array focus = mx::where(mx::greater(mx::expand_dims(focus_mask, -1), zero), mx::divide(mx::subtract(focus_raw, mu), sd), zero);

  mx::array qh = mx::fast::layer_norm(linear_f32(q, q_proj_w, q_proj_b), q_norm_w, q_norm_b, 1e-5f);
  mx::array mem_vecs = mx::concatenate({slots, focus}, 1);
  mx::array mem_mask = mx::concatenate({slot_mask, focus_mask}, 1);
  mx::array mem = mx::fast::layer_norm(
      mx::add(linear_f32(mem_vecs, proj_w, proj_b), mx::expand_dims(slot_emb_w, 0)),
      mem_norm_w, mem_norm_b, 1e-5f);
  mx::array attn_logits = mx::add(
      mx::multiply(mx::sum(mx::multiply(mem, mx::expand_dims(qh, 1)), -1), mx::array(scale)),
      mx::squeeze(linear_f32(mem, mem_gate_w, mem_gate_b), -1));
  attn_logits = mx::where(mx::greater(mem_mask, zero), attn_logits, mx::array(-1e9f));
  mx::array attn_w = mx::softmax(attn_logits, -1);
  mx::array ctx = mx::sum(mx::multiply(mx::expand_dims(attn_w, -1), mem), 1);
  mx::array sit_in = mx::concatenate({ctx, qh, mx::multiply(ctx, qh)}, -1);
  mx::array z = mx::fast::layer_norm(gelu_exact(linear_f32(sit_in, sit_mix_w, sit_mix_b)), sit_norm_w, sit_norm_b, 1e-5f);

  mx::array g = gelu_exact(linear_f32(f_opt, f_w, f_b));
  mx::array qw = mx::expand_dims(linear_f32(q, qw_w, qw_b), 1);
  mx::array sim_opt = mx::add(
      mx::add(mx::sum(mx::multiply(g, qw), -1), mx::squeeze(linear_f32(g, out_w, out_b), -1)),
      mx::squeeze(linear_f32(options, opt_bias_w, opt_bias_b), -1));
  mx::array o_h = linear_f32(options, opt_proj_w, opt_proj_b);
  mx::array sem_opt = mx::multiply(mx::sum(mx::multiply(o_h, mx::expand_dims(z, 1)), -1), mx::array(scale));
  mx::array opt = mx::add(sim_opt, sem_opt);

  mx::array gq = gelu_exact(linear_f32(f_q, qf_w, qf_b));
  mx::array qw2 = linear_f32(q, qw2_w, qw2_b);
  mx::array sim_sit = mx::add(mx::sum(mx::multiply(gq, qw2), -1, true), linear_f32(gq, qout_w, qout_b));

  mx::array noul_yes = mx::add(mx::add(sim_sit, linear_f32(z, noul_sem_w, noul_sem_b)), linear_f32(q, noul_bias_w, noul_bias_b));
  mx::array col_idx = mx::expand_dims(mx::arange(K, mx::int32), 0);
  mx::array noul = mx::where(mx::equal(col_idx, mx::array(0, mx::int32)), noul_yes, zero);
  mx::array out = mx::where(mx::expand_dims(mx::equal(primitive, mx::array(0, mx::int32)), 1), noul, opt);

  mx::array score_s = mx::add(sim_sit, linear_f32(z, score_sem_w, score_sem_b));
  mx::array cuts = mx::add(linear_f32(q, cut0_w, cut0_b), mx::cumsum(softplus_f32(linear_f32(q, cut_gaps_w, cut_gaps_b)), 1));
  mx::array levels = mx::sum(omask, -1, true);
  mx::array cdf_in = mx::subtract(mx::concatenate({cuts, mx::zeros({B, 1}, mx::float32)}, 1), score_s);
  mx::array cdf = mx::sigmoid(cdf_in);
  mx::array j_f = mx::astype(col_idx, mx::float32);
  cdf = mx::where(mx::greater_equal(j_f, mx::subtract(levels, mx::array(1.0f))), mx::array(1.0f), cdf);
  mx::array prev = mx::concatenate({mx::zeros({B, 1}, mx::float32), mx::slice(cdf, {0, 0}, {B, K - 1})}, 1);
  mx::array pmf = mx::subtract(cdf, prev);
  mx::array score = mx::log(mx::maximum(pmf, mx::array(1e-6f)));
  mx::array logits = mx::where(mx::expand_dims(mx::equal(primitive, mx::array(2, mx::int32)), 1), score, out);
  logits = mx::where(mx::greater(omask, zero), logits, mx::array(-1e9f));
  return mx::softmax(logits, -1);
}

std::string SystemOne::catalog_key(const std::string& key) {
  size_t dot = key.find('.');
  return (dot == std::string::npos) ? key : key.substr(0, dot);
}

std::vector<OptionSpec> SystemOne::options_of(const Json& question) {
  if (question.at("primitive").as_string() == "noul") {
    return {{"yes", "Yes"}, {"no", "No"}};
  }
  std::vector<OptionSpec> out;
  for (const auto& o : question.at("options").as_array()) {
    std::string id = o.at("id").as_string();
    std::string label;
    if (o.contains("text") && o.at("text").is_string() && !o.at("text").as_string().empty()) {
      label = o.at("text").as_string();
    } else {
      label = replace_underscores(id);
    }
    out.push_back({std::move(id), std::move(label)});
  }
  return out;
}

bool SystemOne::is_dynamic(const std::string& slot) const {
  return std::find(dynamic_slots_.begin(), dynamic_slots_.end(), slot) != dynamic_slots_.end();
}

void SystemOne::load_pack(const std::string& pack_dir, int bits,
                          const std::string& encoder_override) {
  std::lock_guard<std::mutex> lock(mu_);
  std::string dir = pack_dir;
  while (!dir.empty() && dir.back() == '/') dir.pop_back();

  Json manifest = Json::parse(read_file_str(dir + "/manifest.json"));

  slots_.clear();
  for (const auto& s : manifest.at("slots").as_array()) slots_.push_back(s.as_string());
  dynamic_slots_.clear();
  for (const auto& s : manifest.at("dynamic_slots").as_array()) dynamic_slots_.push_back(s.as_string());
  focus_slots_.clear();
  if (manifest.contains("focus_slots")) {
    for (const auto& s : manifest.at("focus_slots").as_array()) focus_slots_.push_back(s.as_string());
  }
  key_map_.clear();
  for (const auto& [k, v] : manifest.at("keys").as_object()) {
    key_map_[k] = static_cast<int32_t>(v.as_int());
  }
  unknown_key_id_ = manifest.contains("unknown_key_id")
                        ? static_cast<int32_t>(manifest.at("unknown_key_id").as_int())
                        : 0;

  tok_.load(dir + "/tokenizer.json");
  std::string enc_path = encoder_override.empty() ? (dir + "/encoder.safetensors") : encoder_override;
  enc_.load(enc_path, bits, mx::float16);
  model_type_ = manifest.contains("model") ? manifest.at("model").as_string() : "sim";
  multi_role_ = manifest.contains("multi_role") && manifest.at("multi_role").is_bool() && manifest.at("multi_role").as_bool();
  soft_focus_ = manifest.contains("soft_focus") && manifest.at("soft_focus").is_bool() && manifest.at("soft_focus").as_bool();
  if (manifest.contains("soft_focus_beta") && (manifest.at("soft_focus_beta").is_double() || manifest.at("soft_focus_beta").is_int())) {
    soft_focus_beta_ = static_cast<float>(manifest.at("soft_focus_beta").as_double());
  }
  if (model_type_ == "simattn") {
    simattn_.load(dir + "/head.safetensors");
    head_.use_focus = simattn_.f_opt_dim > static_cast<int>(slots_.size()) * 3 + 1;
    if (manifest.contains("features") && manifest.at("features").contains("clip")) {
      simattn_.clip = static_cast<float>(manifest.at("features").at("clip").as_double());
    }
  } else {
    head_.load(dir + "/head.safetensors");
    head_.use_focus = head_.f_opt_dim > static_cast<int>(slots_.size()) * 3 + 1;
    if (manifest.contains("features") && manifest.at("features").contains("clip")) {
      head_.clip = static_cast<float>(manifest.at("features").at("clip").as_double());
    }
  }
  static_cache_.clear();
}

std::vector<EncodedText> SystemOne::encode_texts(const std::vector<std::string>& texts) const {
  if (texts.empty()) return {};
  std::vector<Tokenized> toks;
  toks.reserve(texts.size());
  std::vector<std::vector<int32_t>> id_batches;
  id_batches.reserve(texts.size());
  for (const auto& t : texts) {
    toks.push_back(tok_.encode(t));
    id_batches.push_back(toks.back().ids);
  }

  auto [h_raw, mask] = enc_.encode_batch(id_batches);
  (void)mask;
  mx::array h_f32 = mx::astype(h_raw, mx::float32);
  mx::array norms = mx::sqrt(mx::sum(mx::multiply(h_f32, h_f32), -1, true));
  mx::array h_norm = mx::divide(h_f32, mx::add(norms, mx::array(1e-6f)));
  mx::array cls_raw = mx::take(h_f32, mx::array(0, mx::int32), 1);
  mx::array cls_norms = mx::sqrt(mx::sum(mx::multiply(cls_raw, cls_raw), -1, true));
  mx::array cls_norm = mx::divide(cls_raw, cls_norms);

  // Slice per-item views lazily on GPU (no GPU->CPU copy!).
  std::vector<EncodedText> out;
  out.reserve(texts.size());
  for (size_t i = 0; i < texts.size(); ++i) {
    int bi = static_cast<int>(i);
    int n = static_cast<int>(toks[i].ids.size());
    EncodedText et;
    et.num_tokens = n;
    et.lines = std::move(toks[i].lines);
    et.cls = mx::squeeze(mx::slice(cls_norm, {bi, 0}, {bi + 1, DIM}), 0);
    et.tokens = mx::squeeze(mx::slice(h_norm, {bi, 0, 0}, {bi + 1, n, DIM}), 0);
    out.push_back(std::move(et));
  }
  return out;
}

void SystemOne::warm_static(const std::vector<std::string>& texts) {
  std::vector<std::string> todo;
  std::unordered_map<std::string, bool> seen;
  for (const auto& t : texts) {
    if (static_cache_.find(t) == static_cache_.end() && !seen[t]) {
      seen[t] = true;
      todo.push_back(t);
    }
  }
  if (todo.empty()) return;

  if (static_cache_.size() + todo.size() > MAX_STATIC_CACHE) {
    static_cache_.clear();
  }

  // Sort by length so short options/questions never get padded to long persona slots.
  std::sort(todo.begin(), todo.end(), [](const std::string& a, const std::string& b) {
    return a.size() < b.size();
  });

  constexpr size_t BATCH = 16;
  std::vector<mx::array> to_eval;
  for (size_t i = 0; i < todo.size(); i += BATCH) {
    size_t end = std::min(todo.size(), i + BATCH);
    std::vector<std::string> chunk(todo.begin() + i, todo.begin() + end);
    auto encs = encode_texts(chunk);
    for (size_t j = 0; j < chunk.size(); ++j) {
      to_eval.push_back(encs[j].cls);
      to_eval.push_back(encs[j].tokens);
      static_cache_.emplace(std::move(chunk[j]), std::move(encs[j]));
    }
  }
  mx::eval(to_eval);
}

const EncodedText& SystemOne::get_static(const std::string& text) {
  auto it = static_cache_.find(text);
  if (it != static_cache_.end()) return it->second;
  if (static_cache_.size() >= MAX_STATIC_CACHE) {
    static_cache_.clear();
  }
  auto encs = encode_texts({text});
  mx::eval({encs[0].cls, encs[0].tokens});
  auto [ins, _] = static_cache_.emplace(text, std::move(encs[0]));
  return ins->second;
}

std::map<std::string, std::vector<std::pair<std::string, float>>> SystemOne::decide(const Json& request) {
  std::lock_guard<std::mutex> lock(mu_);
  auto by_slot = extract_canonical_slots(request, multi_role_);

  std::vector<std::string> dyn_names, dyn_texts, stat_texts;
  for (const auto& name : slots_) {
    auto it = by_slot.find(name);
    if (it == by_slot.end()) continue;
    if (is_dynamic(name)) {
      dyn_names.push_back(name);
      dyn_texts.push_back(it->second);
    } else {
      stat_texts.push_back(it->second);
    }
  }

  const auto& qs = request.at("questions").as_array();
  const int Q = static_cast<int>(qs.size());
  const int K = MAX_OPTIONS;
  const int S = static_cast<int>(slots_.size());

  std::vector<std::vector<OptionSpec>> opts_list;
  std::vector<std::string> q_texts;
  opts_list.reserve(Q);
  q_texts.reserve(Q);
  for (const auto& q : qs) {
    std::string qt = (q.contains("text") && q.at("text").is_string() && !q.at("text").as_string().empty())
                         ? q.at("text").as_string()
                         : replace_underscores(q.at("key").as_string());
    stat_texts.push_back(qt);
    q_texts.push_back(std::move(qt));
    auto opts = options_of(q);
    if (q.at("primitive").as_string() != "noul") {
      for (const auto& o : opts) stat_texts.push_back(o.text);
    }
    opts_list.push_back(std::move(opts));
  }

  warm_static(stat_texts);
  auto dyn_encs = encode_texts(dyn_texts);

  std::unordered_map<std::string, const EncodedText*> enc_map;
  for (size_t i = 0; i < dyn_names.size(); ++i) enc_map[dyn_names[i]] = &dyn_encs[i];
  for (const auto& name : slots_) {
    if (by_slot.count(name) && !is_dynamic(name)) {
      enc_map[name] = &get_static(by_slot.at(name));
    }
  }

  // Build GPU tensors for questions [Q, D] and options [Q, K, D].
  std::vector<mx::array> q_cls_list;
  std::vector<mx::array> o_rows;
  std::vector<float> omask_buf(static_cast<size_t>(Q) * K, 0.0f);
  std::vector<float> real_buf(static_cast<size_t>(Q) * K, 0.0f);
  std::vector<int32_t> prim_buf(Q, 0);
  std::vector<int32_t> key_buf(Q, unknown_key_id_);
  std::vector<const EncodedText*> q_encs(Q);

  mx::array zero_vec = mx::zeros({DIM}, mx::float32);

  for (int i = 0; i < Q; ++i) {
    const Json& q = qs[i];
    const std::string& prim_s = q.at("primitive").as_string();
    int32_t prim_id = (prim_s == "noul") ? 0 : (prim_s == "choice" ? 1 : 2);
    prim_buf[i] = prim_id;

    std::string ck = catalog_key(q.at("key").as_string());
    auto kit = key_map_.find(ck);
    key_buf[i] = (kit != key_map_.end()) ? kit->second : unknown_key_id_;

    q_encs[i] = &get_static(q_texts[i]);
    q_cls_list.push_back(q_encs[i]->cls);

    const auto& opts = opts_list[i];
    std::vector<mx::array> row_opts;
    row_opts.reserve(K);
    for (size_t k = 0; k < opts.size(); ++k) {
      omask_buf[static_cast<size_t>(i) * K + k] = 1.0f;
      if (prim_id != 0) {
        real_buf[static_cast<size_t>(i) * K + k] = 1.0f;
        row_opts.push_back(get_static(opts[k].text).cls);
      } else {
        row_opts.push_back(zero_vec);
      }
    }
    while (static_cast<int>(row_opts.size()) < K) row_opts.push_back(zero_vec);
    o_rows.push_back(mx::stack(row_opts, 0));
  }

  mx::array qvec = mx::stack(q_cls_list, 0);  // [Q, D]
  mx::array ovec = mx::stack(o_rows, 0);      // [Q, K, D]

  // Compute all base similarity features entirely on MLX GPU.
  std::vector<mx::array> cols_o, cols_q;
  cols_o.reserve(S * 3);
  cols_q.reserve(S * 3);
  mx::array zeros_qk = mx::zeros({Q, K}, mx::float32);
  mx::array zeros_q = mx::zeros({Q}, mx::float32);

  // Also cache ovec @ T.T for focus slots so we don't recompute it!
  std::unordered_map<std::string, mx::array> slot_so;

  // Also collect pooled slot vectors [Q, S, D] and masks [Q, S] for SimAttn.
  std::vector<mx::array> slot_cls_list;
  std::vector<float> smask_buf(static_cast<size_t>(Q) * S, 0.0f);
  slot_cls_list.reserve(S);

  for (int j = 0; j < S; ++j) {
    const std::string& name = slots_[j];
    auto sit = enc_map.find(name);
    if (sit == enc_map.end()) {
      for (int c = 0; c < 3; ++c) {
        cols_o.push_back(zeros_qk);
        cols_q.push_back(zeros_q);
      }
      slot_cls_list.push_back(mx::zeros({Q, DIM}, mx::float32));
      continue;
    }
    const EncodedText* se = sit->second;
    mx::array T_t = mx::transpose(se->tokens);          // [D, T]
    mx::array so = mx::matmul(ovec, T_t);               // [Q, K, T]
    mx::array sq = mx::matmul(qvec, T_t);               // [Q, T]
    cols_o.push_back(mx::matmul(ovec, se->cls));        // [Q, K]
    cols_o.push_back(mx::max(so, -1));                  // [Q, K]
    cols_o.push_back(mx::mean(so, -1));                 // [Q, K]
    cols_q.push_back(mx::matmul(qvec, se->cls));        // [Q]
    cols_q.push_back(mx::max(sq, -1));                  // [Q]
    cols_q.push_back(mx::mean(sq, -1));                 // [Q]
    slot_cls_list.push_back(mx::broadcast_to(mx::expand_dims(se->cls, 0), {Q, DIM}));
    for (int i = 0; i < Q; ++i) smask_buf[static_cast<size_t>(i) * S + j] = 1.0f;
    if (head_.use_focus) slot_so.emplace(name, so);
  }

  mx::array oq_cos = mx::matmul(ovec, mx::expand_dims(qvec, -1));  // [Q, K, 1]
  mx::array f_opt_raw = mx::concatenate({mx::stack(cols_o, -1), oq_cos}, -1);
  mx::array f_q_raw = mx::stack(cols_q, -1);

  const int F = static_cast<int>(focus_slots_.size());
  std::vector<float> fvec_buf(static_cast<size_t>(Q) * std::max(F, 1) * DIM, 0.0f);
  std::vector<float> fmask_buf(static_cast<size_t>(Q) * std::max(F, 1), 0.0f);

  // Question-focused line features (--focus / --soft-focus): compute Qt @ T.T on GPU in one matmul per focus slot!
  if (head_.use_focus) {
    std::vector<float> fo_buf(static_cast<size_t>(Q) * K * F * 4, 0.0f);
    std::vector<float> fq_buf(static_cast<size_t>(Q) * F, 0.0f);

    // Concatenate all questions' inner tokens [sum(Tq_i), D] once.
    std::vector<mx::array> qtok_slices;
    std::vector<int> q_off(Q + 1, 0);
    for (int i = 0; i < Q; ++i) {
      int Tq = std::max(0, q_encs[i]->num_tokens - 2);
      if (Tq > 0) {
        q_off[i + 1] = q_off[i] + Tq;
        qtok_slices.push_back(mx::slice(q_encs[i]->tokens, {1, 0}, {1 + Tq, DIM}));
      } else {
        q_off[i + 1] = q_off[i] + q_encs[i]->num_tokens;
        qtok_slices.push_back(q_encs[i]->tokens);
      }
    }
    mx::array qt_all = qtok_slices.empty() ? mx::zeros({0, DIM}, mx::float32)
                                           : mx::concatenate(qtok_slices, 0);  // [TotQ, D]

    std::vector<mx::array> gpu_sim_qt;
    std::vector<mx::array> gpu_so;
    std::vector<mx::array> gpu_toks;
    std::vector<int> active_j;
    for (int j = 0; j < F; ++j) {
      auto sit = enc_map.find(focus_slots_[j]);
      if (sit == enc_map.end() || qt_all.shape(0) == 0) continue;
      active_j.push_back(j);
      gpu_sim_qt.push_back(mx::matmul(qt_all, mx::transpose(sit->second->tokens)));
      gpu_so.push_back(slot_so.at(focus_slots_[j]));
      if (soft_focus_) gpu_toks.push_back(sit->second->tokens);
    }
    if (!gpu_sim_qt.empty()) {
      std::vector<mx::array> batch_eval;
      batch_eval.insert(batch_eval.end(), gpu_sim_qt.begin(), gpu_sim_qt.end());
      batch_eval.insert(batch_eval.end(), gpu_so.begin(), gpu_so.end());
      batch_eval.insert(batch_eval.end(), gpu_toks.begin(), gpu_toks.end());
      mx::eval(batch_eval);
    }

    for (size_t idx = 0; idx < active_j.size(); ++idx) {
      int j = active_j[idx];
      const std::string& name = focus_slots_[j];
      const EncodedText* se = enc_map.at(name);
      const int T = se->num_tokens;
      const float* sqt_ptr = gpu_sim_qt[idx].data<float>();
      const float* so_ptr = gpu_so[idx].data<float>();
      const float* tok_ptr = soft_focus_ ? gpu_toks[idx].data<float>() : nullptr;

      std::map<int32_t, std::vector<int>> line_tokens;
      for (int t = 0; t < T; ++t) {
        if (se->lines[t] >= 0) line_tokens[se->lines[t]].push_back(t);
      }
      if (line_tokens.empty()) continue;

      auto text_lines = split_lines(by_slot.at(name));
      std::vector<int32_t> lids;
      std::vector<const std::vector<int>*> lcols;
      std::vector<std::string> llowers, lspaced;
      std::vector<std::vector<float>> lmeans;
      lids.reserve(line_tokens.size());
      for (const auto& [lid, cols] : line_tokens) {
        lids.push_back(lid);
        lcols.push_back(&cols);
        std::string lo = (lid >= 0 && static_cast<size_t>(lid) < text_lines.size()) ? to_lower(text_lines[lid]) : "";
        lspaced.push_back(replace_underscores(lo));
        llowers.push_back(std::move(lo));
        if (soft_focus_) {
          std::vector<float> lm(DIM, 0.0f);
          float inv = 1.0f / static_cast<float>(cols.size());
          for (int c : cols) {
            const float* row = tok_ptr + static_cast<size_t>(c) * DIM;
            for (int d = 0; d < DIM; ++d) lm[d] += row[d] * inv;
          }
          lmeans.push_back(std::move(lm));
        }
      }
      const size_t L = lids.size();

      for (int i = 0; i < Q; ++i) {
        int r0 = q_off[i], r1 = q_off[i + 1];
        int Tq = r1 - r0;
        if (Tq <= 0) continue;

        std::vector<float> scores(L, 0.0f);
        size_t best_l = 0;
        float best_score = -std::numeric_limits<float>::infinity();
        for (size_t li = 0; li < L; ++li) {
          float sum_max = 0.0f;
          for (int r = r0; r < r1; ++r) {
            const float* srow = sqt_ptr + static_cast<size_t>(r) * T;
            float m = -std::numeric_limits<float>::infinity();
            for (int c : *lcols[li]) {
              if (srow[c] > m) m = srow[c];
            }
            sum_max += m;
          }
          scores[li] = sum_max / static_cast<float>(Tq);
          if (scores[li] > best_score) {
            best_score = scores[li];
            best_l = li;
          }
        }

        if (!soft_focus_) {
          fq_buf[static_cast<size_t>(i) * F + j] = best_score;
          if (prim_buf[i] == 0) continue;
          const auto& cols = *lcols[best_l];
          const auto& opts = opts_list[i];
          for (size_t k = 0; k < opts.size(); ++k) {
            const float* ok_row = so_ptr + (static_cast<size_t>(i) * K + k) * T;
            float lmax = -std::numeric_limits<float>::infinity(), lsum = 0.0f;
            for (int c : cols) {
              float d = ok_row[c];
              if (d > lmax) lmax = d;
              lsum += d;
            }
            float* dst = fo_buf.data() + (static_cast<size_t>(i) * K + k) * (F * 4) + j * 4;
            dst[0] = lmax;
            dst[1] = lsum / static_cast<float>(cols.size());
            dst[2] = (lspaced[best_l].find(replace_underscores(to_lower(opts[k].id))) != std::string::npos) ? 1.0f : 0.0f;
            dst[3] = (llowers[best_l].find(to_lower(opts[k].text)) != std::string::npos) ? 1.0f : 0.0f;
          }
        } else {
          std::vector<float> w(L, 0.0f);
          float wsum = 0.0f;
          for (size_t li = 0; li < L; ++li) {
            w[li] = std::exp(soft_focus_beta_ * (scores[li] - best_score));
            wsum += w[li];
          }
          float inv_w = 1.0f / (wsum + 1e-12f);
          float wscore = 0.0f;
          float* fv = fvec_buf.data() + (static_cast<size_t>(i) * F + j) * DIM;
          for (size_t li = 0; li < L; ++li) {
            w[li] *= inv_w;
            wscore += w[li] * scores[li];
            const auto& lm = lmeans[li];
            float wl = w[li];
            for (int d = 0; d < DIM; ++d) fv[d] += wl * lm[d];
          }
          float norm2 = 0.0f;
          for (int d = 0; d < DIM; ++d) norm2 += fv[d] * fv[d];
          float inv_n = 1.0f / (std::sqrt(norm2) + 1e-6f);
          for (int d = 0; d < DIM; ++d) fv[d] *= inv_n;
          fq_buf[static_cast<size_t>(i) * F + j] = wscore;
          fmask_buf[static_cast<size_t>(i) * F + j] = 1.0f;

          if (prim_buf[i] == 0) continue;
          const auto& opts = opts_list[i];
          for (size_t k = 0; k < opts.size(); ++k) {
            const float* ok_row = so_ptr + (static_cast<size_t>(i) * K + k) * T;
            std::string oid_sp = replace_underscores(to_lower(opts[k].id));
            std::string otxt = to_lower(opts[k].text);
            float f_max = 0.0f, f_mean = 0.0f, f_id = 0.0f, f_txt = 0.0f;
            for (size_t li = 0; li < L; ++li) {
              float wl = w[li];
              if (wl < 1e-5f) continue;
              float lmax = -std::numeric_limits<float>::infinity(), lsum = 0.0f;
              const auto& cols = *lcols[li];
              for (int c : cols) {
                float d = ok_row[c];
                if (d > lmax) lmax = d;
                lsum += d;
              }
              f_max += wl * lmax;
              f_mean += wl * (lsum / static_cast<float>(cols.size()));
              if (lspaced[li].find(oid_sp) != std::string::npos) f_id += wl;
              if (llowers[li].find(otxt) != std::string::npos) f_txt += wl;
            }
            float* dst = fo_buf.data() + (static_cast<size_t>(i) * K + k) * (F * 4) + j * 4;
            dst[0] = f_max;
            dst[1] = f_mean;
            dst[2] = f_id;
            dst[3] = f_txt;
          }
        }
      }
    }

    f_opt_raw = mx::concatenate({f_opt_raw, mx::array(fo_buf.data(), {Q, K, F * 4}, mx::float32)}, -1);
    f_q_raw = mx::concatenate({f_q_raw, mx::array(fq_buf.data(), {Q, F}, mx::float32)}, -1);
  }

  mx::array omask(omask_buf.data(), {Q, K}, mx::float32);
  mx::array real = mx::expand_dims(mx::array(real_buf.data(), {Q, K}, mx::float32), -1);
  mx::array prim_arr(prim_buf.data(), {Q}, mx::int32);
  mx::array key_arr(key_buf.data(), {Q}, mx::int32);

  mx::array probs{0.0f};
  if (model_type_ == "simattn") {
    mx::array slots_arr = mx::stack(slot_cls_list, 1);  // [Q, S, D]
    mx::array smask_arr(smask_buf.data(), {Q, S}, mx::float32);
    mx::array fvec_arr(fvec_buf.data(), {Q, std::max(F, 1), DIM}, mx::float32);
    mx::array fmask_arr(fmask_buf.data(), {Q, std::max(F, 1)}, mx::float32);
    probs = simattn_.forward(slots_arr, smask_arr, fvec_arr, fmask_arr, qvec, ovec, omask, real, f_opt_raw, f_q_raw, prim_arr);
  } else {
    static auto compiled_post = mx::compile(
        [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
          const mx::array& ovec = in[0];
          const mx::array& f_opt_raw = in[1];
          const mx::array& f_q_raw = in[2];
          const mx::array& omask = in[3];
          const mx::array& real = in[4];
          const mx::array& prim = in[5];
          const mx::array& key_ids = in[6];
          const mx::array& mu = in[7];
          const mx::array& sd = in[8];
          const mx::array& fm = in[9];
          const mx::array& fs = in[10];
          const mx::array& qm = in[11];
          const mx::array& qs = in[12];
          const mx::array& clip_val = in[13];
          const mx::array& f_w = in[14];
          const mx::array& f_b = in[15];
          const mx::array& key_w = in[16];
          const mx::array& out_w = in[17];
          const mx::array& out_b = in[18];
          const mx::array& opt_bias_w = in[19];
          const mx::array& opt_bias_b = in[20];
          const mx::array& qf_w = in[21];
          const mx::array& qf_b = in[22];
          const mx::array& qkey_w = in[23];
          const mx::array& qout_w = in[24];
          const mx::array& qout_b = in[25];
          const mx::array& noul_bias_w = in[26];

          mx::array zero = mx::array(0.0f);
          mx::array lo = mx::negative(clip_val);
          mx::array f_opt = mx::where(
              mx::greater(real, zero),
              mx::clip(mx::divide(mx::subtract(f_opt_raw, fm), fs), lo, clip_val),
              zero);
          mx::array f_q = mx::clip(mx::divide(mx::subtract(f_q_raw, qm), qs), lo, clip_val);
          mx::array options = mx::where(
              mx::greater(real, zero),
              mx::divide(mx::subtract(ovec, mu), sd),
              zero);

          static constexpr float INV_SQRT2 = 0.70710678118654752440f;
          auto gelu = [](const mx::array& v) {
            return mx::multiply(mx::multiply(v, mx::array(0.5f)),
                                mx::add(mx::array(1.0f), mx::erf(mx::multiply(v, mx::array(INV_SQRT2)))));
          };

          mx::array g = gelu(mx::add(mx::matmul(f_opt, mx::transpose(f_w)), f_b));
          mx::array k_emb = mx::expand_dims(mx::take(key_w, key_ids, 0), 1);
          mx::array opt = mx::add(
              mx::add(mx::sum(mx::multiply(g, k_emb), -1),
                      mx::squeeze(mx::add(mx::matmul(g, mx::transpose(out_w)), out_b), -1)),
              mx::squeeze(mx::add(mx::matmul(options, mx::transpose(opt_bias_w)), opt_bias_b), -1));

          mx::array gq = gelu(mx::add(mx::matmul(f_q, mx::transpose(qf_w)), qf_b));
          mx::array qk_emb = mx::take(qkey_w, key_ids, 0);
          mx::array yes = mx::add(
              mx::add(mx::sum(mx::multiply(gq, qk_emb), -1, true),
                      mx::add(mx::matmul(gq, mx::transpose(qout_w)), qout_b)),
              mx::take(noul_bias_w, key_ids, 0));
          mx::array col_idx = mx::expand_dims(mx::arange(MAX_OPTIONS, mx::int32), 0);
          mx::array noul = mx::where(mx::equal(col_idx, mx::array(0, mx::int32)), yes, zero);

          mx::array is_noul = mx::expand_dims(mx::equal(prim, mx::array(0, mx::int32)), 1);
          mx::array logits = mx::where(is_noul, noul, opt);
          logits = mx::where(mx::greater(omask, zero), logits, mx::array(-1e9f));
          return {mx::softmax(logits, -1)};
        },
        /*shapeless=*/true);

    probs = compiled_post({
        ovec, f_opt_raw, f_q_raw, omask, real, prim_arr, key_arr,
        head_.mu, head_.sd, head_.fm, head_.fs, head_.qm, head_.qs, mx::array(head_.clip),
        head_.f_w, head_.f_b, head_.key_w, head_.out_w, head_.out_b, head_.opt_bias_w, head_.opt_bias_b,
        head_.qf_w, head_.qf_b, head_.qkey_w, head_.qout_w, head_.qout_b, head_.noul_bias_w,
    })[0];
  }
  mx::eval(probs);

  const float* p_ptr = probs.data<float>();
  std::map<std::string, std::vector<std::pair<std::string, float>>> result;
  for (int i = 0; i < Q; ++i) {
    const std::string& qk = qs[i].at("key").as_string();
    const auto& opts = opts_list[i];
    std::vector<std::pair<std::string, float>> dist;
    dist.reserve(opts.size());
    for (size_t k = 0; k < opts.size(); ++k) {
      dist.emplace_back(opts[k].id, p_ptr[static_cast<size_t>(i) * K + k]);
    }
    result.emplace(qk, std::move(dist));
  }
  return result;
}

std::string SystemOne::decide_json(const std::string& request_json) {
  Json req = Json::parse(request_json);
  auto res = decide(req);
  Json root(Json::Object{});
  for (const auto& [qk, dist] : res) {
    Json obj(Json::Object{});
    for (const auto& [oid, prob] : dist) {
      obj[oid] = static_cast<double>(prob);
    }
    root[qk] = std::move(obj);
  }
  return root.dump();
}

}  // namespace s1
