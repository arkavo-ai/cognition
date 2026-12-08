#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "encoder.hpp"
#include "json.hpp"
#include "mlx/mlx.h"
#include "system_one.h"
#include "system_one.hpp"
#include "tokenizer.hpp"
#include "trainer.hpp"

namespace mx = mlx::core;

namespace {

std::string read_all(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::vector<s1::Json> load_jsonl(const std::string& path, int limit = 0) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open JSONL: " + path);
  std::vector<s1::Json> out;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    out.push_back(s1::Json::parse(line));
    if (limit > 0 && static_cast<int>(out.size()) >= limit) break;
  }
  return out;
}

int cmd_check_tokenizer(const std::string& pack_dir) {
  s1::RobertaTokenizer tok;
  tok.load(pack_dir + "/tokenizer.json");
  auto rows = load_jsonl(pack_dir + "/fixtures/tokens.jsonl");
  int bad_ids = 0, bad_lines = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    auto res = tok.encode(r.at("text").as_string());
    const auto& ref_ids = r.at("ids").as_array();
    const auto& ref_lines = r.at("lines").as_array();

    bool ids_ok = (res.ids.size() == ref_ids.size());
    for (size_t j = 0; ids_ok && j < res.ids.size(); ++j) {
      if (res.ids[j] != ref_ids[j].as_int()) ids_ok = false;
    }
    bool lines_ok = (res.lines.size() == ref_lines.size());
    for (size_t j = 0; lines_ok && j < res.lines.size(); ++j) {
      if (res.lines[j] != ref_lines[j].as_int()) lines_ok = false;
    }
    if (!ids_ok) {
      if (bad_ids < 5) {
        std::printf("FAIL ids row %zu: got %zu toks, ref %zu toks\n", i, res.ids.size(), ref_ids.size());
      }
      ++bad_ids;
    }
    if (!lines_ok) {
      if (bad_lines < 5) {
        std::printf("FAIL lines row %zu: got %zu, ref %zu\n", i, res.lines.size(), ref_lines.size());
        for (size_t j = 0; j < std::min(res.lines.size(), ref_lines.size()); ++j) {
          if (res.lines[j] != ref_lines[j].as_int()) {
            std::printf("  first diff at tok %zu (id=%d): got %d ref %lld\n",
                        j, res.ids[j], res.lines[j], static_cast<long long>(ref_lines[j].as_int()));
            break;
          }
        }
      }
      ++bad_lines;
    }
  }
  std::printf("tokenizer parity over %zu fixtures: ids %zu/%zu, line_ids %zu/%zu\n",
              rows.size(), rows.size() - bad_ids, rows.size(), rows.size() - bad_lines, rows.size());
  return (bad_ids == 0 && bad_lines == 0) ? 0 : 1;
}

int cmd_check_encoder(const std::string& pack_dir, int bits) {
  s1::RobertaTokenizer tok;
  tok.load(pack_dir + "/tokenizer.json");
  s1::GraniteEncoder enc;
  enc.load(pack_dir + "/encoder.safetensors", bits, mx::float16);

  s1::Json texts = s1::Json::parse(read_all(pack_dir + "/fixtures/hidden.json"));
  auto [ref_tensors, _] = mx::load_safetensors(pack_dir + "/fixtures/hidden.safetensors");
  (void)_;

  std::vector<std::vector<int32_t>> ids;
  for (const auto& t : texts.as_array()) ids.push_back(tok.encode(t.as_string()).ids);
  auto [h_raw, mask] = enc.encode_batch(ids);
  (void)mask;
  mx::array h_f32 = mx::astype(h_raw, mx::float32);
  mx::eval(h_f32);
  const float* hp = h_f32.data<float>();
  const int max_t = h_f32.shape(1);

  float global_min_cos = 1.0f;
  for (size_t i = 0; i < texts.size(); ++i) {
    mx::array ref = mx::astype(ref_tensors.at("hidden." + std::to_string(i)), mx::float32);
    mx::eval(ref);
    const float* rp = ref.data<float>();
    int n = static_cast<int>(ids[i].size());
    if (ref.shape(0) != n) {
      std::printf("FAIL hidden.%zu: token len %d vs ref %d\n", i, n, ref.shape(0));
      return 1;
    }
    float min_cos = 1.0f, sum_cos = 0.0f;
    for (int t = 0; t < n; ++t) {
      const float* a = hp + (i * static_cast<size_t>(max_t) + t) * 384;
      const float* b = rp + static_cast<size_t>(t) * 384;
      double dot = 0, na = 0, nb = 0;
      for (int d = 0; d < 384; ++d) { dot += a[d] * b[d]; na += a[d] * a[d]; nb += b[d] * b[d]; }
      float c = static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
      if (c < min_cos) min_cos = c;
      sum_cos += c;
    }
    if (min_cos < global_min_cos) global_min_cos = min_cos;
    std::printf("hidden.%zu (%d toks): min cos %.6f, mean cos %.6f\n", i, n, min_cos, sum_cos / n);
  }
  std::printf("encoder size: %.2f MiB (bits=%d), global min token cosine: %.6f\n",
              static_cast<double>(enc.nbytes()) / (1024.0 * 1024.0), bits, global_min_cos);
  return (global_min_cos > 0.999f) ? 0 : 1;
}

int cmd_parity(const std::string& pack_dir, const std::string& req_path,
               const std::string& ref_pred_path, int bits, int limit,
               const std::string& encoder_override) {
  s1::SystemOne eng;
  eng.load_pack(pack_dir, bits, encoder_override);

  // Load reference predictions (skip header line).
  std::map<std::pair<std::string, std::string>, std::map<std::string, double>> ref;
  for (const auto& row : load_jsonl(ref_pred_path)) {
    if (row.contains("header")) continue;
    std::map<std::string, double> dist;
    for (const auto& [o, bp] : row.at("distribution_bp").as_object()) {
      dist[o] = bp.as_double() / 10000.0;
    }
    ref.emplace(std::make_pair(row.at("request_id").as_string(), row.at("key").as_string()), std::move(dist));
  }

  auto reqs = load_jsonl(req_path, limit);
  std::vector<double> diffs;
  int agree = 0, total = 0;
  for (const auto& r : reqs) {
    auto out = eng.decide(r);
    const std::string& rid = r.at("request_id").as_string();
    for (const auto& [qk, dist] : out) {
      auto it = ref.find({rid, qk});
      if (it == ref.end()) continue;
      double max_d = 0.0;
      std::string best_ours, best_ref;
      double max_ours = -1.0, max_ref = -1.0;
      for (const auto& [oid, prob] : dist) {
        double rp = it->second.at(oid);
        double d = std::abs(prob - rp);
        if (d > max_d) max_d = d;
        if (prob > max_ours) { max_ours = prob; best_ours = oid; }
        if (rp > max_ref) { max_ref = rp; best_ref = oid; }
      }
      if (max_d > 0.01) {
        std::printf("  outlier %s/%s: max_d=%.5f ours=%s(%.4f) ref=%s(%.4f)\n",
                    rid.c_str(), qk.c_str(), max_d, best_ours.c_str(), max_ours, best_ref.c_str(), max_ref);
      }
      diffs.push_back(max_d);
      if (best_ours == best_ref) ++agree;
      ++total;
    }
  }
  std::sort(diffs.begin(), diffs.end());
  double med = diffs.empty() ? 0.0 : diffs[diffs.size() / 2];
  double mx_diff = diffs.empty() ? 0.0 : diffs.back();
  std::printf("C++ MLX end-to-end parity over %d questions (bits=%d): max |p - p_ref| %.5f, median %.5f, top-1 agreement %d/%d\n",
              total, bits, mx_diff, med, agree, total);
  return (agree == total && mx_diff < 0.01) ? 0 : 1;
}

int cmd_bench(const std::string& pack_dir, const std::string& req_path, int bits, int count) {
  auto info = mx::device_info();
  std::string dev_name = "unknown", arch = "unknown";
  if (auto it = info.find("device_name"); it != info.end() && std::holds_alternative<std::string>(it->second)) {
    dev_name = std::get<std::string>(it->second);
  }
  if (auto it = info.find("architecture"); it != info.end() && std::holds_alternative<std::string>(it->second)) {
    arch = std::get<std::string>(it->second);
  }
  std::printf("MLX C++ engine v%s | device: %s (%s)\n", mx::version(), dev_name.c_str(), arch.c_str());

  s1::SystemOne eng;
  eng.load_pack(pack_dir, bits);
  auto reqs = load_jsonl(req_path, count);

  // Warm static cache & Metal kernels across all situations (same as runtime_mlx.py --loop / --bench).
  for (size_t i = 0; i < std::min<size_t>(10, reqs.size()); ++i) eng.decide(reqs[i]);
  // Also measure both cold-static (first pass after 10 warmup) and fully-warm-static (as a game at load).
  std::vector<double> times;
  times.reserve(reqs.size());
  double q_total = 0;
  for (const auto& r : reqs) {
    auto t0 = std::chrono::steady_clock::now();
    eng.decide(r);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    times.push_back(ms);
    q_total += static_cast<double>(r.at("questions").size());
  }
  std::sort(times.begin(), times.end());
  auto pct = [&](double f) { return times[std::min<size_t>(static_cast<size_t>(f * times.size()), times.size() - 1)]; };
  std::printf("C++ MLX whole-decision bench (pass 1, %zu situations, %.1f q/sit, enc %.2f MiB, bits=%d): "
              "p50 %.2f ms, p95 %.2f ms, p99 %.2f ms, max %.2f ms\n",
              reqs.size(), q_total / reqs.size(),
              static_cast<double>(eng.encoder().nbytes()) / (1024.0 * 1024.0), bits,
              pct(0.50), pct(0.95), pct(0.99), times.back());

  // Pass 2: all static slots/questions/options already cached (game steady state; dynamic slots encoded every tick).
  times.clear();
  for (const auto& r : reqs) {
    auto t0 = std::chrono::steady_clock::now();
    eng.decide(r);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  std::printf("C++ MLX whole-decision bench (steady state, %zu situations, %.1f q/sit, enc %.2f MiB, bits=%d): "
              "p50 %.2f ms, p95 %.2f ms, p99 %.2f ms, max %.2f ms\n",
              reqs.size(), q_total / reqs.size(),
              static_cast<double>(eng.encoder().nbytes()) / (1024.0 * 1024.0), bits,
              pct(0.50), pct(0.95), pct(0.99), times.back());

  // Smoke-test C ABI as well.
  char err[256] = {0};
  s1_engine_t* c_eng = s1_load_pack(pack_dir.c_str(), bits, err, sizeof(err));
  if (!c_eng) {
    std::printf("FAIL C ABI load: %s\n", err);
    return 1;
  }
  char* out_json = s1_decide_json(c_eng, reqs[0].dump().c_str(), err, sizeof(err));
  if (!out_json) {
    std::printf("FAIL C ABI decide: %s\n", err);
    s1_free(c_eng);
    return 1;
  }
  std::printf("C ABI smoke test OK (%zu bytes JSON)\n", std::strlen(out_json));
  s1_free_string(out_json);
  s1_free(c_eng);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage:\n"
                 "  s1_cli check-tokenizer <pack-dir>\n"
                 "  s1_cli check-encoder <pack-dir> [bits=0|4|8|48]\n"
                 "  s1_cli parity <pack-dir> <requests.jsonl> <ref-preds.jsonl> [bits=48] [limit=60]\n"
                 "  s1_cli bench <pack-dir> <requests.jsonl> [bits=48] [count=200]\n"
                 "  s1_cli train <pack-dir> <data-dir> <out-dir> [bits=48] [epochs=80] [seed=0]\n");
    return 2;
  }
  try {
    std::string cmd = argv[1];
    if (cmd == "check-tokenizer" && argc >= 3) {
      return cmd_check_tokenizer(argv[2]);
    }
    if (cmd == "check-encoder" && argc >= 3) {
      int bits = (argc >= 4) ? std::stoi(argv[3]) : 0;
      return cmd_check_encoder(argv[2], bits);
    }
    if (cmd == "parity" && argc >= 5) {
      int bits = (argc >= 6) ? std::stoi(argv[5]) : 0;
      int limit = (argc >= 7) ? std::stoi(argv[6]) : 60;
      std::string enc_override = (argc >= 8) ? argv[7] : "";
      return cmd_parity(argv[2], argv[3], argv[4], bits, limit, enc_override);
    }
    if (cmd == "bench" && argc >= 4) {
      int bits = (argc >= 5) ? std::stoi(argv[4]) : 48;
      int count = (argc >= 6) ? std::stoi(argv[5]) : 200;
      return cmd_bench(argv[2], argv[3], bits, count);
    }
    if (cmd == "train" && argc >= 5) {
      s1::TrainConfig cfg;
      cfg.pack_dir = argv[2];
      cfg.data_dir = argv[3];
      cfg.out_dir = argv[4];
      if (argc >= 6) cfg.encoder_bits = std::stoi(argv[5]);
      if (argc >= 7) cfg.epochs = std::stoi(argv[6]);
      if (argc >= 8) cfg.seed = std::stoi(argv[7]);
      return s1::run_train(cfg);
    }
    std::fprintf(stderr, "Unknown command or missing arguments: %s\n", cmd.c_str());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
