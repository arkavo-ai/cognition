#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "encoder.hpp"
#include "json.hpp"
#include "mlx/mlx.h"
#include "tokenizer.hpp"

namespace s1 {

struct EncodedText {
  mlx::core::array cls{0.0f};      // [384] f32 L2-normalised on MLX device
  mlx::core::array tokens{0.0f};   // [T, 384] f32 L2-normalised per token on MLX device
  std::vector<int32_t> lines;      // [T] line ids
  int num_tokens = 0;
};

struct SimHead {
  mlx::core::array f_w{0.0f}, f_b{0.0f};
  mlx::core::array key_w{0.0f};
  mlx::core::array out_w{0.0f}, out_b{0.0f};
  mlx::core::array opt_bias_w{0.0f}, opt_bias_b{0.0f};
  mlx::core::array qf_w{0.0f}, qf_b{0.0f};
  mlx::core::array qkey_w{0.0f};
  mlx::core::array qout_w{0.0f}, qout_b{0.0f};
  mlx::core::array noul_bias_w{0.0f};

  mlx::core::array mu{0.0f}, sd{0.0f};
  mlx::core::array fm{0.0f}, fs{0.0f};
  mlx::core::array qm{0.0f}, qs{0.0f};

  int f_opt_dim = 16;
  int f_q_dim = 15;
  bool use_focus = false;
  float clip = 8.0f;

  void load(const std::string& head_safetensors_path);
  mlx::core::array forward(const mlx::core::array& options,
                           const mlx::core::array& f_opt,
                           const mlx::core::array& f_q,
                           const mlx::core::array& primitive,
                           const mlx::core::array& key_ids) const;
};

struct OptionSpec {
  std::string id;
  std::string text;
};

class SystemOne {
 public:
  static constexpr int DIM = 384;
  static constexpr int MAX_OPTIONS = 12;

  void load_pack(const std::string& pack_dir, int bits = 0,
                 const std::string& encoder_override = "");

  // Returns question_key -> list of (option_id, probability).
  std::map<std::string, std::vector<std::pair<std::string, float>>> decide(const Json& request);

  // Convenience JSON wrapper.
  std::string decide_json(const std::string& request_json);

  // Accessors for testing/benchmarking.
  const RobertaTokenizer& tokenizer() const { return tok_; }
  const GraniteEncoder& encoder() const { return enc_; }
  const SimHead& head() const { return head_; }
  size_t static_cache_size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cache_.size();
  }
  void clear_static_cache() {
    std::lock_guard<std::mutex> lock(mu_);
    static_cache_.clear();
  }

  static std::vector<OptionSpec> options_of(const Json& question);
  static std::string catalog_key(const std::string& key);

 private:
  RobertaTokenizer tok_;
  GraniteEncoder enc_;
  SimHead head_;

  std::vector<std::string> slots_;
  std::vector<std::string> dynamic_slots_;
  std::vector<std::string> focus_slots_;
  std::unordered_map<std::string, int32_t> key_map_;
  int32_t unknown_key_id_ = 0;

  static constexpr size_t MAX_STATIC_CACHE = 4096;
  mutable std::mutex mu_;
  std::unordered_map<std::string, EncodedText> static_cache_;

  std::vector<EncodedText> encode_texts(const std::vector<std::string>& texts) const;
  const EncodedText& get_static(const std::string& text);
  void warm_static(const std::vector<std::string>& texts);
  bool is_dynamic(const std::string& slot) const;
};

}  // namespace s1
