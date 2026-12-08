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

struct SimAttnHead {
  // Geometry + soft-focus branch
  mlx::core::array f_w{0.0f}, f_b{0.0f};
  mlx::core::array qw_w{0.0f}, qw_b{0.0f};
  mlx::core::array out_w{0.0f}, out_b{0.0f};
  mlx::core::array opt_bias_w{0.0f}, opt_bias_b{0.0f};
  mlx::core::array qf_w{0.0f}, qf_b{0.0f};
  mlx::core::array qw2_w{0.0f}, qw2_b{0.0f};
  mlx::core::array qout_w{0.0f}, qout_b{0.0f};
  mlx::core::array noul_bias_w{0.0f}, noul_bias_b{0.0f};

  // Compact cross-attention semantic reader
  mlx::core::array proj_w{0.0f}, proj_b{0.0f};
  mlx::core::array slot_emb_w{0.0f};
  mlx::core::array mem_norm_w{0.0f}, mem_norm_b{0.0f};
  mlx::core::array mem_gate_w{0.0f}, mem_gate_b{0.0f};
  mlx::core::array q_proj_w{0.0f}, q_proj_b{0.0f};
  mlx::core::array q_norm_w{0.0f}, q_norm_b{0.0f};
  mlx::core::array opt_proj_w{0.0f}, opt_proj_b{0.0f};
  mlx::core::array sit_mix_w{0.0f}, sit_mix_b{0.0f};
  mlx::core::array sit_norm_w{0.0f}, sit_norm_b{0.0f};

  // Semantic heads + ordinal cutpoints + escalation head
  mlx::core::array noul_sem_w{0.0f}, noul_sem_b{0.0f};
  mlx::core::array score_sem_w{0.0f}, score_sem_b{0.0f};
  mlx::core::array cut0_w{0.0f}, cut0_b{0.0f};
  mlx::core::array cut_gaps_w{0.0f}, cut_gaps_b{0.0f};
  mlx::core::array esc_in_w{0.0f}, esc_in_b{0.0f};
  mlx::core::array esc_out_w{0.0f}, esc_out_b{0.0f};

  mlx::core::array mu{0.0f}, sd{0.0f};
  mlx::core::array fm{0.0f}, fs{0.0f};
  mlx::core::array qm{0.0f}, qs{0.0f};

  int f_opt_dim = 46;
  int f_q_dim = 27;
  int sem_dim = 64;
  float clip = 8.0f;

  void load(const std::string& head_safetensors_path);
  mlx::core::array forward(const mlx::core::array& slots,
                           const mlx::core::array& slot_mask,
                           const mlx::core::array& focus_vecs,
                           const mlx::core::array& focus_mask,
                           const mlx::core::array& question,
                           const mlx::core::array& options,
                           const mlx::core::array& option_mask,
                           const mlx::core::array& real,
                           const mlx::core::array& f_opt_raw,
                           const mlx::core::array& f_q_raw,
                           const mlx::core::array& primitive) const;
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
  SimAttnHead simattn_;
  std::string model_type_ = "sim";
  bool multi_role_ = false;
  bool soft_focus_ = false;
  float soft_focus_beta_ = 25.0f;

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
