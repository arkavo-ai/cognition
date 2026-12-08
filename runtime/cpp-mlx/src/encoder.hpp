#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace s1 {

struct QuantLinear {
  bool quantized = false;
  int bits = 0;
  int group_size = 64;
  mlx::core::array weight{0.0f};
  mlx::core::array scales{0.0f};
  mlx::core::array biases{0.0f};
  mlx::core::array bias{0.0f};

  mlx::core::array forward(const mlx::core::array& x) const;
  size_t nbytes() const;
};

struct QuantEmbedding {
  bool quantized = false;
  int bits = 0;
  int group_size = 64;
  mlx::core::array weight{0.0f};
  mlx::core::array scales{0.0f};
  mlx::core::array biases{0.0f};

  mlx::core::array forward(const mlx::core::array& ids) const;
  size_t nbytes() const;
};

struct EncoderLayer {
  QuantLinear query, key, value, attn_out;
  mlx::core::array attn_norm_w{0.0f}, attn_norm_b{0.0f};
  QuantLinear ff_in, ff_out;
  mlx::core::array ff_norm_w{0.0f}, ff_norm_b{0.0f};

  mlx::core::array forward(const mlx::core::array& x, const mlx::core::array& mask,
                           int num_heads, float eps) const;
  size_t nbytes() const;
};

class GraniteEncoder {
 public:
  static constexpr int DIM = 384;
  static constexpr int NUM_HEADS = 12;
  static constexpr int NUM_LAYERS = 6;
  static constexpr int PAD_ID = 1;
  static constexpr float LN_EPS = 1e-12f;

  // Load weights from pack encoder.safetensors or raw HF model.safetensors.
  // bits: 0=fp16, 4=int4, 8=int8, 48=4-bit word embedding + 8-bit layers.
  void load(const std::string& safetensors_path, int bits = 48,
            mlx::core::Dtype dtype = mlx::core::float16);

  // ids, attention_mask: int32 [B, T]. Returns [B, T, 384] in working dtype.
  mlx::core::array forward(const mlx::core::array& ids,
                           const mlx::core::array& attention_mask) const;

  // Convenience helper: pad token ID batches and encode.
  std::pair<mlx::core::array, mlx::core::array> encode_batch(
      const std::vector<std::vector<int32_t>>& id_batches) const;

  size_t nbytes() const;

 private:
  QuantEmbedding word_;
  QuantEmbedding position_;
  QuantEmbedding token_type_;
  mlx::core::array emb_norm_w_{0.0f}, emb_norm_b_{0.0f};
  std::vector<EncoderLayer> layers_;
};

}  // namespace s1
