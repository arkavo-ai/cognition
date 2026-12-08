#include "encoder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace mx = mlx::core;

namespace s1 {

namespace {

mx::array gelu_exact(const mx::array& x) {
  static auto compiled_gelu = mx::compile(
      [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        const mx::array& v = in[0];
        static constexpr float INV_SQRT2 = 0.70710678118654752440f;
        mx::array half = mx::array(0.5f, v.dtype());
        mx::array one = mx::array(1.0f, v.dtype());
        mx::array inv_s2 = mx::array(INV_SQRT2, v.dtype());
        return {mx::multiply(mx::multiply(v, half), mx::add(one, mx::erf(mx::multiply(v, inv_s2))))};
      },
      /*shapeless=*/true);
  return compiled_gelu({x})[0];
}

QuantLinear make_linear(const mx::array& w, const mx::array& b, int bits, mx::Dtype dtype) {
  QuantLinear lin;
  mx::array wf = mx::astype(w, dtype);
  lin.bias = mx::astype(b, dtype);
  if (bits == 4 || bits == 8) {
    auto q = mx::quantize(wf, 64, bits, "affine");
    lin.quantized = true;
    lin.bits = bits;
    lin.group_size = 64;
    lin.weight = q[0];
    lin.scales = q[1];
    lin.biases = q[2];
  } else {
    lin.quantized = false;
    lin.weight = wf;
  }
  return lin;
}

QuantEmbedding make_embedding(const mx::array& w, int bits, mx::Dtype dtype) {
  QuantEmbedding emb;
  mx::array wf = mx::astype(w, dtype);
  if (bits == 4 || bits == 8) {
    auto q = mx::quantize(wf, 64, bits, "affine");
    emb.quantized = true;
    emb.bits = bits;
    emb.group_size = 64;
    emb.weight = q[0];
    emb.scales = q[1];
    emb.biases = q[2];
  } else {
    emb.quantized = false;
    emb.weight = wf;
  }
  return emb;
}

const mx::array& fetch(const std::unordered_map<std::string, mx::array>& tensors,
                       const std::string& pack_name,
                       const std::string& hf_name) {
  auto it = tensors.find(pack_name);
  if (it != tensors.end()) return it->second;
  it = tensors.find(hf_name);
  if (it != tensors.end()) return it->second;
  throw std::runtime_error("Missing tensor: " + pack_name + " (or " + hf_name + ")");
}

}  // namespace

mx::array QuantLinear::forward(const mx::array& x) const {
  mx::array y = quantized
                    ? mx::quantized_matmul(x, weight, scales, biases, true, group_size, bits, "affine")
                    : mx::matmul(x, mx::transpose(weight));
  return mx::add(y, bias);
}

size_t QuantLinear::nbytes() const {
  size_t s = weight.nbytes() + bias.nbytes();
  if (quantized) s += scales.nbytes() + biases.nbytes();
  return s;
}

mx::array QuantEmbedding::forward(const mx::array& ids) const {
  if (!quantized) {
    return mx::take(weight, ids, 0);
  }
  mx::array w = mx::take(weight, ids, 0);
  mx::array sc = mx::take(scales, ids, 0);
  mx::array bi = mx::take(biases, ids, 0);
  return mx::dequantize(w, sc, bi, group_size, bits, "affine");
}

size_t QuantEmbedding::nbytes() const {
  size_t s = weight.nbytes();
  if (quantized) s += scales.nbytes() + biases.nbytes();
  return s;
}

mx::array EncoderLayer::forward(const mx::array& x, const mx::array& mask,
                                int num_heads, float eps) const {
  const int b = x.shape(0);
  const int t = x.shape(1);
  const int d = x.shape(2);
  const int hd = d / num_heads;

  auto split = [&](const mx::array& y) {
    return mx::transpose(mx::reshape(y, {b, t, num_heads, hd}), {0, 2, 1, 3});
  };

  mx::array q = split(query.forward(x));
  mx::array k = split(key.forward(x));
  mx::array v = split(value.forward(x));

  float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  mx::array a = mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "", mask);
  a = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {b, t, d});

  mx::array h = mx::fast::layer_norm(mx::add(x, attn_out.forward(a)), attn_norm_w, attn_norm_b, eps);
  mx::array ff = ff_out.forward(gelu_exact(ff_in.forward(h)));
  return mx::fast::layer_norm(mx::add(h, ff), ff_norm_w, ff_norm_b, eps);
}

size_t EncoderLayer::nbytes() const {
  return query.nbytes() + key.nbytes() + value.nbytes() + attn_out.nbytes() +
         attn_norm_w.nbytes() + attn_norm_b.nbytes() +
         ff_in.nbytes() + ff_out.nbytes() + ff_norm_w.nbytes() + ff_norm_b.nbytes();
}

void GraniteEncoder::load(const std::string& safetensors_path, int bits, mx::Dtype dtype) {
  auto [tensors, metadata] = mx::load_safetensors(safetensors_path);
  (void)metadata;

  int word_bits = (bits == 48) ? 4 : bits;
  int other_emb_bits = (bits == 48) ? 8 : bits;
  int layer_bits = (bits == 48) ? 8 : bits;

  word_ = make_embedding(fetch(tensors, "word.weight", "embeddings.word_embeddings.weight"), word_bits, dtype);
  position_ = make_embedding(fetch(tensors, "position.weight", "embeddings.position_embeddings.weight"), other_emb_bits, dtype);
  token_type_ = make_embedding(fetch(tensors, "token_type.weight", "embeddings.token_type_embeddings.weight"), other_emb_bits, dtype);
  emb_norm_w_ = mx::astype(fetch(tensors, "emb_norm.weight", "embeddings.LayerNorm.weight"), dtype);
  emb_norm_b_ = mx::astype(fetch(tensors, "emb_norm.bias", "embeddings.LayerNorm.bias"), dtype);

  layers_.clear();
  layers_.reserve(NUM_LAYERS);
  for (int i = 0; i < NUM_LAYERS; ++i) {
    std::string p = "layers." + std::to_string(i) + ".";
    std::string h = "encoder.layer." + std::to_string(i) + ".";
    EncoderLayer l;
    l.query = make_linear(fetch(tensors, p + "query.weight", h + "attention.self.query.weight"),
                          fetch(tensors, p + "query.bias", h + "attention.self.query.bias"), layer_bits, dtype);
    l.key = make_linear(fetch(tensors, p + "key.weight", h + "attention.self.key.weight"),
                        fetch(tensors, p + "key.bias", h + "attention.self.key.bias"), layer_bits, dtype);
    l.value = make_linear(fetch(tensors, p + "value.weight", h + "attention.self.value.weight"),
                          fetch(tensors, p + "value.bias", h + "attention.self.value.bias"), layer_bits, dtype);
    l.attn_out = make_linear(fetch(tensors, p + "attn_out.weight", h + "attention.output.dense.weight"),
                             fetch(tensors, p + "attn_out.bias", h + "attention.output.dense.bias"), layer_bits, dtype);
    l.attn_norm_w = mx::astype(fetch(tensors, p + "attn_norm.weight", h + "attention.output.LayerNorm.weight"), dtype);
    l.attn_norm_b = mx::astype(fetch(tensors, p + "attn_norm.bias", h + "attention.output.LayerNorm.bias"), dtype);
    l.ff_in = make_linear(fetch(tensors, p + "ff_in.weight", h + "intermediate.dense.weight"),
                          fetch(tensors, p + "ff_in.bias", h + "intermediate.dense.bias"), layer_bits, dtype);
    l.ff_out = make_linear(fetch(tensors, p + "ff_out.weight", h + "output.dense.weight"),
                           fetch(tensors, p + "ff_out.bias", h + "output.dense.bias"), layer_bits, dtype);
    l.ff_norm_w = mx::astype(fetch(tensors, p + "ff_norm.weight", h + "output.LayerNorm.weight"), dtype);
    l.ff_norm_b = mx::astype(fetch(tensors, p + "ff_norm.bias", h + "output.LayerNorm.bias"), dtype);
    layers_.push_back(std::move(l));
  }

  // Materialize all weights on device.
  std::vector<mx::array> to_eval = {word_.weight, position_.weight, token_type_.weight, emb_norm_w_, emb_norm_b_};
  if (word_.quantized) { to_eval.push_back(word_.scales); to_eval.push_back(word_.biases); }
  if (position_.quantized) { to_eval.push_back(position_.scales); to_eval.push_back(position_.biases); }
  if (token_type_.quantized) { to_eval.push_back(token_type_.scales); to_eval.push_back(token_type_.biases); }
  for (const auto& l : layers_) {
    for (const QuantLinear* lin : {&l.query, &l.key, &l.value, &l.attn_out, &l.ff_in, &l.ff_out}) {
      to_eval.push_back(lin->weight);
      to_eval.push_back(lin->bias);
      if (lin->quantized) { to_eval.push_back(lin->scales); to_eval.push_back(lin->biases); }
    }
    to_eval.push_back(l.attn_norm_w);
    to_eval.push_back(l.attn_norm_b);
    to_eval.push_back(l.ff_norm_w);
    to_eval.push_back(l.ff_norm_b);
  }
  mx::eval(to_eval);
}

mx::array GraniteEncoder::forward(const mx::array& ids, const mx::array& attention_mask) const {
  const int b = ids.shape(0);
  const int t = ids.shape(1);

  // RoBERTa positions: cumsum(mask, axis=1) * mask + PAD_ID
  mx::array positions = mx::add(mx::multiply(mx::cumsum(attention_mask, 1), attention_mask),
                                mx::array(PAD_ID, mx::int32));
  mx::array zeros = mx::zeros_like(ids);
  mx::array x = mx::add(mx::add(word_.forward(ids), position_.forward(positions)),
                        token_type_.forward(zeros));
  x = mx::fast::layer_norm(x, emb_norm_w_, emb_norm_b_, LN_EPS);

  mx::array mask4d = mx::reshape(attention_mask, {b, 1, 1, t});
  mx::array attn_mask = mx::astype(
      mx::where(mx::greater(mask4d, mx::array(0, mx::int32)), mx::array(0.0f), mx::array(-1e9f)),
      x.dtype());

  for (const auto& l : layers_) {
    x = l.forward(x, attn_mask, NUM_HEADS, LN_EPS);
  }
  return x;
}

std::pair<mx::array, mx::array> GraniteEncoder::encode_batch(
    const std::vector<std::vector<int32_t>>& id_batches) const {
  const int b = static_cast<int>(id_batches.size());
  int max_t = 0;
  for (const auto& v : id_batches) {
    max_t = std::max(max_t, static_cast<int>(v.size()));
  }
  std::vector<int32_t> flat_ids(static_cast<size_t>(b) * max_t, PAD_ID);
  std::vector<int32_t> flat_mask(static_cast<size_t>(b) * max_t, 0);
  for (int i = 0; i < b; ++i) {
    const auto& v = id_batches[i];
    for (size_t j = 0; j < v.size(); ++j) {
      flat_ids[static_cast<size_t>(i) * max_t + j] = v[j];
      flat_mask[static_cast<size_t>(i) * max_t + j] = 1;
    }
  }
  mx::array ids(flat_ids.data(), {b, max_t}, mx::int32);
  mx::array mask(flat_mask.data(), {b, max_t}, mx::int32);
  return {forward(ids, mask), mask};
}

size_t GraniteEncoder::nbytes() const {
  size_t s = word_.nbytes() + position_.nbytes() + token_type_.nbytes() +
             emb_norm_w_.nbytes() + emb_norm_b_.nbytes();
  for (const auto& l : layers_) s += l.nbytes();
  return s;
}

}  // namespace s1
