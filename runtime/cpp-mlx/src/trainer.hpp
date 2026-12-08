#pragma once

#include <string>

namespace s1 {

struct TrainConfig {
  std::string pack_dir;         // provides tokenizer.json, encoder.safetensors, manifest.json
  std::string data_dir;         // datasets/e2b-s1 (stage2-train/heldout requests + targets)
  std::string out_dir;          // where to write trained head.safetensors + summary
  int encoder_bits = 48;
  bool focus = true;
  int epochs = 80;
  int batch_size = 64;
  float lr = 1e-3f;
  float weight_decay = 0.05f;
  float dropout = 0.2f;
  int rank = 32;
  int seed = 0;
};

int run_train(const TrainConfig& cfg);

}  // namespace s1
