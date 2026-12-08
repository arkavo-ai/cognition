#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace s1 {

struct Tokenized {
  std::vector<int32_t> ids;
  std::vector<int32_t> lines;  // line number per token; -1 for <s>, </s>, and trimmed whitespace-only tokens
};

class RobertaTokenizer {
 public:
  static constexpr int32_t BOS_ID = 0;
  static constexpr int32_t PAD_ID = 1;
  static constexpr int32_t EOS_ID = 2;
  static constexpr int32_t UNK_ID = 3;

  void load(const std::string& tokenizer_json_path);

  Tokenized encode(const std::string& text) const;

 private:
  struct PairHash {
    size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
      size_t h1 = std::hash<std::string>{}(p.first);
      size_t h2 = std::hash<std::string>{}(p.second);
      return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
  };

  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merges_;
  std::string byte_to_utf8_[256];
  std::unordered_map<std::string, uint8_t> utf8_to_byte_;

  mutable std::mutex bpe_mu_;
  mutable std::unordered_map<std::string, std::vector<std::string>> bpe_cache_;
  static constexpr size_t MAX_BPE_CACHE = 32768;

  void init_byte_tables();
  std::vector<std::string> bpe(const std::string& token_unicode) const;
};

}  // namespace s1
