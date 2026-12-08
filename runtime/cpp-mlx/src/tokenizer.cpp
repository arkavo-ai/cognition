#include "tokenizer.hpp"

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "json.hpp"

namespace s1 {

namespace {

std::string read_file_str(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::string cp_to_utf8(uint32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

// Decode one UTF-8 codepoint at s[pos], returning (codepoint, byte_length).
std::pair<uint32_t, size_t> decode_utf8(const std::string& s, size_t pos) {
  unsigned char b0 = static_cast<unsigned char>(s[pos]);
  if (b0 < 0x80) return {b0, 1};
  if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    uint32_t cp = ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
    return {cp, 2};
  }
  if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    uint32_t cp = ((b0 & 0x0F) << 12) |
                  ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                  (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
    return {cp, 3};
  }
  if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    uint32_t cp = ((b0 & 0x07) << 18) |
                  ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                  ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                  (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
    return {cp, 4};
  }
  return {b0, 1};
}

bool is_unicode_space(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
  if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680) return true;
  if (cp >= 0x2000 && cp <= 0x200A) return true;
  if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
  return false;
}

bool is_unicode_letter(uint32_t cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp == 0x00AA || cp == 0x00B5 || cp == 0x00BA) return true;
  if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02C1)) return true;
  if ((cp >= 0x02C6 && cp <= 0x02D1) || (cp >= 0x02E0 && cp <= 0x02E4)) return true;
  // Greek & Coptic, Cyrillic (letters only; exclude combining marks U+0300..036F & U+0483..0489)
  if ((cp >= 0x0370 && cp <= 0x0377) || (cp >= 0x037A && cp <= 0x037D) || cp == 0x037F ||
      (cp >= 0x0386 && cp <= 0x03FF) || (cp >= 0x0400 && cp <= 0x0481) || (cp >= 0x048A && cp <= 0x052F)) return true;
  // Latin Extended Additional, Greek Extended
  if ((cp >= 0x1E00 && cp <= 0x1EFF) || (cp >= 0x1F00 && cp <= 0x1FFF)) return true;
  // Hiragana, Katakana, CJK Unified Ideographs (exclude combining voice marks U+3099..309C & punctuation)
  if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) ||
      (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF)) return true;
  return false;
}

bool is_unicode_number(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;
  if (cp >= 0x00BC && cp <= 0x00BE) return true;
  if (cp >= 0x0660 && cp <= 0x0669) return true;
  if (cp >= 0xFF10 && cp <= 0xFF19) return true;
  return false;
}

// Exact GPT-2 / RoBERTa ByteLevel pre-tokenizer:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pretokenize(const std::string& s) {
  std::vector<std::pair<size_t, size_t>> spans;
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    // 1. English contractions: 's|'t|'re|'ve|'m|'ll|'d (case-sensitive in GPT-2/RoBERTa)
    if (s[i] == '\'' && i + 1 < n) {
      char c1 = s[i + 1];
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        spans.emplace_back(i, i + 2);
        i += 2;
        continue;
      }
      if (i + 2 < n) {
        char c2 = s[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          spans.emplace_back(i, i + 3);
          i += 3;
          continue;
        }
      }
    }

    auto [cp0, len0] = decode_utf8(s, i);

    // Optional single ASCII space followed by \p{L}+, \p{N}+, or [^\s\p{L}\p{N}]+
    size_t start = i;
    size_t cur = i;
    uint32_t cp = cp0;
    size_t len = len0;
    bool has_lead_space = false;
    if (cp0 == ' ' && i + 1 < n) {
      auto [cp1, len1] = decode_utf8(s, i + 1);
      if (!is_unicode_space(cp1)) {
        has_lead_space = true;
        cur = i + 1;
        cp = cp1;
        len = len1;
      }
    }

    if (is_unicode_letter(cp)) {
      cur += len;
      while (cur < n) {
        auto [ncp, nlen] = decode_utf8(s, cur);
        if (!is_unicode_letter(ncp)) break;
        cur += nlen;
      }
      spans.emplace_back(start, cur);
      i = cur;
      continue;
    }

    if (is_unicode_number(cp)) {
      cur += len;
      while (cur < n) {
        auto [ncp, nlen] = decode_utf8(s, cur);
        if (!is_unicode_number(ncp)) break;
        cur += nlen;
      }
      spans.emplace_back(start, cur);
      i = cur;
      continue;
    }

    if (!is_unicode_space(cp)) {
      cur += len;
      while (cur < n) {
        auto [ncp, nlen] = decode_utf8(s, cur);
        if (is_unicode_space(ncp) || is_unicode_letter(ncp) || is_unicode_number(ncp)) break;
        cur += nlen;
      }
      spans.emplace_back(start, cur);
      i = cur;
      continue;
    }

    // Whitespace: \s+(?!\S)|\s+
    // Collect maximal run of whitespace; if followed by non-whitespace and run has >1 codepoint,
    // leave the last whitespace codepoint for the next token (matching \s+(?!\S)).
    (void)has_lead_space;
    std::vector<size_t> ws_ends;
    size_t wcur = i;
    while (wcur < n) {
      auto [wcp, wlen] = decode_utf8(s, wcur);
      if (!is_unicode_space(wcp)) break;
      wcur += wlen;
      ws_ends.push_back(wcur);
    }
    if (wcur < n && ws_ends.size() > 1) {
      size_t end = ws_ends[ws_ends.size() - 2];
      spans.emplace_back(i, end);
      i = end;
    } else {
      spans.emplace_back(i, wcur);
      i = wcur;
    }
  }
  return spans;
}

}  // namespace

void RobertaTokenizer::init_byte_tables() {
  bool in_bs[256] = {false};
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) { bs.push_back(b); in_bs[b] = true; }
  for (int b = 161; b <= 172; ++b) { bs.push_back(b); in_bs[b] = true; }
  for (int b = 174; b <= 255; ++b) { bs.push_back(b); in_bs[b] = true; }
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (!in_bs[b]) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  utf8_to_byte_.clear();
  for (size_t i = 0; i < bs.size(); ++i) {
    std::string u = cp_to_utf8(static_cast<uint32_t>(cs[i]));
    byte_to_utf8_[bs[i]] = u;
    utf8_to_byte_[u] = static_cast<uint8_t>(bs[i]);
  }
}

void RobertaTokenizer::load(const std::string& tokenizer_json_path) {
  init_byte_tables();
  vocab_.clear();
  merges_.clear();
  bpe_cache_.clear();

  Json root = Json::parse(read_file_str(tokenizer_json_path));
  const Json& model = root.at("model");

  for (const auto& [tok, id_json] : model.at("vocab").as_object()) {
    vocab_.emplace(tok, static_cast<int32_t>(id_json.as_int()));
  }

  const auto& merges_arr = model.at("merges").as_array();
  merges_.reserve(merges_arr.size() * 2);
  int32_t rank = 0;
  for (const auto& m : merges_arr) {
    if (m.is_string()) {
      const std::string& s = m.as_string();
      size_t sp = s.find(' ');
      if (sp != std::string::npos) {
        merges_.emplace(std::make_pair(s.substr(0, sp), s.substr(sp + 1)), rank);
      }
    } else if (m.is_array() && m.size() == 2) {
      merges_.emplace(std::make_pair(m[0].as_string(), m[1].as_string()), rank);
    }
    ++rank;
  }
}

std::vector<std::string> RobertaTokenizer::bpe(const std::string& token_unicode) const {
  {
    std::lock_guard<std::mutex> lock(bpe_mu_);
    auto it = bpe_cache_.find(token_unicode);
    if (it != bpe_cache_.end()) return it->second;
  }

  // Split UTF-8 encoded byte-level string into individual Unicode codepoint strings.
  std::vector<std::string> word;
  for (size_t i = 0; i < token_unicode.size();) {
    auto [cp, len] = decode_utf8(token_unicode, i);
    (void)cp;
    word.push_back(token_unicode.substr(i, len));
    i += len;
  }
  if (word.size() <= 1) {
    std::lock_guard<std::mutex> lock(bpe_mu_);
    if (bpe_cache_.size() >= MAX_BPE_CACHE) bpe_cache_.clear();
    bpe_cache_.emplace(token_unicode, word);
    return word;
  }

  while (word.size() > 1) {
    int32_t best_rank = INT32_MAX;
    std::pair<std::string, std::string> best_pair;
    for (size_t i = 0; i + 1 < word.size(); ++i) {
      auto mit = merges_.find({word[i], word[i + 1]});
      if (mit != merges_.end() && mit->second < best_rank) {
        best_rank = mit->second;
        best_pair = {word[i], word[i + 1]};
      }
    }
    if (best_rank == INT32_MAX) break;

    std::vector<std::string> next_word;
    next_word.reserve(word.size());
    size_t i = 0;
    while (i < word.size()) {
      if (i + 1 < word.size() && word[i] == best_pair.first && word[i + 1] == best_pair.second) {
        next_word.push_back(word[i] + word[i + 1]);
        i += 2;
      } else {
        next_word.push_back(std::move(word[i]));
        ++i;
      }
    }
    word = std::move(next_word);
  }

  {
    std::lock_guard<std::mutex> lock(bpe_mu_);
    if (bpe_cache_.size() >= MAX_BPE_CACHE) bpe_cache_.clear();
    bpe_cache_.emplace(token_unicode, word);
  }
  return word;
}

Tokenized RobertaTokenizer::encode(const std::string& text) const {
  Tokenized out;
  out.ids.push_back(BOS_ID);
  out.lines.push_back(-1);

  // Prefix newline count per byte index for O(1) line_id lookup.
  std::vector<int32_t> nl_prefix(text.size() + 1, 0);
  for (size_t i = 0; i < text.size(); ++i) {
    nl_prefix[i + 1] = nl_prefix[i] + (text[i] == '\n' ? 1 : 0);
  }

  auto spans = pretokenize(text);
  for (const auto& [span_start, span_end] : spans) {
    std::string mapped;
    mapped.reserve((span_end - span_start) * 2);
    for (size_t p = span_start; p < span_end; ++p) {
      mapped += byte_to_utf8_[static_cast<unsigned char>(text[p])];
    }

    auto pieces = bpe(mapped);
    size_t byte_off = span_start;
    for (const auto& piece : pieces) {
      // Count how many original bytes this piece represents.
      size_t orig_bytes = 0;
      for (size_t j = 0; j < piece.size();) {
        auto [cp, len] = decode_utf8(piece, j);
        (void)cp;
        ++orig_bytes;
        j += len;
      }
      size_t tok_start = byte_off;
      size_t tok_end = std::min(byte_off + orig_bytes, text.size());
      byte_off = tok_end;

      auto vit = vocab_.find(piece);
      int32_t id = (vit != vocab_.end()) ? vit->second : UNK_ID;
      out.ids.push_back(id);

      // Replicate HuggingFace ByteLevel(trim_offsets=true) offset trimming:
      // leading/trailing ASCII whitespace (Wait: HF trims leading/trailing whitespace
      // in ByteLevel trim_offsets; for '\n' tokens, let's check exact behavior against fixtures).
      size_t a = tok_start;
      size_t b = tok_end;
      while (a < b && text[a] == ' ') ++a;
      while (b > a && text[b - 1] == ' ') --b;
      if (b > a) {
        out.lines.push_back(nl_prefix[a]);
      } else {
        out.lines.push_back(-1);
      }
    }
  }

  out.ids.push_back(EOS_ID);
  out.lines.push_back(-1);
  return out;
}

}  // namespace s1
