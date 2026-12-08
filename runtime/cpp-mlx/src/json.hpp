#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace s1 {

struct Json {
  using Null = std::monostate;
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;
  using Storage = std::variant<Null, bool, int64_t, double, std::string, Array, Object>;

  Storage data;

  Json() : data(Null{}) {}
  Json(std::nullptr_t) : data(Null{}) {}
  Json(bool b) : data(b) {}
  Json(int v) : data(static_cast<int64_t>(v)) {}
  Json(int64_t v) : data(v) {}
  Json(double v) : data(v) {}
  Json(const char* s) : data(std::string(s)) {}
  Json(std::string s) : data(std::move(s)) {}
  Json(Array a) : data(std::move(a)) {}
  Json(Object o) : data(std::move(o)) {}

  bool is_null() const { return std::holds_alternative<Null>(data); }
  bool is_bool() const { return std::holds_alternative<bool>(data); }
  bool is_int() const { return std::holds_alternative<int64_t>(data); }
  bool is_double() const { return std::holds_alternative<double>(data); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(data); }
  bool is_array() const { return std::holds_alternative<Array>(data); }
  bool is_object() const { return std::holds_alternative<Object>(data); }

  bool as_bool() const { return std::get<bool>(data); }
  int64_t as_int() const {
    if (is_int()) return std::get<int64_t>(data);
    return static_cast<int64_t>(std::get<double>(data));
  }
  double as_double() const {
    if (is_double()) return std::get<double>(data);
    return static_cast<double>(std::get<int64_t>(data));
  }
  const std::string& as_string() const { return std::get<std::string>(data); }
  const Array& as_array() const { return std::get<Array>(data); }
  Array& as_array() { return std::get<Array>(data); }
  const Object& as_object() const { return std::get<Object>(data); }
  Object& as_object() { return std::get<Object>(data); }

  bool contains(const std::string& k) const {
    if (!is_object()) return false;
    return as_object().count(k) > 0;
  }
  const Json& at(const std::string& k) const { return as_object().at(k); }
  const Json& operator[](const std::string& k) const { return as_object().at(k); }
  Json& operator[](const std::string& k) {
    if (is_null()) data = Object{};
    return as_object()[k];
  }
  const Json& operator[](size_t i) const { return as_array().at(i); }
  size_t size() const {
    if (is_array()) return as_array().size();
    if (is_object()) return as_object().size();
    if (is_string()) return as_string().size();
    return 0;
  }

  static Json parse(const std::string& s) {
    size_t pos = 0;
    Json v = parse_value(s, pos);
    skip_ws(s, pos);
    if (pos != s.size()) {
      throw std::runtime_error("JSON trailing data at offset " + std::to_string(pos));
    }
    return v;
  }

  std::string dump() const {
    std::string out;
    dump_to(out);
    return out;
  }

 private:
  static void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
      ++pos;
    }
  }

  static void append_utf8(std::string& out, uint32_t cp) {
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
  }

  static uint32_t parse_hex4(const std::string& s, size_t& pos) {
    if (pos + 4 > s.size()) throw std::runtime_error("JSON truncated \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s[pos++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
      else throw std::runtime_error("JSON invalid hex digit in \\u escape");
    }
    return v;
  }

  static std::string parse_string(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("JSON expected '\"'");
    ++pos;
    std::string out;
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos >= s.size()) throw std::runtime_error("JSON truncated escape");
        char e = s[pos++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4(s, pos);
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                pos += 2;
                uint32_t lo = parse_hex4(s, pos);
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                }
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: throw std::runtime_error("JSON bad escape");
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("JSON unterminated string");
  }

  static Json parse_number(const std::string& s, size_t& pos) {
    size_t start = pos;
    bool is_float = false;
    if (pos < s.size() && s[pos] == '-') ++pos;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    if (pos < s.size() && s[pos] == '.') {
      is_float = true;
      ++pos;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
      is_float = true;
      ++pos;
      if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    std::string sub = s.substr(start, pos - start);
    if (!is_float) {
      try {
        return Json(static_cast<int64_t>(std::stoll(sub)));
      } catch (...) {
      }
    }
    return Json(std::stod(sub));
  }

  static Json parse_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) throw std::runtime_error("JSON unexpected EOF");
    char c = s[pos];
    if (c == '"') return Json(parse_string(s, pos));
    if (c == '{') {
      ++pos;
      Object obj;
      skip_ws(s, pos);
      if (pos < s.size() && s[pos] == '}') {
        ++pos;
        return Json(std::move(obj));
      }
      while (true) {
        skip_ws(s, pos);
        std::string key = parse_string(s, pos);
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') throw std::runtime_error("JSON expected ':'");
        ++pos;
        obj.emplace(std::move(key), parse_value(s, pos));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
          ++pos;
          continue;
        }
        if (pos < s.size() && s[pos] == '}') {
          ++pos;
          return Json(std::move(obj));
        }
        throw std::runtime_error("JSON expected ',' or '}'");
      }
    }
    if (c == '[') {
      ++pos;
      Array arr;
      skip_ws(s, pos);
      if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return Json(std::move(arr));
      }
      while (true) {
        arr.push_back(parse_value(s, pos));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
          ++pos;
          continue;
        }
        if (pos < s.size() && s[pos] == ']') {
          ++pos;
          return Json(std::move(arr));
        }
        throw std::runtime_error("JSON expected ',' or ']'");
      }
    }
    if (c == 't' && s.compare(pos, 4, "true") == 0) { pos += 4; return Json(true); }
    if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; return Json(false); }
    if (c == 'n' && s.compare(pos, 4, "null") == 0) { pos += 4; return Json(nullptr); }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(s, pos);
    throw std::runtime_error(std::string("JSON unexpected char: ") + c);
  }

  static void dump_string(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
    }
    out.push_back('"');
  }

  void dump_to(std::string& out) const {
    if (is_null()) {
      out += "null";
    } else if (is_bool()) {
      out += as_bool() ? "true" : "false";
    } else if (is_int()) {
      out += std::to_string(as_int());
    } else if (is_double()) {
      char buf[64];
      double v = as_double();
      if (!std::isfinite(v)) v = 0.0;
      std::snprintf(buf, sizeof(buf), "%.9g", v);
      out += buf;
    } else if (is_string()) {
      dump_string(out, as_string());
    } else if (is_array()) {
      out.push_back('[');
      bool first = true;
      for (const auto& item : as_array()) {
        if (!first) out.push_back(',');
        first = false;
        item.dump_to(out);
      }
      out.push_back(']');
    } else if (is_object()) {
      out.push_back('{');
      bool first = true;
      for (const auto& [k, v] : as_object()) {
        if (!first) out.push_back(',');
        first = false;
        dump_string(out, k);
        out.push_back(':');
        v.dump_to(out);
      }
      out.push_back('}');
    }
  }
};

}  // namespace s1
