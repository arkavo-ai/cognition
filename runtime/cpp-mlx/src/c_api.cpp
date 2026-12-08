#include "system_one.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "system_one.hpp"

struct s1_engine {
  s1::SystemOne impl;
};

namespace {

void write_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

}  // namespace

extern "C" {

s1_engine_t* s1_load_pack(const char* pack_dir, int bits, char* err_buf, size_t err_cap) {
  if (!pack_dir) {
    write_err(err_buf, err_cap, "pack_dir is NULL");
    return nullptr;
  }
  try {
    auto* eng = new s1_engine();
    eng->impl.load_pack(pack_dir, bits);
    return eng;
  } catch (const std::exception& e) {
    write_err(err_buf, err_cap, e.what());
    return nullptr;
  }
}

char* s1_decide_json(s1_engine_t* engine, const char* request_json, char* err_buf, size_t err_cap) {
  if (!engine || !request_json) {
    write_err(err_buf, err_cap, "engine or request_json is NULL");
    return nullptr;
  }
  try {
    std::string out = engine->impl.decide_json(request_json);
    char* res = static_cast<char*>(std::malloc(out.size() + 1));
    if (!res) {
      write_err(err_buf, err_cap, "out of memory");
      return nullptr;
    }
    std::memcpy(res, out.c_str(), out.size() + 1);
    return res;
  } catch (const std::exception& e) {
    write_err(err_buf, err_cap, e.what());
    return nullptr;
  }
}

void s1_free_string(char* str) {
  std::free(str);
}

void s1_clear_cache(s1_engine_t* engine) {
  if (engine) engine->impl.clear_static_cache();
}

void s1_free(s1_engine_t* engine) {
  delete engine;
}

}  // extern "C"
