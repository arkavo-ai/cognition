# System One C/C++ MLX Runtime & Trainer

Native C++20 implementation of Arkavo System One built directly against Apple MLX (`libmlx.dylib` + `mlx.metallib`),
with a C ABI (`include/system_one.h`) ready to link from Swift (`arkavo-agent`), Rust, or C — zero Python runtime
dependencies.

## Components

- `include/system_one.h`, `src/c_api.cpp`: C ABI (`s1_load_pack`, `s1_decide_json`, `s1_free_string`, `s1_free`).
- `src/json.hpp`: Zero-dependency RFC 8259 JSON parser/serializer.
- `src/tokenizer.{hpp,cpp}`: Native RoBERTa ByteLevel BPE tokenizer reading Hugging Face `tokenizer.json`, including
  exact `line_ids` for `--focus` late interaction.
- `src/encoder.{hpp,cpp}`: Native MLX C++ `granite-embedding-30m-english` (RoBERTa 6L/384d/12h), supporting FP16 (`0`),
  INT8 (`8`), INT4 (`4`), and mixed 4-bit embedding table + 8-bit transformer layers (`48`, 21.37 MiB).
- `src/system_one.{hpp,cpp}`: Full System One decision engine (static slot/question/option caching, dynamic slot batch
  encoding, GPU similarity & `--focus` line features, `Sim` head).
- `src/trainer.{hpp,cpp}`: Native MLX C++ GPU autograd trainer (`mlx::core::value_and_grad` + decoupled AdamW) that
  encodes raw JSONL texts, computes training-split normalisation, selects on per-primitive held-out NLL, and writes a
  portable `head.safetensors`.
- `src/main.cpp`: `s1_cli` verification, benchmarking, and training tool.

## Build

```sh
cmake -S runtime/cpp-mlx -B runtime/cpp-mlx/build [-DMLX_PREFIX=/path/to/mlx]
cmake --build runtime/cpp-mlx/build -j8
```

`CMakeLists.txt` auto-discovers `libmlx.dylib` from `MLX_PREFIX`, Homebrew, or `~/.cache/uv/archive-v0/*/mlx`.

## Verified parity & benchmarks (M4 Max, `sim-focus-int48-s0`, MLX v0.32.5)

- **Engine:** `ml-explore/mlx` **v0.32.5** (latest release, 2026-11-25), using Metal 4 / NAX-capable kernels,
  `fast::scaled_dot_product_attention`, `fast::layer_norm`, and `mlx::core::compile` kernel fusion for GELU, token
  L2-normalisation, standardisation, head, and softmax.

| Check | C++ MLX (`s1_cli`) | Python reference (`runtime_mlx.py`) |
| --- | --- | --- |
| Tokenizer IDs (`pack/fixtures/tokens.jsonl`) | **1259 / 1259** exact | 1259 / 1259 |
| Tokenizer `line_ids` (`pack/fixtures/tokens.jsonl`) | **1259 / 1259** exact | 1259 / 1259 |
| Encoder token cosine (`pack/fixtures/hidden.safetensors`, FP16 pack) | **min 0.999998 / mean 1.000000** | 1.0000 |
| End-to-end held-out parity (206 questions, raw HF weights `bits=48`) | **206 / 206** top-1, max diff `0.00297`, median `0.00023` | 206 / 206, max diff `0.0031`, median `0.00022` |
| Whole decision latency (200 dev situations, 3.8 q/sit, `--focus`, `bits=48`, 21.37 MiB) | **p50 3.14 ms, p95 5.29 ms, p99 6.43 ms, max 6.55 ms** (pass 1: p50 3.53 / p95 7.90 ms) | p50 6.85 ms, p95 11.71 ms, max 16.83 ms |
| Whole decision latency (`bits=0`, FP16, steady state) | **p50 3.46 ms, p95 6.06 ms, max 16.08 ms** | — |
| Native C++ autograd training (3,229 texts encoded + 80 epochs `Sim:focus`, 3,027 params) | **8.5 s total**, held-out select `0.728` (Choice `0.650`, Noul `0.948`, Score `0.515`) | 4.6 s (pre-cached), select `0.728` (Choice `0.641`, Noul `0.948`, Score `0.524`) |
