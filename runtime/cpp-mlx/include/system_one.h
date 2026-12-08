#ifndef ARKAVO_SYSTEM_ONE_H
#define ARKAVO_SYSTEM_ONE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct s1_engine s1_engine_t;

/*
 * Load a System One portable pack directory (cognition/system-one-pack/v0).
 *
 * bits:
 *   0  -> keep FP16 encoder weights as stored
 *   4  -> 4-bit affine quantization (group_size=64)
 *   8  -> 8-bit affine quantization (group_size=64)
 *   48 -> mixed 4-bit word embedding table + 8-bit transformer layers (21.4 MiB)
 *
 * Returns NULL on failure and writes a diagnostic into err_buf (if non-NULL).
 */
s1_engine_t* s1_load_pack(const char* pack_dir, int bits, char* err_buf, size_t err_cap);

/*
 * Run a whole decision request given as a UTF-8 JSON string (decision-request/0.1).
 * Returns a newly allocated JSON string mapping question_key -> {option_id: prob},
 * or NULL on error. Caller must free the returned string with s1_free_string().
 */
char* s1_decide_json(s1_engine_t* engine, const char* request_json, char* err_buf, size_t err_cap);

/* Free a string returned by s1_decide_json(). */
void s1_free_string(char* str);

/* Clear the engine's cached static text embeddings (thread-safe). */
void s1_clear_cache(s1_engine_t* engine);

/* Destroy a loaded engine and release Metal/MLX buffers. */
void s1_free(s1_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif /* ARKAVO_SYSTEM_ONE_H */
