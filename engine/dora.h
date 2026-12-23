// C interface of the engine (engine/dora.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __cplusplus
extern "C" {
#endif
struct Engine;
struct Session;
// path: checkpoint of trainer/train_flash*.py (.pth); bits: 8 (int8 weights); 4 (lean: int8, with the draft head and
// the MLPs of the first half of the layers in 4 bits: less memory to read per pass, +0.005 nats); 32 (float reference, for tests)
Engine* dora_load(const char* path, int threads, int bits);
void dora_unload(Engine*);
// Batch mode, for many conversations at once: dora_generate may then be called from many threads (one call per session
// at a time). `workers` copies of the engine (each with the threads given to dora_load: use 1) share the weights and one
// queue of calls, and each lets up to `lanes` (at most 32) calls share its passes. Call once, after loading.
void dora_batch(Engine*, int workers, int lanes);
Session* dora_new(Engine*, int cap, uint64_t seed);
void dora_copy(Engine*, Session* dst, const Session* src);  // sessions of the same cap; keeps dst's random state
void dora_free(Session*);
int dora_pos(Session*);
void dora_stats(Session*, long out[3]);  // passes, drafts, accepted drafts
size_t dora_session_bytes(Engine*, Session*);
// Feeds `prompt`, then draws up to max_new tokens into out (each returned token has been fed). Call again with
// an empty prompt to continue. Returns the count; *eos_hit = 1 if `eos` was drawn (neither returned nor fed).
int dora_generate(Engine*, Session*, const int* prompt, int n_prompt, int max_new, int* out, int eos, const int* ban, int n_ban,
                  float temperature, float top_p, int top_k, float rep, int spec, int* eos_hit, float* all_logits);
#ifdef __cplusplus
}
#endif
