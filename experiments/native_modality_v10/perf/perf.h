#ifndef REFLEX_PERF_V10_H
#define REFLEX_PERF_V10_H
enum {V10_COUNTERS=10};
void lm_profile(unsigned long long *out);
void lm_digest(unsigned long long *out);
void lm_reuse(int enabled);
void lm_clear_cache(void);
#endif
