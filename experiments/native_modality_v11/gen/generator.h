#ifndef REFLEX11_GENERATOR_H
#define REFLEX11_GENERATOR_H
#include "../v11.h"
/* Pure numerical search. Callback receives model-derived revisions only, never gold rows. */
typedef int (*v11_accept)(const struct v10_program *,void *);
int v11_from_features(int wave,const float *compact,const float *qwen,
    const int objects[][4],int count,int caller,struct v11_candidate *out,int cap,
    v11_accept accept,void *context);
void v11_gen_profile(unsigned long long out[6]);
int v11_attempts(void);
/* Audit the latest generation. Parent identifiers use one-based model source and
   beam rank. Node indices are zero-based, matching the numerical workspace ABI. */
int v11_parent(int source,int rank,struct v10_program *out);
int v11_edit_origin(int attempt,int out[6]);
#endif
