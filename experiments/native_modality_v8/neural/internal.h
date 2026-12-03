#ifndef REFLEX_V8_INTERNAL_H
#define REFLEX_V8_INTERNAL_H
#include "neural.h"
#define WORD_LIMIT 88
#define NUMBER_LIMIT 32
extern float v8_tokens[WORD_LIMIT][128], v8_sentence[1024];
extern float v8_number_features[NUMBER_LIMIT][2049];
extern int v8_ntokens, v8_numbers[NUMBER_LIMIT], v8_nnumbers;
int v8_encode(const char *text);
unsigned v8_hash(const char *text,unsigned n);
static inline float rootf(float v) {
#if defined(__i386__) || defined(__x86_64__)
    float y;
    __asm__("sqrtss %1,%0":"=x"(y):"x"(v));
    return y;
#else
    return __builtin_sqrtf(v);
#endif
}
static inline void normalize(float *v,int n,float floor,float scale) {
    float sum=0;
    for(int i=0;i<n;i++) sum+=v[i]*v[i];
    float den=rootf(sum);
    if(den<floor) den=floor;
    for(int i=0;i<n;i++) v[i]=(v[i]/den)*scale;
}
#endif
