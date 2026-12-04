#ifndef REFLEX10_DECODE_H
#define REFLEX10_DECODE_H
#ifndef REFLEX10_PROGRAM_DEFINED
#define REFLEX10_PROGRAM_DEFINED
struct v10_program { int n; int rows[16][4]; };
#endif
/* arm 0=foundation, 1=compact, 2=distilled compact. objects use the v9 typed bank. */
void v10_pool_qwen(const float *states,int n,int d,float out[288]);
int v10_decode(int arm,const float *features,int width,const int objects[][4],int count,
               struct v10_program *out,float *confidence);
/* Return up to five type-checked candidates in decreasing model-score order. */
int v10_candidates(int arm,const float *features,int width,const int objects[][4],int count,
                   int has_object0,struct v10_program out[5]);
#endif
