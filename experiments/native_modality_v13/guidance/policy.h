#ifndef REFLEX13_POLICY
#define REFLEX13_POLICY
#include "discovery.h"
#define GUIDE_FEATURES 122
#define GUIDE_HIDDEN 24
void v13_features(const char *text,const struct v10_program *p,const struct v12_family *f,const struct v12_label *labs,int n,int control,float *out);
float v13_score(const char *,const struct v10_program *,const struct v12_family *,const struct v12_label *,int,int);
int v13_propose(int mode,int control,const char *key,int wave,const struct v11_candidate *roots,int nr,const int *lit,int nl,int mask,const struct v12_label *lab,int nlab,v12_observe run,struct v11_candidate *out,int cap,struct v12_cost *work);
int v13_origin(int rank,struct v12_family *);
int v13_stopped(void);
int v13_tracing(void);
void v13_policy_charge(unsigned long long ticks,int scores,int neural);
int v13_witness(const struct v11_candidate *pool,const int *alive,int n,const struct v12_label *lab,int nl,int mask,v12_observe run,struct v11_probe *q,int maxprobes,int adaptive);
#endif
