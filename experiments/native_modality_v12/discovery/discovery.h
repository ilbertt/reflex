#ifndef REFLEX12_DISCOVERY_H
#define REFLEX12_DISCOVERY_H
#include "v11.h"
struct v12_label {struct v11_probe q;struct v11_result r;};
struct v12_family {int method,left_source,left_rank,right_source,right_rank,node,other;};
struct v12_cost {int attempts,trials,valid,complete;};
typedef int (*v12_observe)(void *,const struct v10_program *,const struct v11_probe *,struct v11_result *);
int v12_discover(int policy);
int v12_propose(int policy,int wave,const struct v11_candidate *roots,int nroots,
    const int *literals,int nlits,int callable,const struct v12_label *labels,int nlabels,
    v12_observe observe,void *context,struct v11_candidate *result,int cap,struct v12_cost *cost);
int v12_origin(int rank,struct v12_family *out);
int v12_ancestor(int rank,struct v10_program *out);
int v12_choose(const struct v11_candidate *pool,int count,const int *live,int nlive,
    const struct v11_probe *asked,int nasked,int budget,int allow_challenge,
    v11_probe_fn observe,void *context,struct v11_probe *query,struct v11_search_stats *stats,int *risk_review);
#endif
