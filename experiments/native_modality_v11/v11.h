#ifndef REFLEX11_H
#define REFLEX11_H
#include "workspace.h"
#define V11_CANDIDATES 48
#define V11_QUESTIONS 3
struct v11_candidate { struct v10_program p; int source,rank; };
/* kind 0=one call, 1=two-item fold (carry result into ACC), 2=two events (carry result into LAST).
   First input is x, second is next; y stays fixed. Status is a v10 status; 6=checked overflow. */
struct v11_probe { int x,y,acc,last,kind,next; };
struct v11_result { int status,value; };
struct v11_search_stats { int probes,executions,separated_pairs,live_pairs,distinct; };
typedef int (*v11_probe_fn)(void *ctx,int candidate,const struct v11_probe *q,struct v11_result *result);
int v11_choose(const struct v11_candidate *c,int n,const int *alive,int n_alive,int method,int budget,
               const struct v11_probe *asked,int n_asked,v11_probe_fn test,void *ctx,
               struct v11_probe *out,struct v11_search_stats *stats);
int v11_generate(const char *text,int slot,int wave,struct v11_candidate *out,int cap);
/* Generator revision hints use only user-labelled single-call probes. Session additionally
   checks sequence replies, including overflow, against every proposed candidate. */
int v11_observations(int out[3][6]);
#endif
