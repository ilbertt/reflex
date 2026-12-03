/* Explicit conformance-only model stub, built only with --fixture. Cannot process human intent. */
#include "v9.h"
#include "platform.h"
__attribute__((section(".weights"),used)) const char fixture_weights[4096]="MECHANISM FIXTURE ONLY";
__attribute__((section(".scratch"),used)) volatile char fixture_scratch[4096];
int v9_generate(const char *text,const struct v9_state *s,int feedback,struct v9_action *a) {
    (void)text;(void)feedback;a->revision=s->revision;
    fixture_scratch[0]=1;
    return V9_DECLINED;
}
/* The fixture never proposes an action; this symbol is not linked in model builds. */
__attribute__((weak)) int v9_apply(const struct v9_state *s,const struct v9_action *a,struct v9_state *next) {
    (void)s;(void)a;(void)next;return V9_DECLINED;
}
/* Dedicated validated/invalid SSA cases. The fixture binary is never released as a model. */
int v9_predicate(const char *text,int rows[12][4]){
    const int graph[][4]={{1,2,0,0},{2,11,0,0},{5,0,1,0},{8,2,0,0}};
    memcpy(rows,graph,sizeof(graph));
    if(equal(text,"bad-edge"))rows[2][1]=4;
    if(equal(text,"bad-type"))rows[3][1]=1;
    if(equal(text,"over-quota"))return 13;
    return 4;
}
