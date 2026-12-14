/* Host-only evaluation bridge. Both controllers return native numerical
   decisions. No tokenizer, text program or candidate-specific solver here. */
#include "native/readout.h"
#include "../../native_modality_v15/policy/model.h"

void eval_compact(const char *request,int *scores,int *decision){
    logits16(request,scores);
    predict16(request,decision);
}

void eval_prior(const char *request,int *plan){
    int plans[36][5],scores[36],view,event;
    p15_both(request,plans,scores,&view,&event);
    for(int i=0;i<5;i++)plan[i]=plans[0][i];
}

int eval_lower(struct r16_program *p,const int *d,const struct r16_program *library){
    return lower16(p,d,library);
}

int eval_leaf(struct r16_program *p,int kind){
    if(leaf16(p,kind))return R16_MALFORMED;
    return r16_validate(p);
}
