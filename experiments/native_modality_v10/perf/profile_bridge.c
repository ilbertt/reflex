/* Serial diagnostic build only. Model inference and native decoding use the existing v9 bridge. */
#define v9_stage v9_base_stage
#include "../../native_modality_v9/abi/bridge.c"
#undef v9_stage
#include "perf.h"
const float *v9_stage(int id,unsigned *n){
    static float out[4*V10_COUNTERS];
    unsigned long long words[V10_COUNTERS];
    if(id==30||id==31){
        unsigned width=id==30?V10_COUNTERS:6;
        if(id==30)lm_profile(words);else lm_digest(words);
        for(unsigned i=0;i<width;i++)for(unsigned j=0;j<4;j++)out[i*4+j]=(float)((words[i]>>(16*j))&65535);
        *n=width*4;return out;
    }
    return v9_base_stage(id,n);
}
