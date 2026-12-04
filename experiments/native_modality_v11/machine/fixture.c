/* Only linked by --fixture for deterministic mechanism conformance. */
#include "session.h"
const unsigned char lm_weights[4096] __attribute__((section(".weights")))={1};
const unsigned char v8_weights[4096] __attribute__((section(".weights")))={2};
const unsigned char v10_compact_head[4096] __attribute__((section(".weights")))={3};
int v11_generate(const char *text,int slot,int wave,struct v11_candidate *out,int cap){
    (void)slot;
    if(cap<4)return 0;
    if(equal(text,"fixture-link") && !wave){
        out[0]=(struct v11_candidate){{3,{{1},{2},{12,0,0,1}}},93,0};return 1;
    }
    if(equal(text,"fixture-one") && !wave){
        out[0]=(struct v11_candidate){{3,{{1},{4},{6,0,1}}},93,0};return 1;
    }
    if(equal(text,"fixture-pair")){
        if(wave){out[0]=(struct v11_candidate){{3,{{1},{2},{8,0,1}}},93,2};return 1;}
        out[0]=(struct v11_candidate){{3,{{1},{2},{6,0,1}}},93,0};
        out[1]=(struct v11_candidate){{3,{{1},{2},{7,0,1}}},93,1};out[2]=out[0];
        out[3]=(struct v11_candidate){{1,{{99}}},93,3};return 4;
    }
    return 0;
}
void v11_gen_profile(u64 out[6]){out[0]=1;}
