/* Mechanism-only fixture. The production linker does not include this file. */
#include "workspace.h"
#include "platform.h"
volatile int fixture_scratch;
const unsigned char lm_weights[4096] __attribute__((section(".weights")))={1};
const unsigned char v8_weights[4096] __attribute__((section(".weights")))={2};
const unsigned char v10_compact_head[4096] __attribute__((section(".weights")))={3};
static unsigned next(unsigned *seed){
    *seed=*seed*1664525u+1013904223u;
    return *seed>>8;
}
static int property(const char *text,struct v10_program *out){
    const char prefix[]="fixture-property-";
    for(unsigned i=0;i<sizeof(prefix)-1;i++)if(*text++!=prefix[i])return 0;
    unsigned seed=0;
    while(*text>='0'&&*text<='9'){seed=seed*10+(*text++-'0');if(seed>10000)return 0;}
    if(*text||!seed)return 0;
    int refs[16],count=0;
    for(int op=1;op<=5;op++){
        int i=out->n++;
        out->rows[i][0]=op;
        if(op==5)out->rows[i][1]=(int)(next(&seed)%41)-20;
        refs[count++]=i;
    }
    for(int i=5;i<13;i++){
        int *r=out->rows[i];
        r[0]=6+next(&seed)%3;
        r[1]=refs[next(&seed)%count];r[2]=refs[next(&seed)%count];
        refs[count++]=i;out->n++;
    }
    int *cond=out->rows[out->n++];cond[0]=9+next(&seed)%2;
    cond[1]=refs[next(&seed)%count];cond[2]=refs[next(&seed)%count];
    int *choose=out->rows[out->n++];choose[0]=11;choose[1]=13;
    choose[2]=refs[next(&seed)%count];choose[3]=refs[next(&seed)%count];
    return 1;
}
int v10_request(const char *text,int mode,int slot,int rev,struct v10_program *out,int *route) {
    fixture_scratch++; (void)mode;(void)slot;(void)rev;
    *route=2;
    if(equal(text,"fixture-add"))*out=(struct v10_program){3,{{1},{2},{6,0,1}}};
    else if(equal(text,"fixture-accumulate"))*out=(struct v10_program){3,{{1},{3},{6,0,1}}};
    else if(equal(text,"fixture-memory"))*out=(struct v10_program){3,{{1},{4},{6,0,1}}};
    else if(!property(text,out)) return V10_CLARIFY;
    return 0;
}
void v10_profile(unsigned long long *o){o[7]=1;}
