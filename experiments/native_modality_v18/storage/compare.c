/* Replay identical sector failures against the released store and G18.
   A failed sector write does not reach media. All earlier writes do. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
enum { N=57416, S=388 };
static unsigned char media[S][512], baseline[S][512], work[N], value[N];
static int attempts, failed, phase, bad, flushes, flush_error;
static int disk16_read(int i, unsigned char *p){
    assert(i>0 && i<S);
    if(i==bad)return 1;
    memcpy(p,media[i],512);
    return 0;
}
static int disk16_write(int i,const unsigned char *p){
    assert(i>0 && i<S);
    if(++attempts==failed)return 1;
    memcpy(media[i],p,512);
    return 0;
}
static int disk16_flush(void){return ++flushes==flush_error;}
static void disk16_phase(int p){phase=p;}
#ifdef RELEASE17
#include "../../native_modality_v16/storage/store.h"
#else
#include "store.h"
#endif
static void reset(void){
    memcpy(media,baseline,sizeof(media));
    attempts=failed=phase=bad=flushes=flush_error=0;
}
static void commit(int i){
    memset(value,i,N);
    assert(!store16_save(value,N) && store16_generation()==i && phase==5);
}
static void expect(int prior,int i){
    memset(value,i,N);
    assert(!store16_load(work,N,prior)&&!memcmp(value,work,N));
}
int main(void){
    commit(1);commit(2);
    memcpy(baseline,media,sizeof(media));
    int losses=0;
    for(int k=1;k<=115;k++){
        reset();
        expect(1,1);
        failed=k;
        assert(store16_save(value,N) && attempts==k);
        expect(0,2);
        if(store16_load(work,N,1))losses++;
        else expect(1,1);
    }
    printf("failed writes 115, previous lost %d\n",losses);
#ifdef RELEASE17
    assert(losses==114);
#else
    assert(!losses);
    for(int i=1;i<=3;i++){
        reset();
        flush_error=i;
        memset(value,3,N);
        assert(store16_save(value,N));
        expect(0,i==3?3:2);expect(1,i==3?2:1);
    }
    for(int i=1;i<=259;i++){
        if((i>114 && i<130)||(i>243 && i<259))continue;
        reset();bad=i;
        assert(store16_save(value,N)&&!attempts&&!memcmp(media,baseline,sizeof(media)));
    }
    reset();
    for(int i=3;i<=20;i++){commit(i);expect(0,i);expect(1,i-1);}
    puts("3 failed barriers, 229 read fences, 18 rotations passed");
#endif
}
