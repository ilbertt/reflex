/* Counterexamples at write boundary and torn prefix cuts on the generic
   store. The independent guest test additionally interrupts QEMU itself. */
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { BLOCKS=259, N=1301 };
typedef unsigned char Sector[512];
static Sector visible[BLOCKS], durable[BLOCKS], saved[BLOCKS];
static unsigned char a[65536],b[65536],c[65536],out[65536];
static int write_calls,flush_calls,bad_read,bad_write,bad_flush,prefix,phases;
static int disk16_read(int lba,unsigned char *block){
    assert(lba>0&&lba<BLOCKS);
    if(lba==bad_read)return 1;
    memcpy(block,visible[lba],512);
    return 0;
}
static int disk16_write(int lba,const unsigned char *block){
    assert(lba>0&&lba<BLOCKS);
    if(++write_calls==bad_write){
        memcpy(visible[lba],block,prefix);
        return 1;
    }
    memcpy(visible[lba],block,512);
    return 0;
}
static int disk16_flush(void){
    if(++flush_calls==bad_flush)return 1;
    memcpy(durable,visible,sizeof visible);
    return 0;
}
static void disk16_phase(int phase){
    assert(phase==phases+1);
    phases=phase;
}
#include "store.h"

static void reset(void){
    bad_read=bad_write=bad_flush=prefix=phases=write_calls=flush_calls=0;
    memcpy(visible,saved,sizeof visible);
    memcpy(durable,saved,sizeof durable);
}
static void publish(const unsigned char *p,int n,int gen){
    phases=0;
    assert(!store16_save(p,n));
    assert(phases==5&&store16_generation()==gen);
    memcpy(visible,durable,sizeof visible);
    assert(!store16_load(out,n,0)&&!memcmp(p,out,n));
    assert(store16_generation()==gen);
}
static void reboot(int allow_new){
    for(int survives=0;survives<2;survives++){
        if(survives)memcpy(visible,durable,sizeof visible);
        assert(!store16_load(out,N,0));
        if(store16_generation()==3){
            assert(allow_new&&!memcmp(c,out,N));
            assert(!store16_load(out,N,1)&&!memcmp(b,out,N));
        }else assert(store16_generation()==2&&!memcmp(b,out,N));
    }
}
int main(void){
    for(unsigned i=0;i<sizeof a;i++){
        a[i]=(i*29+1)&255;
        b[i]=(i*37+3)&255;
        c[i]=(i*13+7)&255;
    }
    assert(store16_save(a,65537)&&store16_save(a,0)&&store16_save(0,1));
    assert(store16_load(out,N,0)&&store16_load(out,N,-1));
    publish(a,65536,1);
    publish(b,65536,2);
    assert(!store16_load(out,65536,1)&&!memcmp(a,out,65536));
    reset();
    publish(a,N,1);
    publish(b,N,2);
    memcpy(saved,durable,sizeof saved);
    int trials=0;
    /* Invalidate, each of three payload sectors, publish. Supply all 513
       possible surviving prefixes, including an apparently complete write. */
    for(int w=1;w<=5;w++)for(int k=0;k<=512;k++){
        reset();
        bad_write=w;prefix=k;
        assert(store16_save(c,N));
        reboot(w==5);
        trials++;
    }
    for(int f=1;f<=3;f++){
        reset();
        bad_flush=f;
        assert(store16_save(c,N));
        reboot(f==3);
        trials++;
    }
    for(int slot=0;slot<2;slot++)for(int i=0;i<4;i++){
        reset();
        bad_read=1+slot*129+i;
        assert(store16_save(c,N)&&!write_calls);
        trials++;
    }
    reset();
    visible[130][15]^=1;
    assert(!store16_load(out,N,0)&&!memcmp(a,out,N));
    reset();
    visible[131][0]^=1;
    assert(!store16_load(out,N,0)&&!memcmp(a,out,N));
    visible[2][0]^=1;
    assert(store16_load(out,N,0));
    reset();
    visible[131][0]^=1;
    publish(c,N,2);
    assert(!store16_load(out,N,1)&&!memcmp(a,out,N));
    printf("storage fault scenarios %d, maximum payload and corruption checks passed\n",trials);
}
