/* Exercise the exact generated wait path under controlled clock and status traces.
   No device access. A sampled late success never changes failure into success. */
#include <assert.h>
#include <stdio.h>
typedef unsigned long long u64;
static int ata_op=0xe7,ata_status,fault16;
static unsigned tsc_ms=1000,step,first,next,calls;
static u64 clock25;
static u64 ticks(void){
    u64 t=clock25;
    clock25+=step;
    return t;
}
static unsigned ata_in(unsigned port){
    assert(port==0x1f7);
    return ++calls==1?first:next;
}
#include "wait18.h"

static void scenario(unsigned interval,unsigned initial,unsigned final,int reason){
    fault16=calls=0;
    step=interval;first=initial;next=final;
    assert(ata_wait(0)==!!reason);
    assert(ata_reason==(unsigned)reason&&fault16==!!reason);
}
int main(void){
    scenario(100,0x80,0x50,0);
    assert(maxFlush25==200&&flushes25==1);
    scenario(1000001,0x80,0x50,1); /* processor gap followed by ready status */
    assert(ata_polls==1&&ata_status==0x80&&late25==0x50&&elapsed25==2000&&gap25==1000001);
    scenario(1000,0x80,0x80,1); /* many short gaps with disk still busy */
    assert(ata_polls==1999&&late25==0x80&&elapsed25==2000&&gap25==1000);
    scenario(1000,0x80,0x51,4);
    scenario(1000,0xff,0xff,3);
    scenario(0,0x80,0x80,2);
    assert(flushes25==1);
    puts("Scoped wait diagnostics passed 6 controlled traces");
}
