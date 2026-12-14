/* Same readiness traces for the published loop and the v18.1 implementation. */
#include <assert.h>
#include <stdio.h>
typedef unsigned long long u64;
static u64 clock_count, increment=1, tsc_ms=10000;
static int fault16;
static unsigned countdown, status, samples;
static u64 ticks(void){return clock_count+=increment;}
static unsigned ata_in(unsigned port){
    assert(port==0x1f7);
    return ++samples<=countdown?192:status;
}
#define ata_wait legacy_wait
#include "legacy_wait.h"
#undef ata_wait
static int ata_op,ata_status;
#include "wait.h"
static int trial(int prior,int cmd,int expected,unsigned delay,unsigned next){
    clock_count=samples=fault16=0;
    ata_op=cmd; countdown=delay; status=next;
    int result=prior?legacy_wait(expected):ata_wait(expected);
    assert(result==fault16);
    return result;
}
int main(void){
    /* 110 ms on the synthetic clock exceeds the old single-million-poll limit. */
    assert(trial(1,231,0,1100000,64)&&samples==1000000);
    assert(!trial(0,231,0,1100000,64)&&samples==1100001);
    assert(!trial(0,231,0,6000000,64));
    assert(trial(0,231,0,21000000,64)&&ata_reason==1);
    assert(trial(0,48,0,6000000,64)&&ata_reason==1);
    assert(!trial(0,32,1,7,72));
    assert(trial(0,231,0,7,65)&&ata_reason==4);
    assert(trial(0,231,0,0,96)&&ata_reason==4);
    assert(trial(0,231,0,0,0)&&ata_reason==3);
    assert(trial(0,231,0,0,255)&&ata_reason==3);
    increment=0;
    assert(trial(0,231,0,2000000,64)&&ata_reason==2);
    puts("11 ATA cases passed including long busy, frozen clock, timeout, ERR and DF");
}
