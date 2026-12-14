/* ATA PIO readiness, v18.1. RDTSC calibration is mandatory at boot.
   The iteration guard detects a frozen clock only. A fast CPU cannot
   turn a fixed read count into a shorter timeout. Never reissue a write. */
#ifndef REFLEX_WAIT18_H
#define REFLEX_WAIT18_H
static unsigned ata_polls,ata_reason;
static int ata_stage;
static int ata_wait(int data){
    u64 start=ticks(),last=start;
    u64 timeout=(u64)(ata_op==0xe7 && data==0 ? 2000 : 500)*tsc_ms;
    unsigned stationary=0;
    ata_stage=data;
    ata_reason=0;
    ata_polls=0;
    for(;;){
        u64 now=ticks();
        if(now-start>=timeout){ata_reason=1;break;}
        if(now==last){
            if(++stationary>=1000000){ata_reason=2;break;}
        }else stationary=0;
        last=now;
        unsigned s=ata_in(0x1f7);
        ata_status=(int)s;
        ata_polls++;
        if(!s||s==255){ata_reason=3;break;}
        if(s&128)continue;
        if(data<0&&!(s&8))return 0; /* Ignore stale firmware ERR before issue. */
        if(s&0x21){ata_reason=4;break;}
        if(!!(s&8)==data)return 0;
    }
    fault16=1;
    return 1;
}
#endif
