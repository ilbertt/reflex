/* Included in session.c after disk18.inc. The only reachable disk writes
   are to the marked image, at fixed generation slots outside the old store. */
#include "store25.h"

static int live25_blocked;

/* A bad header or payload is recoverable if another slot is still sound.
   If no complete generation survives, only three zero headers mean empty. */
static int live25_inventory(int bytes,int order[3],int gen[3]){
    if(live25_blocked||!mounted16||fault16||blocked16||bytes<=0||bytes>65536)
        return -1;
    if(live25_slot_scan(bytes,order,gen))return -1;
    if(gen[order[0]])return 0;
    for(int i=0;i<3;i++){
        u8 header[512];
        if(disk16_read(live25_slot_base(i),header))return -1;
        for(int j=0;j<512;j++)if(header[j])return -1;
    }
    return 1;
}

int live25_disk_load(void *dest,int bytes,int prior){
    if(!dest||(unsigned)prior>1)return -1;
    if(!mounted16)return 1;
    int order[3],gen[3];
    int status=live25_inventory(bytes,order,gen);
    if(status<0){live25_blocked=1;return -1;}
    if(status||!gen[order[prior]])return 1;
    int slot=order[prior];
    static u8 scratch[65536];
    if(live25_slot_check(slot,bytes,scratch)!=gen[slot]){
        live25_blocked=1;
        return -1;
    }
    memcpy(dest,scratch,bytes);
    return 0;
}

int live25_disk_save(const void *src,int bytes){
    int order[3],gen[3];
    if(!src||live25_inventory(bytes,order,gen)<0||live25_store_save(src,bytes)){
        live25_blocked=1;
        return 1;
    }
    return 0;
}

/* Only a recognized Live header can switch the boot display. The complete
   loader still checks the payload and semantic schema before installation. */
int live25_disk_present(void){
    if(!mounted16||fault16||blocked16)return 0;
    for(int i=0;i<3;i++){
        u8 header[512];
        if(disk16_read(live25_slot_base(i),header))return 0;
        if(live25_slot_word(header)==0x354c5852u&&
           live25_slot_word(header+4)==(unsigned)i&&
           live25_slot_word(header+508)==~live25_slot_crc(~0u,header,508))
            return 1;
    }
    return 0;
}

#ifndef STORE_TEST25
void live25_diag(int *out){
    int words[]={ata_op,ata_lba,ata_stage,ata_status,ata_phase,(int)ata_reason,(int)ata_polls,
                 (int)tsc_ms,(int)elapsed25,(int)gap25,(int)late25,(int)maxFlush25,(int)flushes25};
    memcpy(out,words,sizeof words);
}
#endif
