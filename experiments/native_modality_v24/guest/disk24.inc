/* Included in session.c after disk18.inc. The only reachable disk writes
   are to the marked image, at fixed generation slots outside the old store. */
#include "store24.h"

static int live24_blocked;

/* A bad header or payload is recoverable if another slot is still sound.
   If no complete generation survives, only three zero headers mean empty. */
static int live24_inventory(int bytes,int order[3],int gen[3]){
    if(live24_blocked||!mounted16||fault16||blocked16||bytes<=0||bytes>32768)
        return -1;
    if(live24_slot_scan(bytes,order,gen))return -1;
    if(gen[order[0]])return 0;
    for(int i=0;i<3;i++){
        u8 header[512];
        if(disk16_read(live24_slot_base(i),header))return -1;
        for(int j=0;j<512;j++)if(header[j])return -1;
    }
    return 1;
}

int live24_disk_load(void *dest,int bytes,int prior){
    if(!dest||(unsigned)prior>1)return -1;
    if(!mounted16)return 1;
    int order[3],gen[3];
    int status=live24_inventory(bytes,order,gen);
    if(status<0){live24_blocked=1;return -1;}
    if(status||!gen[order[prior]])return 1;
    int slot=order[prior];
    static u8 scratch[32768];
    if(live24_slot_check(slot,bytes,scratch)!=gen[slot]){
        live24_blocked=1;
        return -1;
    }
    memcpy(dest,scratch,bytes);
    return 0;
}

int live24_disk_save(const void *src,int bytes){
    int order[3],gen[3];
    if(!src||live24_inventory(bytes,order,gen)<0||live24_store_save(src,bytes)){
        live24_blocked=1;
        return 1;
    }
    return 0;
}

/* Only a recognized Live header can switch the boot display. The complete
   loader still checks the payload and semantic schema before installation. */
int live24_disk_present(void){
    if(!mounted16||fault16||blocked16)return 0;
    for(int i=0;i<3;i++){
        u8 header[512];
        if(disk16_read(live24_slot_base(i),header))return 0;
        if(live24_slot_word(header)==0x344c5852u&&
           live24_slot_word(header+4)==(unsigned)i&&
           live24_slot_word(header+508)==~live24_slot_crc(~0u,header,508))
            return 1;
    }
    return 0;
}
