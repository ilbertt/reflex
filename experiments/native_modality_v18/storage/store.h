#ifndef REFLEX_STORE18_H
#define REFLEX_STORE18_H
/* Three generation slots with independently checked headers. All persistent
   fields use little-endian u32. LBA zero is the driver's volume marker. */
static int store16_latest;
static int store16_generation(void){return store16_latest;}
static int s16_base(int i){return 1+i*129;}
static unsigned s16_crc(unsigned crc,const unsigned char *p,int n){
    for(int i=0;i<n;i++){
        crc^=p[i];
        for(int j=0;j<8;j++)crc=(crc>>1)^((0u-(crc&1u))&0xedb88320u);
    }
    return crc;
}
static unsigned s16_word(const unsigned char *p){
    return p[0]|((unsigned)p[1]<<8)|((unsigned)p[2]<<16)|((unsigned)p[3]<<24);
}
static void s16_put(unsigned char *p,unsigned n){
    for(int i=0;i<4;i++){p[i]=n;n>>=8;}
}
/* Returns -1 on I/O error or incompatible volume size (never overwrite
   uncertain media), 0 when invalid, or a positive logical generation.
   Optional output must be a scratch object. */
static int s16_check(int slot,int bytes,unsigned char *out){
    unsigned char b[512];
    int base=s16_base(slot);
    if(disk16_read(base,b))return -1;
    if(s16_word(b)!=0x36584652u||s16_word(b+4)!=(unsigned)slot||
       s16_word(b+508)!=~s16_crc(~0u,b,508))return 0;
    /* A sound header for another snapshot size is occupied, never empty. */
    if(s16_word(b+8)!=(unsigned)bytes)return -1;
    unsigned gen=s16_word(b+12),want=s16_word(b+16),crc=~0u;
    if(!gen||gen>2147483647u)return 0;
    for(int offset=0;offset<bytes;offset+=512){
        int n=bytes-offset;if(n>512)n=512;
        if(disk16_read(base+1+offset/512,b))return -1;
        crc=s16_crc(crc,b,n);
        if(out)for(int j=0;j<n;j++)out[offset+j]=b[j];
    }
    return ~crc==want?(int)gen:0;
}
/* Sort three fully checked slots by generation, newest first. Keep both
   observable versions untouched while publishing the next one. */
static int s18_scan(int bytes,int order[3],int gen[3]){
    if(bytes<1||bytes>65536)return 1;
    for(int i=0;i<3;i++){
        gen[i]=s16_check(i,bytes,0);
        if(gen[i]<0)return 1;
        int j=i;
        while(j>0 && gen[order[j-1]]<gen[i]){
            order[j]=order[j-1];j--;
        }
        if(j && gen[i] && gen[order[j-1]]==gen[i])return 1;
        order[j]=i;
    }
    store16_latest=gen[order[0]];
    return 0;
}
static int store16_load(void *payload,int bytes,int prior){
    int order[3],gen[3];
    if(!payload||(unsigned)prior>1||s18_scan(bytes,order,gen))return 1;
    int slot=order[prior];
    return !gen[slot]||s16_check(slot,bytes,(unsigned char *)payload)!=gen[slot];
}
static int store16_save(const void *payload,int bytes){
    if(!payload)return 1;
    const unsigned char *p=payload;
    unsigned char b[512]={0};
    int order[3],gen[3];
    if(s18_scan(bytes,order,gen)||store16_latest==2147483647)return 1;
    int target=gen[order[0]]==0?order[0]:gen[order[1]]==0?order[1]:order[2];
    int base=s16_base(target),next=store16_latest+1;
    if(disk16_write(base,b)||disk16_flush())return 1;
    disk16_phase(1);
    int blocks=(bytes+511)/512;
    for(int i=0;i<blocks;i++){
        for(int j=0;j<512;j++)b[j]=i*512+j<bytes?p[i*512+j]:0;
        if(disk16_write(base+1+i,b))return 1;
        if(i+1==(blocks+1)/2)disk16_phase(2);
    }
    if(disk16_flush())return 1;
    disk16_phase(3);
    for(int j=0;j<512;j++)b[j]=0;
    s16_put(b,0x36584652u);
    s16_put(b+4,target);
    s16_put(b+8,bytes);
    s16_put(b+12,next);
    s16_put(b+16,~s16_crc(~0u,p,bytes));
    s16_put(b+508,~s16_crc(~0u,b,508));
    if(disk16_write(base,b))return 1;
    disk16_phase(4);
    if(disk16_flush())return 1;
    disk16_phase(5);
    store16_latest=next;
    return 0;
}
#endif
