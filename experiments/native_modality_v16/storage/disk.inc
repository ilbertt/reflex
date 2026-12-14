/* Dedicated virtual ATA disk. No partitions, BIOS calls or raw guest addresses.
   The controller is trusted. The media bytes and checkpoint state are not. */
_Static_assert(sizeof(snap)<=65536,"checkpoint too large for store");
static int mounted16, fault16, cut16, blocked16;
static int status16=HANDLE;
static u64 recovery16;
static u8 ata_in(u16 port){
    u8 value;
    __asm__ volatile("inb %1,%0":"=a"(value):"d"(port):"memory");
    return value;
}
static void ata_out(u16 port,u8 value){
    __asm__ volatile("outb %0,%1"::"a"(value),"d"(port):"memory");
}
static void ata_delay(void){
    for(int i=0;i<4;i++)(void)ata_in(0x3f6);
}
/* Hardware/deadline errors fence off all further writes until a reboot.
   In particular a failed read must never look like an empty commit slot. */
static int ata_wait(int data){
    u64 start=ticks();
    for(unsigned i=0;i<1000000&&ticks()-start<500*tsc_ms;i++){
        unsigned s=ata_in(0x1f7);
        if(!s||s==255)break;
        if(s&128)continue;
        if(data<0&&!(s&8))return 0; /* Ignore stale ERR from firmware before issue. */
        if(s&0x21)break;
        if(!!(s&8)==data)return 0;
    }
    fault16=1;
    return 1;
}
static int ata_start(int lba,int op){
    if(fault16||(unsigned)lba>=8192)return 1;
    ata_out(0x1f6,0xe0);
    ata_delay();
    if(ata_wait(-1))return 1;
    ata_out(0x1f2,op==0xec?0:1);
    ata_out(0x1f3,lba);
    ata_out(0x1f4,lba>>8);
    ata_out(0x1f5,0);
    ata_out(0x1f7,op);
    ata_delay();
    return ata_wait(op!=0xe7);
}
static int ata_get(int lba,int op,u8 *p){
    if(ata_start(lba,op))return 1;
    for(int i=0;i<512;i+=2){
        u16 word;
        __asm__ volatile("inw %1,%0":"=a"(word):"d"((u16)0x1f0):"memory");
        p[i]=word;p[i+1]=word>>8;
    }
    ata_delay();
    return ata_wait(0);
}
static int disk16_read(int lba,u8 *p){
    return !mounted16||!lba||ata_get(lba,0x20,p);
}
static int disk16_write(int lba,const u8 *p){
    if(!mounted16||!lba||blocked16||ata_start(lba,0x30))return 1;
    for(int i=0;i<512;i+=2){
        u16 word=p[i]|(p[i+1]<<8);
        __asm__ volatile("outw %0,%1"::"a"(word),"d"((u16)0x1f0):"memory");
    }
    ata_delay();
    return ata_wait(0);
}
static int disk16_flush(void){
    return !mounted16||ata_start(0,0xe7);
}
static void disk16_phase(int phase){
    if(cut16!=phase)return;
    vals("CUT16",&phase,1);
    for(;;)__asm__ volatile("cli; hlt");
}
#include "store.h"

static int load16(int prior){
    if(!mounted16||fault16)return HANDLE;
    int rc=STALE;
    for(int i=prior;i<=1;i++){
        v14_drop();
        if(store16_load(&snap,sizeof(snap),i)||fault16)break;
        expected_crc=checksum();
        rc=recover();
        if(!rc)break;
        /* CRC-valid but semantically invalid. Never overwrite the fallback. */
        blocked16=1;
    }
    v14_drop();
    return fault16?HANDLE:rc;
}
void mount16(void){
    static const u8 marker[512]="RFX16DISK";
    u8 block[512];
    u64 start=ticks();
    ata_out(0x3f6,2); /* nIEN. Only the polling path consumes ATA data. */
    if(!ata_get(0,0xec,block)&&block[120]==0&&block[121]==32&&
       block[122]==0&&block[123]==0&&!ata_get(0,0x20,block)&&
       !memcmp(block,marker,512)){
        mounted16=1;
        status16=load16(0);
    }
    recovery16=ticks()-start;
}
static void info16(void){
    int info[]={mounted16&&!fault16,store16_generation(),status16,sizeof(snap),blocked16};
    vals("DISK16",info,5);
    value64("RECOVERY16",recovery16);
}
int disk_command(char *s){
    if(equal(s,"/disk")){info16();return OK;}
    if(equal(s,"/recover")||equal(s,"/previous")){
        u64 start=ticks();
        status16=load16(equal(s,"/previous"));
        value64("READ16",ticks()-start);info16();
        return status16;
    }
    int phase=0;
    if(!equal(s,"/persist")){
        if(strlen(s)<5||memcmp(s,"/cut ",5))return -1;
        if(s[5]<'1'||s[5]>'5'||s[6])return MALFORMED;
        phase=s[5]-'0';
    }
    if(!mounted16||fault16||blocked16)return HANDLE;
    u64 start=ticks();
    int rc=prepare_snapshot16();
    if(!rc)rc=desk_check(snap.desk);
    if(!rc)rc=jobs_check(snap.jobs);
    cut16=phase;
    if(!rc&&store16_save(&snap,sizeof(snap)))rc=STALE;
    cut16=0;v14_drop();
    status16=fault16?HANDLE:rc;
    value64("WRITE16",ticks()-start);info16();
    return status16;
}
