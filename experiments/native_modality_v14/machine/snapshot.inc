/* V14 little-endian x86-64. The envelope contains no native pages, pointers,
   unconfirmed drafts, import buffers, model activations, timers or credentials.
   CRC32 detects transport errors. It cannot authenticate imported workspaces. */
struct snapshot {
    int magic,format;
    struct record live[V10_SLOTS],history[V10_SLOTS];
    int last[V10_SLOTS],nerrors[V10_SLOTS];
    struct nb_counterexample errors[V10_SLOTS][4];
    struct notebook book;
};
static struct snapshot snap;
static unsigned received,expected_crc;
static int loading;
int v14_loading(void){return loading;}
#define MAGIC 0x34315852
#define FORMAT 1
#define CHUNK 384
static unsigned checksum(void){
    const u8 *p=(const u8 *)&snap;
    unsigned crc=~0u;
    for(unsigned i=0;i<sizeof(snap);i++){
        crc^=p[i];
        for(int j=0;j<8;j++)crc=(crc>>1)^((0u-(crc&1))&0xedb88320u);
    }
    return ~crc;
}
void v14_drop(void){
    memset(&snap,0,sizeof(snap));received=expected_crc=loading=0;
}
int v14_save(void){
    v14_drop();
    snap.magic=MAGIC;snap.format=FORMAT;
    for(int i=0;i<V10_SLOTS;i++){
        if(live[i].level==CONFIRMED&&!v11_allowed(i))return STALE;
        snap.last[i]=v11_last(i);
    }
    memcpy(snap.live,live,sizeof(live));memcpy(snap.history,history,sizeof(history));
    memcpy(snap.errors,errors,sizeof(errors));memcpy(snap.nerrors,nerrors,sizeof(nerrors));
    v14_pack(&snap.book);
    int meta[]={sizeof(snap),(int)checksum()};vals("SNAPSHOT",meta,2);
    const u8 *p=(const u8 *)&snap;
    const char *digits="0123456789abcdef";
    for(unsigned i=0;i<sizeof(snap);i++){
        if(i%CHUNK==0)say("BLOCK ");
        uart_put(digits[p[i]>>4]);uart_put(digits[p[i]&15]);
        if(i%CHUNK==CHUNK-1||i+1==sizeof(snap))uart_put('\n');
    }
    v14_drop();
    return OK;
}
int v14_begin(int bytes,int crc){
    v14_drop();
    if(bytes!=sizeof(snap))return MALFORMED;
    expected_crc=(unsigned)crc;loading=1;return OK;
}
static int hexval(char ch){
    if(ch>='0'&&ch<='9')return ch-'0';
    if(ch>='a'&&ch<='f')return 10+ch-'a';
    return -1;
}
int v14_block(const char *hex){
    if(!loading)return STALE;
    if(!*hex||(strlen(hex)&1)||strlen(hex)>2*CHUNK){v14_drop();return MALFORMED;}
    u8 *p=(u8 *)&snap;
    while(*hex){
        int hi=hexval(*hex++),lo=hexval(*hex++);
        if(hi<0||lo<0||received>=sizeof(snap)){v14_drop();return MALFORMED;}
        p[received++]=(u8)((hi<<4)|lo);
    }
    return OK;
}
static int valid_record(const struct record *r,int id,int prior){
    static const struct record empty;
    if(!r->level)return !memcmp(&empty,r,sizeof(empty));
    if(r->level!=INVALIDATED&&r->level!=(prior?SUPERSEDED:CONFIRMED))return 0;
    if(r->revision<1||r->revision>=2147483647||r->p.n<1||r->p.n>V10_ROWS||
       r->nlabels<1||r->nlabels>V11_QUESTIONS||!r->key[0]||r->key[V10_LINE])return 0;
    for(int j=0;r->key[j];j++)if(r->key[j]<32||r->key[j]>126)return 0;
    for(int j=0;j<r->nlabels;j++){
        const struct v12_label *l=r->labels+j;
        if((unsigned)l->q.kind>2||(l->r.status!=OK&&l->r.status!=V10_OVERFLOW))return 0;
    }
    int deps=0;
    for(int j=0;j<r->p.n;j++){
        const int *row=r->p.rows[j];
        if(row[0]<V10_X||row[0]>V10_CALL)return 0;
        if(row[0]==V10_CALL){
            if((unsigned)row[1]>=V10_SLOTS||row[1]==id)return 0;
            deps|=1<<row[1];
        }
    }
    for(int j=0;j<V10_SLOTS;j++)if(r->dependency[j]<0||
        (!!(deps&(1<<j))!=!!r->dependency[j]))return 0;
    return 1;
}
extern int v14_rebuild(int slot,int revision,int last,const struct v10_program *p);
static int recover(void){
    if(snap.magic!=MAGIC||snap.format!=FORMAT)return MALFORMED;
    for(int i=0;i<V10_SLOTS;i++){
        if((!snap.live[i].level&&snap.last[i])||
           (snap.history[i].level&&snap.history[i].revision>=snap.live[i].revision)||
           !valid_record(snap.live+i,i,0)||!valid_record(snap.history+i,i,1)||
           (unsigned)snap.nerrors[i]>4)return MALFORMED;
    }
    v10_snapshot(0);memcpy(saved_live,live,sizeof(live));
    v10_reset();memcpy(live,snap.live,sizeof(live));
    int rc=OK,installed=0;
    for(int pass=0;pass<2&&!rc;pass++)for(int i=0;i<V10_SLOTS&&!rc;i++){
        const struct record *r=live+i;
        int linked=0;
        for(int j=0;j<V10_SLOTS;j++)linked|=!!r->dependency[j];
        if(!r->level||linked!=pass)continue;
        rc=v14_rebuild(i,r->revision,snap.last[i],r->level==CONFIRMED?&r->p:0);
        if(!rc&&r->level==CONFIRMED){
            if(!v11_allowed(i)||!replay_record(i,r))rc=STALE;
            else installed++;
        }
    }
    if(!rc)rc=v14_unpack(&snap.book);
    if(rc){
        v10_snapshot(1);memcpy(live,saved_live,sizeof(live));return rc;
    }
    memcpy(history,snap.history,sizeof(history));
    memcpy(errors,snap.errors,sizeof(errors));memcpy(nerrors,snap.nerrors,sizeof(nerrors));
    memset(&draft,0,sizeof(draft));memset(&meter,0,sizeof(meter));
    int a[]={installed,sizeof(snap),(int)expected_crc};vals("RESTORED",a,3);return OK;
}
int v14_restore(void){
    int rc=MALFORMED;
    if(loading&&received==sizeof(snap)&&checksum()==expected_crc)rc=recover();
    v14_drop();return rc;
}
