/* Included after desk and jobs controls. No receipt is sent until the normal
   READY line, even when the recovered state contains event subscriptions. */
extern int silent16;
extern void mount16(void);
extern int storage16_trusted(int,int);
static void startup16(void){
    silent16=1;
    jobs_init();
    mount16();
    desk_init();
    if(t14_get(0))line15("Sheet recovered. /persist saves changes to the attached disk.");
    else line15("Use /disk to inspect storage and /persist to commit.");
    dirty[0]=dirty[1]=1;
    desk_after();
    silent16=0;
}
/* Called only at a trusted, confirmed action boundary. The argument is
   reserved for a future volume identifier. No raw I/O or test cuts. */
int storage16_action(int code,int argument){
    if(argument||(unsigned)code>3)return MALFORMED;
    int rc=storage16_trusted(code,0);
    if(!rc&&code>=2){
        timer.armed=cell_timer.armed=slot=0;
        dirty[0]=dirty[1]=1;
    }
    return rc;
}
static int command16(char *s){
    if(equal(s,"/disk"))return storage16_action(0,0);
    if(equal(s,"/persist"))return storage16_action(1,0);
    if(equal(s,"/recover"))return storage16_action(2,0);
    if(equal(s,"/previous"))return storage16_action(3,0);
    const char *phase=after(s,"/cut ");
    if(phase){
        if(*phase<'1'||*phase>'5'||phase[1])return MALFORMED;
        return storage16_trusted(1,*phase-'0');
    }
    int rc=jobs_command(s);
    return rc>=0?rc:desk_command(s);
}
