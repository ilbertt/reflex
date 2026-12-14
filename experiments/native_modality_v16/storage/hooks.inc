/* Included after desk and jobs controls. No receipt is sent until the normal
   READY line, even when the recovered state contains event subscriptions. */
extern int silent16;
extern void mount16(void);
extern int disk_command(char *);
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
static int command16(char *s){
    int rc=disk_command(s);
    if(rc>=0){
        if(!rc&&(equal(s,"/recover")||equal(s,"/previous"))){
            timer.armed=cell_timer.armed=slot=0;
            dirty[0]=dirty[1]=1;
        }
        return rc;
    }
    rc=jobs_command(s);
    return rc>=0?rc:desk_command(s);
}
