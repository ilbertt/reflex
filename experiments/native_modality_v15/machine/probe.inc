/* Device conformance only. This harness replaces desk.inc in the isolated
   fixture probe and never in production images. */
static unsigned *fb;
void desk_char(char c){(void)c;}
static void desk_init(void){
    fb=screen_init();
    if(fb)for(int y=0;y<600;y++)for(int x=0;x<800;x++)fb[y*800+x]=(x&255)<<16|(y&255)<<8|0x42;
}
static void desk_after(void){}
static int desk_command(char *s){(void)s;return -1;}
static void desk_poll(void){
    int x=0,y=0,b=0;
    int event=input_poll(&x,&y,&b);
    if(event){
        int row[]={event,x,y,b};
        vals("DEVICE",row,4);
        if(event==13)done(OK);
        if(fb&&event<0)fb[y*800+x]=0xffffff;
    }
}
void desk_pack(int *p){(void)p;}
int desk_check(const int *p){(void)p;return 0;}
void desk_unpack(const int *p){(void)p;}
