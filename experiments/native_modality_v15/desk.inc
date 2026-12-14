#include "compose.inc"
#include "draw.h"
#include "panels.h"
static struct panel ui;
static int visible,dirty[2],seen[2],status15[2],totals[2],series[2][64];
static int skip_frame;
static u64 paint_cycles;
#include "commands.inc"

static void line15(const char *s){
    for(int i=0;i<3;i++)memcpy(ui.messages[i],ui.messages[i+1],128);
    int i=0;
    while(i<124&&s[i]){ui.messages[3][i]=s[i];i++;}
    ui.messages[3][i]=0;
}
void desk_char(char c){
    static char line[128];
    static int n;
    if(!visible)return;
    if(c!='\n'){if(n<127&&c>=32)line[n++]=c;return;}
    line[n]=0;n=0;
    if(!*line||after(line,"DONE 0 ")||after(line,"BLOCK ")||after(line,"PAINT15 ")||
       after(line,"OBJECT15 ")||after(line,"ALT15 ")||after(line,"TOTAL ")||
       after(line,"BUDGET")||after(line,"OP_")||after(line,"REFLEX14 ")||after(line,"TIME15 "))return;
    line15(line);
}
static void render15(void){
    if(!visible)return;
    int k=shelf.active;
    struct report15 *r=shelf.now+k;
    const struct t14_table *t=t14_get(0);
    ui.count=t?t->count:0;
    for(int i=0;i<ui.count;i++)memcpy(ui.rows[i],t->rows[i].field,sizeof(ui.rows[i]));
    if(ui.first>=ui.count)ui.first=0;
    if(ui.selected>=ui.count)ui.selected=-1;
    ui.report=k;
    ui.live=!r->level?0:!current15(r)||seen[k]!=(t?t->version:0)?2:1;
    ui.style=r->style;ui.event=r->event;ui.result=totals[k];ui.status=status15[k];
    ui.forwards=forwards15;ui.calls=tries15;
    memcpy(ui.title,r->title,128);
    memcpy(ui.history,series[k],sizeof(ui.history));
    u64 t0=ticks();paint(&ui);paint_cycles=ticks()-t0;
}
static void desk_init(void){
    unsigned *screen=screen_init();
    if(screen){d_init(screen);visible=1;}
    ui.selected=-1;ui.mx=400;ui.my=300;
    line15("Start empty. /table 0 1 1 1 creates a sheet. /help15 for controls.");
    render15();
}
static void desk_after(void){
    const struct t14_table *t=t14_get(0);
    for(int i=0;i<2;i++){
        struct report15 *r=shelf.now+i;
        int rev=t?t->version:0;
        if(!r->level||(!dirty[i]&&(!r->event||seen[i]==rev)))continue;
        u64 start=ticks();
        memset(series[i],0,sizeof(series[i]));
        totals[i]=0;status15[i]=fold15(r,t,totals+i,series[i]);
        u64 elapsed=ticks()-start;
        dirty[i]=0;seen[i]=rev;
        int out[]={i,status15[i],totals[i],rev,forwards15,tries15};
        vals("RESULT15",out,6);
        value64("TIME15",elapsed);
    }
    if(!skip_frame)render15();
    skip_frame=0;
}
static void desk_poll(void){
    static int buttons;
    int b=0,key=input_poll(&ui.mx,&ui.my,&b);
    if(!key)return;
    if(key<0){
        int click=(b&1)&&!(buttons&1);buttons=b;
        if(click&&ui.my>=370&&ui.my<410){
            static char commands[4][16]={"/report 0","/report 1","/refresh","/undo"};
            dispatch(commands[ui.mx/200]);return;
        }
        if(click&&ui.mx>=16&&ui.mx<384&&ui.my>=120&&ui.my<360){
            int row=ui.first+(ui.my-120)/24;
            if(row<ui.count){
                ui.selected=row;
                memcpy(ui.text,"/edit ",6);
                int n=6;
                if(row>=10)ui.text[n++]='0'+row/10;
                ui.text[n++]='0'+row%10;ui.text[n++]=' ';ui.text[n]=0;
            }
        }
    }else{
        int len=strlen(ui.text);
        if(key==13&&len){
            char line[128];memcpy(line,ui.text,len+1);ui.text[0]=0;
            dispatch(line);return;
        }
        if(key==8&&len)ui.text[len-1]=0;
        if(key==27)ui.text[0]=0;
        if(key>=32&&key<=126&&len<127){ui.text[len]=key;ui.text[len+1]=0;}
    }
    render15();
}
