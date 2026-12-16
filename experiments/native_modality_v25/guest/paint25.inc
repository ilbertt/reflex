/* All values here are read directly from the trusted workspace. */
static void caption25(int x,int y,const unsigned char *s,int width,unsigned color,int scale){
    char label[25];
    memcpy(label,s,width);label[width]=0;
    d_text(x,y,label,color,scale);
}
static void live25_paint(void){
    if(!visible)return;
    struct l25_data *s=l25_tx?&l25_work:&l25_current;
    static int old_rev=-1,old_tx,old_seq,old_sel;
    if(old_rev==s->rev&&old_tx==l25_tx&&old_seq==l25_seq&&old_sel==l25_sel)return;
    old_rev=s->rev;old_tx=l25_tx;old_seq=l25_seq;old_sel=l25_sel;
    int nc=s->cols,nr=s->rows,preview=l25_tx!=0;
    unsigned ink=0xecf4fc,sub=0x99aebe,mint=0x51e6be,orange=0xffc071;
    unsigned bg=0x0b141f,card=0x132331,rule=0x274152;
    d_rect(0,0,800,600,bg);
    d_rect(0,0,800,4,preview?orange:mint);
    d_text(24,19,"REFLEX PERSONAL",ink,2);
    d_text(459,23,"REV",sub,1);
    d_num(490,19,s->rev,ink,2);
    d_text(662,19,preview?"PREVIEW":"COMMITTED",preview?orange:mint,2);
    d_rect(24,52,752,1,rule);
    if(s->title[0])caption25(24,76,s->title,24,ink,3);
    else d_text(24,76,"WORKSPACE",ink,3);
    d_text(636,84,"ROWS",sub,1);
    d_num(676,78,nr,ink,2);
    d_rect(24,122,752,310,card);
    if(!nc)d_text(289,245,"NO FIELDS YET",sub,3);
    for(int j=0;j<nc;j++){
        int width=752/nc,x=24+j*width;
        int sel=(l25_sel>>j)&1;
        if(sel)d_rect(x,122,width,310,0x163b42);
        d_rect(x,122,width,3,sel?mint:rule);
        int scale=nc<=3?2:1;
        caption25(x+9,137,s->col[j].name,16,sel?mint:ink,scale);
        d_text(x+9,158,s->col[j].type==2?"TEXT":s->col[j].type==3?"DATE":"I32",sub,1);
        int start=nr>9?nr-9:0;
        for(int i=start;i<nr;i++){
            int y=176+(i-start)*28;
            d_rect(x,y,width,1,rule);
            if(s->col[j].type==2)caption25(x+9,y+8,s->text[i][j],16,ink,scale);
            else d_num(x+9,y+8,s->row[i][j],ink,scale);
        }
    }
    for(int j=0;j<4;j++){
        struct l25_fn *f=&s->fn[j];
        if(!f->id||!f->visible)continue;
        int x=24+j*190;
        unsigned color=f->red?0xff7169:mint;
        d_rect(x,454,181,108,card);
        d_rect(x,454,181,3,color);
        d_text(x+10,470,"FUNCTION",sub,1);
        d_num(x+92,470,f->id,ink,1);
        if(f->has)d_num(x+10,492,f->result,color,2);
        d_text(x+10,536,f->event==1?"ON APPEND":f->event==2?"TIMER":"MANUAL",sub,1);
    }
}
