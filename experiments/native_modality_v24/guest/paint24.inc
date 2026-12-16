/* Live framebuffer. Only typed fields from the authoritative guest view are
   drawn. The client can add interaction controls independently. */
static void caption24(int x,int y,int *s,int width,unsigned color,int scale){
    char label[25];
    int i=0;
    for(;i<width&&i<24&&s[i];i++)
        label[i]=(s[i]>=32&&s[i]<=126)?(char)s[i]:'?';
    label[i]=0;
    d_text(x,y,label,color,scale);
}

static void live24_paint(void){
    static int words[4096],old[4096],last;
    if(!visible)return;
    int n=live_view(words);
    if(n<36||n>4096)return;
    int nc=words[2],nr=words[3];
    if((unsigned)words[11]>40||(unsigned)nc>6||(unsigned)nr>32||n<36+18*nc+nr*nc)return;
    if(last==n&&!memcmp(words,old,n*4))return;
    memcpy(old,words,n*4);
    last=n;
    unsigned ink=0xecf4fc,sub=0x99aebe,mint=0x51e6be,orange=0xffc071;
    unsigned bg=0x0b141f,card=0x132331,rule=0x274152;
    int preview=words[1]>0;
    d_rect(0,0,800,600,bg);
    d_rect(0,0,800,4,preview?orange:mint);
    for(int i=0;i<3;i++)d_rect(24+6*i,29-5*i,4,5+5*i,mint);
    d_text(54,19,"REFLEX LIVE",ink,2);
    d_text(459,23,"REV",sub,1);
    d_num(490,19,words[0],ink,2);
    d_text(662,19,preview?"PREVIEW":"COMMITTED",preview?orange:mint,2);
    d_rect(24,52,752,1,rule);
    if(words[12])caption24(24,76,words+12,24,ink,3);
    else d_text(24,76,"WORKSPACE",ink,3);
    d_text(636,84,"ROWS",sub,1);
    d_num(676,78,nr,ink,2);
    d_text(721,84,"COLS",sub,1);
    d_num(760,78,nc,ink,2);
    d_rect(24,122,752,310,card);
    if(!nc){
        d_text(289,245,"NO FIELDS YET",sub,3);
        d_text(205,294,"ADD A FIELD FROM THE LIVE CLIENT",mint,2);
    }else{
        int width=752/nc,start=nr>9?nr-9:0;
        int *data=words+36+18*nc;
        int first_text=36+18*nc+nr*nc+9+2*words[11];
        int strings=0;
        for(int j=0;j<nc;j++)strings+=words[36+j*18+1]==2;
        int ordinal=0;
        for(int j=0;j<nc;j++){
            int x=24+j*width;
            int *col=words+36+18*j;
            int sel=(words[4]>>j)&1;
            if(sel)d_rect(x,122,width,310,0x163b42);
            d_rect(x,122,width,3,sel?mint:rule);
            int scale=(nc<=3)?2:1;
            caption24(x+9,137,col+2,16,sel?mint:ink,scale);
            d_text(x+9,158,col[1]==2?"TEXT":col[1]==3?"DATE":"I32",sub,1);
            d_text(x+53,158,"#",sub,1);
            d_num(x+61,158,col[0],sub,1);
            for(int i=start;i<nr;i++){
                int y=176+(i-start)*28;
                int v=data[i*nc+j];
                int inset=col[1]==2?12:0;
                d_rect(x,y,width,1,rule);
                if(inset){
                    int pos=first_text+16*(i*strings+ordinal);
                    if(pos>=0&&pos<=n-16){
                        caption24(x+10,y+9,words+pos,16,ink,scale);
                        continue;
                    }
                }
                if(inset)d_text(x+10,y+9,"#",sub,1);
                int number_scale=(nc<=4||(v>=-999999&&v<=9999999))?2:1;
                d_num(x+10+inset,y+8,v,ink,number_scale);
            }
            ordinal+=col[1]==2;
        }
        if(!nr)d_text(302,284,"WAITING FOR DATA",sub,2);
    }
    int at=words[9]==1?285:words[9]==2?546:24;
    unsigned color=words[7]?0xff7169:mint;
    d_rect(24,454,752,92,card);
    d_rect(at,454,230,3,color);
    d_text(at+10,470,"RESULT",sub,1);
    if(words[5])d_num(at+10,493,words[6],color,words[8]==2?3:2);
    else d_text(at+10,493,"-",sub,2);
    d_text(24,572,"EXECUTION",sub,1);
    d_text(100,568,words[10]==1?"ON APPEND":words[10]==2?"TIMER":"MANUAL",mint,2);
    d_text(550,572,"STEPS",sub,1);
    d_num(600,568,words[11],ink,2);
}
