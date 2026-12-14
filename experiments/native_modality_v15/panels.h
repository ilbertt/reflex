#ifndef REFLEX15_PANELS_H
#define REFLEX15_PANELS_H

struct panel {
    int count, first, selected, report, live, style, event, result, status, history[64];
    int forwards, calls, mx, my;
    int rows[64][3];
    char text[128], title[128], messages[4][128];
};

enum {
    PN_BG=0x081321, PN_CARD=0x101f31, PN_ROW=0x14273b, PN_EDGE=0x284058,
    PN_INK=0xecf5ff, PN_DIM=0xaac0d7, PN_MINT=0x4fe6c6, PN_HOT=0xffbd68,
    PN_PICK=0x12464d, PN_BAD=0xff877f
};

static int pn_len(const char s[128]) {
    int n=0;
    while(n<128 && s[n]) ++n;
    return n;
}

/* Signed magnitude through unsigned arithmetic, including INT_MIN. */
static unsigned pn_abs(int v) { return v<0 ? 0u-(unsigned)v : (unsigned)v; }
static int pn_width(int v) {
    unsigned n=pn_abs(v);
    int w=1+(v<0);
    while(n>=10) { n/=10; ++w; }
    return w;
}

static void pn_table(const struct panel *p,int n) {
    int first=(unsigned)p->first<(unsigned)n ? p->first : 0;
    d_rect(16,60,368,300,PN_CARD);
    d_text(30,72,"Records",PN_INK,2);
    d_num(128,72,n,PN_MINT,2);
    d_text(241,76,"CLICK A ROW TO EDIT",PN_DIM,1);
    d_rect(16,98,368,22,PN_ROW);
    d_text(30,105,"ID",PN_DIM,1);
    d_text(145,105,"X",PN_MINT,1);
    d_text(251,105,"Y",PN_MINT,1);
    d_text(345,105,"KEY",PN_MINT,1);
    for(int i=0;i<10;++i) {
        int row=first+i, y=120+i*24;
        int selected=row<n && p->selected==row;
        d_rect(16,y,368,24,selected ? PN_PICK : i%2 ? PN_ROW : PN_CARD);
        if(row>=n) continue;
        if(selected) d_rect(16,y,3,24,PN_MINT);
        d_num(30,y+8,row,selected ? PN_MINT : PN_DIM,1);
        for(int j=0;j<3;++j) {
            int v=p->rows[row][j], w=pn_width(v), z=w<=7 ? 2 : 1;
            d_num(151+j*106-w*6*z,y+12-4*z,v,v<0 ? PN_HOT : PN_INK,z);
        }
    }
    if(!n) {
        d_text(95,197,"No records yet",PN_DIM,2);
        d_text(93,226,"/table 0 1 1 1   THEN   /row 0 X Y KEY",PN_MINT,1);
    }
}

/* The bar is relative to the peak absolute prefix. The trace uses a
   symmetric vertical range, including a zero line and all 64 samples. */
static void pn_plot(const struct panel *p,int n) {
    unsigned peak=pn_abs(p->result);
    for(int i=0;i<n;++i) {
        unsigned a=pn_abs(p->history[i]);
        if(a>peak) peak=a;
    }
    if(!peak) peak=1;
    if(p->style==1) {
        int w=(int)((unsigned long long)pn_abs(p->result)*334/peak);
        d_text(425,252,"MAGNITUDE / PEAK",PN_DIM,1);
        d_rect(425,273,334,18,PN_EDGE);
        if(w) d_rect(425,273,w,18,p->result<0 ? PN_HOT : PN_MINT);
    } else if(p->style==2) {
        d_text(425,232,"RUNNING HISTORY",PN_DIM,1);
        d_rect(425,277,334,1,PN_EDGE);
        int last=277;
        for(int i=0;i<n;++i) {
            int x=425+(n>1 ? i*330/(n-1) : 0);
            int y=277-(int)((long long)p->history[i]*30/(long long)peak);
            if(i) {
                int prev=425+(i-1)*330/(n-1);
                d_rect(prev,last,x-prev,1,PN_DIM);
                d_rect(x,last<y ? last : y,1,(last<y ? y-last : last-y)+1,PN_DIM);
            }
            d_rect(x-1,y-1,4,4,p->history[i]<0 ? PN_HOT : PN_MINT);
            last=y;
        }
    } else {
        d_text(425,269,"NUMERIC READOUT",PN_DIM,1);
    }
}

static void pn_report(const struct panel *p,int n) {
    int live=p->live==1, stale=p->live==2;
    d_rect(396,60,388,300,PN_CARD);
    d_text(418,72,p->report==1 ? "Report 2" : "Report 1",PN_INK,2);
    unsigned color=stale ? PN_HOT : !live ? PN_DIM : p->status ? PN_BAD : PN_MINT;
    d_rect(670,76,8,8,color);
    d_text(688,76,stale ? "STALE" : !live ? "EMPTY" : p->status ? "ERROR" : "READY",color,1);
    d_rect(416,98,348,1,PN_EDGE);
    if(!live && !stale) {
        d_text(425,165,"Request a new report",PN_INK,2);
        d_text(425,198,"/plan REQUEST",PN_MINT,2);
        d_text(425,243,"CONFIRM THE EXAMPLES WITH /reply NUMBER",PN_DIM,1);
        d_text(425,261,"USE /keep TO INSTALL THE OFFER",PN_DIM,1);
        return;
    }
    int len=pn_len(p->title);
    for(int start=0,line=0;start<len;++line) {
        int end=start+55<len ? start+55 : len;
        if(end<len) {
            int cut=end;
            while(cut>start+43 && p->title[cut]!=' ') --cut;
            if(p->title[cut]==' ') end=cut;
        }
        char buf[56];
        for(int i=start;i<end;++i) buf[i-start]=p->title[i];
        buf[end-start]=0;
        d_text(425,113+line*13,buf,PN_DIM,1);
        start=end;
        while(start<len && p->title[start]==' ') ++start;
    }
    if(stale) {
        d_text(425,186,"Refresh required",PN_HOT,2);
        d_text(425,217,"RUN TO RECHECK DEPENDENCIES",PN_DIM,1);
    } else if(p->status) {
        d_text(425,186,"Execution error",PN_BAD,2);
        d_num(425,215,p->status,PN_HOT,2);
    } else {
        d_num(425,173,p->result,p->result<0 ? PN_HOT : PN_INK,5);
        pn_plot(p,n);
    }
    d_rect(416,320,348,1,PN_EDGE);
    d_text(425,336,p->event ? "ON CHANGE" : "MANUAL",PN_MINT,1);
    d_text(674,336,"SIGNED I32",PN_DIM,1);
}

static void paint(const struct panel *p) {
    int n=p->count<0 ? 0 : p->count>64 ? 64 : p->count;
    int mx=(unsigned)p->mx<800 ? p->mx : 0, my=(unsigned)p->my<600 ? p->my : 0;
    d_rect(0,0,800,600,PN_BG);
    for(int i=0;i<3;++i) d_rect(18+8*i,29-6*i,5,9+6*i,PN_MINT);
    d_text(55,19,"REFLEX / 15",PN_INK,2);
    d_text(214,23,"WORKSPACE",PN_DIM,1);
    d_text(420,23,"FORWARDS",PN_DIM,1);
    d_num(479,23,p->forwards,PN_MINT,1);
    d_text(627,23,"CALLS",PN_DIM,1);
    d_num(670,23,p->calls,PN_MINT,1);
    pn_table(p,n);
    pn_report(p,n);
    static const char *labels[]={"Report 1","Report 2","Run","Undo"};
    for(int i=0;i<4;++i) {
        int hover=my>=370 && my<410 && mx/200==i;
        int active=i<2 && p->report==i;
        d_rect(200*i,370,200,40,active ? PN_PICK : hover ? PN_EDGE : PN_ROW);
        if(active) d_rect(200*i,370,200,3,PN_MINT);
        if(hover) d_frame(200*i,370,200,40,PN_MINT);
        d_text(200*i+(i<2 ? 52 : i==2 ? 82 : 76),382,labels[i],
               active ? PN_MINT : i==3 ? PN_HOT : PN_INK,2);
    }
    d_text(20,425,"ACTIVITY",PN_MINT,1);
    d_rect(86,429,694,1,PN_EDGE);
    for(int i=0;i<4;++i) {
        char buf[129];
        int len=pn_len(p->messages[i]);
        for(int j=0;j<len;++j) buf[j]=p->messages[i][j];
        buf[len]=0;
        d_text(16,445+i*17,buf,i==3 ? PN_INK : PN_DIM,1);
    }
    d_rect(16,522,768,48,PN_CARD);
    d_frame(16,522,768,48,PN_MINT);
    d_text(26,538,">",PN_MINT,2);
    int len=pn_len(p->text), shown=len>60 ? 60 : len;
    char tail[61];
    for(int i=0;i<shown;++i) tail[i]=p->text[len-shown+i];
    tail[shown]=0;
    d_text(46,538,shown ? tail : "/row 0 X Y KEY    /plan request    /help15",
           shown ? PN_INK : PN_DIM,2);
    d_rect(42+shown*12,535,2,21,PN_MINT);
    d_text(20,581,"ENTER  SUBMIT      ESC  CLEAR      /page INDEX  SCROLL",PN_DIM,1);
    d_pointer(mx,my);
}
#endif
