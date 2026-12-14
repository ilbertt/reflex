/* Host geometry and state contract, independent of pixel implementation. */
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static int pointer, result, trace, magnitude, stale, errors, empty, selected, tail, labels;
static void box(int x,int y,int w,int h) {
    assert(!pointer && x>=0 && y>=0 && w>0 && h>0 && x<=800-w && y<=600-h);
}
static void d_rect(int x,int y,int w,int h,unsigned rgb) {
    box(x,y,w,h);
    if(w==4 && h==4 && y>230 && y<320) ++trace;
    if(x==425 && y==273 && rgb==0xffbd68) magnitude=w;
    if(x==16 && y==120 && w==3 && h==24) ++selected;
}
static void d_frame(int x,int y,int w,int h,unsigned rgb) {
    (void)rgb;
    box(x,y,w,h);
}
static void d_text(int x,int y,const char *s,unsigned rgb,int scale) {
    (void)rgb;
    if(!*s) return;
    box(x,y,(int)strlen(s)*6*scale,8*scale);
    if(!strcmp(s,"STALE")) ++stale;
    if(!strcmp(s,"ERROR")) ++errors;
    if(!strcmp(s,"EMPTY")) ++empty;
    if(y==382) ++labels;
    if(y==538 && x==46 && strlen(s)==60 && s[59]=='Z') ++tail;
}
static void d_num(int x,int y,int v,unsigned rgb,int scale) {
    char buf[16];
    snprintf(buf,sizeof(buf),"%d",v);
    d_text(x,y,buf,rgb,scale);
    if(x==425 && y==173) ++result;
}
static void d_pointer(int x,int y) {
    box(x,y,1,1);
    pointer=1;
}
#include "panels.h"

static void check(const struct panel *p) {
    pointer=result=trace=magnitude=stale=errors=empty=selected=tail=labels=0;
    paint(p);
    assert(pointer && labels==4);
}

int main(void) {
    struct panel p={0};
    check(&p);
    assert(empty && !result);
    memset(p.title,'Q',sizeof(p.title));
    memset(p.text,'x',sizeof(p.text));
    memset(p.messages,'a',sizeof(p.messages));
    p.text[127]='Z';
    p.live=1; p.style=2; p.event=1; p.count=64;
    p.result=INT_MIN;
    p.forwards=INT_MIN; p.calls=INT_MAX;
    for(int i=0;i<64;i++) {
        p.history[i]=i%2 ? INT_MIN : INT_MAX;
        p.rows[i][0]=INT_MIN; p.rows[i][1]=INT_MAX; p.rows[i][2]=i;
    }
    for(int i=0;i<4;i++) {
        p.mx=200*i+199; p.my=409; p.report=i%2;
        p.first=p.selected=21*i;
        check(&p);
        assert(trace==64 && result==1 && selected==1 && tail==1);
    }
    p.style=1;
    check(&p);
    assert(magnitude==334 && result && !trace);
    p.live=2;
    check(&p);
    assert(stale && !result && !trace && !magnitude);
    p.live=1; p.status=INT_MIN;
    check(&p);
    assert(errors && !result);
    p.style=2; p.status=0; p.result=0; p.history[0]=0;
    p.count=1; p.first=INT_MAX; p.mx=INT_MIN; p.my=INT_MAX;
    check(&p);
    assert(trace==1 && result);
    p.count=INT_MIN;
    check(&p);
    assert(!trace);
    p.count=INT_MAX;
    check(&p);
    assert(trace==64);
    puts("Panel geometry, state, limits and events passed");
    return 0;
}
