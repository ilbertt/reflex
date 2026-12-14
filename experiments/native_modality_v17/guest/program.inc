/* Injected after v16 job declarations. No text is ever decoded by this head. */
#include "guest/decoder.h"
extern const struct model17 student17;
extern const unsigned char student17_end[];
enum { MARK17=-17 };
static unsigned checksum17(const struct r16_program *p){
    const unsigned char *b=(const unsigned char *)p;
    unsigned h=2166136261u;
    for(unsigned i=0;i<sizeof(*p);i++)h=hash17(h,b[i]);
    return h;
}
static int check17(const struct worker16 *j){
    const struct r16_program *p=&j->p;
    if(j->decision[1]!=p->n||p->n<1||p->n>L17||
       (unsigned)j->decision[2]!=checksum17(p)||j->decision[3]||
       r16_validate(p))return STALE;
    for(int i=p->n;i<R16_ROWS;i++)
        for(int k=0;k<4;k++)if(p->rows[i][k])return STALE;
    return OK;
}
static int command17(const char *s){
    const char *q=after(s,"/program ");
    if(!q)return -1;
    target16=-1;
    int v[2];
    if(!numbers(&q,v,2)||!q[0]||(unsigned)v[0]>1||(unsigned)v[1]>2||
       !t14_get(0))return MALFORMED;
    memset(&draft16,0,sizeof(draft16));
    draft16.column=v[1];draft16.revision=t14_get(0)->version;
    int passes;
    unsigned long bytes=(unsigned long)student17_end-(unsigned long)&student17;
    u64 t=ticks();
    int rc=emit17(&student17,bytes,q,&draft16.p,&passes);
    u64 elapsed=ticks()-t;
    infer_jobs++;
    t=ticks();
    int invalid=r16_validate(&draft16.p);
    u64 validation=ticks()-t;
    for(int n=0;n<draft16.p.n;n++)vals("ROW17",draft16.p.rows[n],4);
    int meta[]={v[0],v[1],passes,draft16.p.n,rc,invalid,infer_jobs};
    vals("NATIVE17",meta,7);value64("INFER17",elapsed);value64("VALIDATE17",validation);
    if(rc||invalid){say("PASS17 No valid terminated program\n");return V10_CLARIFY;}
    draft16.decision[0]=MARK17;draft16.decision[1]=draft16.p.n;
    draft16.decision[2]=(int)checksum17(&draft16.p);
    target16=v[0];
    say("CHECK17 2 -3 4 0   STATE 5   /admit answer  or  /cancel\n");
    return OK;
}
