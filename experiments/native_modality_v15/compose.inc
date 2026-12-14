/* Compiler bridge. Each plan is a tuple of object IDs, port permutation
   and predicate. Only signed i32 ports cross the existing ring boundary. */
#include "policy/model.h"
struct report15 {
    int level, edge[5], ref[2], rev[2], answers[3], style, event;
    char title[128];
};
struct shelf15 { struct report15 now[2], prior[2]; int active; };
_Static_assert(sizeof(struct shelf15)<=2048,"snapshot capacity");
static struct shelf15 shelf;
static struct report15 queue15[4];
static int mode15=4, candidates, answered, offered, forwards15, tries15, replies15, reused15;
static const int questions[3][4]={{7,3,1,11},{-5,2,0,-4},{2,-6,2,3}};
static int good_edge(const int *e){
    return (unsigned)e[0]<3 && (unsigned)e[1]<2 && (unsigned)e[2]<2 &&
           e[3]==1-e[2] && (unsigned)e[4]<3;
}
/* Resolve numerical capability IDs by testing confirmed stateless leaves,
   never by comparing them against the user's desired workflow. */
static int handles15[3];
static int capability(int id){
    if(!v11_allowed(id))return -1;
    const struct v10_program *p=v10_current_program(id);
    if(!p||p->n!=3)return -1;
    const int *last=p->rows[2];
    if((unsigned)last[1]>1||last[2]!=1-last[1])return -1;
    int a=p->rows[last[1]][0],b=p->rows[last[2]][0];
    if(a==V10_Y&&b==V10_X&&last[0]!=V10_SUB){a=V10_X;b=V10_Y;}
    if(a!=V10_X||b!=V10_Y||last[0]<V10_ADD||last[0]>V10_MUL)return -1;
    return last[0]-V10_ADD;
}
static void catalog15(int detail){
    for(int k=0;k<3;k++)handles15[k]=-1;
    for(int i=0;i<3;i++){
        if(!v11_allowed(i))continue;
        const struct v10_program *p=v10_current_program(i);
        int pure=1;
        for(int j=0;j<p->n;j++){
            int op=p->rows[j][0];
            if(op==V10_LAST||op==V10_ACC||op==V10_CALL)pure=0;
        }
        if(!pure)continue;
        int a=0,b=0,rev=v10_revision(i);
        tries15+=2;
        int rc=v10_trial(i,rev,p,7,3,0,0,&a);
        rc|=v10_trial(i,rev,p,-5,2,0,0,&b);
        if(rc)continue;
        int kind=a==10&&b==-3?0:a==4&&b==-7?1:a==21&&b==-10?2:-1;
        if(kind<0||capability(i)!=kind)continue;
        handles15[kind]=i;
        /* slot, version, kind, i32 ports, side effects, deps, rows, evidence, samples */
        int obs[]={i,rev,kind,1,1,1,0,0,p->n,2,7,3,a,-5,2,b};
        if(detail)vals("OBJECT15",obs,16);
    }
}
static int current15(const struct report15 *r){
    if(!r->level||!good_edge(r->edge))return 0;
    for(int j=0;j<2;j++){
        int id=r->ref[j];
        if(id==-1){if(r->rev[j])return 0;continue;}
        if((unsigned)id>=3||capability(id)!=r->edge[j]||v10_revision(id)!=r->rev[j])return 0;
    }
    return 1;
}
static void emit15(int *row,int id,int op,int a,int b){
    if(id>=0){row[0]=V10_CALL;row[1]=id;row[2]=a;row[3]=b;}
    else {row[0]=V10_ADD+op;row[1]=a;row[2]=b;}
}
static int step15(const struct report15 *r,const int *abc,int acc,int *out){
    if(!current15(r))return STALE;
    const int *e=r->edge;
    if((e[4]==1&&!abc[2])||(e[4]==2&&abc[2])){*out=acc;return OK;}
    struct v10_program p={5,{{V10_X},{V10_Y},{V10_ACC}}};
    emit15(p.rows[3],r->ref[0],e[0],e[2],e[3]);
    emit15(p.rows[4],r->ref[1],e[1],2,3);
    tries15++;
    reused15+=(r->ref[0]>=0)+(r->ref[1]>=0);
    return v10_trial(3,v10_revision(3),&p,abc[0],abc[1],acc,0,out);
}
static int replay15(const struct report15 *r){
    if(!current15(r))return 0;
    for(int i=0;i<3;i++){
        int result=0;
        if(step15(r,questions[i],questions[i][3],&result)||result!=r->answers[i])return 0;
    }
    return 1;
}
static void cancel15(void){candidates=answered=offered=0;}
static int next15(void){
    if(!candidates){say("PASS15 1\n");cancel15();return OK;}
    if(answered<3){vals("ASK15",questions[answered],4);return OK;}
    offered=1;queue15[0].level=2;
    vals("OFFER",queue15[0].edge,5);
    int meta[]={queue15[0].style,queue15[0].event,queue15[0].ref[0],queue15[0].ref[1]};
    vals("VIEW15",meta,4);
    return OK;
}
static int plan15(const char *text,const int *oracle){
    int plans[36][5],scores[36],style=0,event=1;
    cancel15();
    if(!*text||strlen(text)>=128)return MALFORMED;
    struct report15 *old=shelf.now+shelf.active;
    if(mode15==6&&old->level&&equal(text,old->title)&&replay15(old)){
        vals("LIVE",old->edge,5);return OK;
    }
    if(oracle){
        if(mode15!=5||!good_edge(oracle))return MALFORMED;
        memcpy(plans[0],oracle,sizeof(plans[0]));
    }else if(mode15==5)return MALFORMED;
    else if(mode15==1||mode15==7)p15_rank(text,0,plans,scores);
    else{p15_both(text,plans,scores,&style,&event);forwards15++;}
    int memory=mode15!=3&&mode15!=6;
    if(memory)catalog15(1);
    candidates=mode15==1||mode15==2||oracle?1:4;
    for(int i=0;i<candidates;i++){
        struct report15 *r=queue15+i;
        memset(r,0,sizeof(*r));memcpy(r->edge,plans[i],sizeof(r->edge));
        if(!good_edge(r->edge)){cancel15();return MALFORMED;}
        memcpy(r->title,text,strlen(text)+1);
        r->level=1;r->style=style;r->event=event;
        for(int j=0;j<2;j++){
            int id=memory?handles15[r->edge[j]]:-1;
            r->ref[j]=id;r->rev[j]=id<0?0:v10_revision(id);
        }
        vals(i?"ALT15":"PROPOSE",r->edge,5);
    }
    return next15();
}
static int reply15(int value){
    if(!candidates||answered>=3)return STALE;
    int kept=0;
    replies15++;
    for(int i=0;i<candidates;i++){
        int v=0;
        if(step15(queue15+i,questions[answered],questions[answered][3],&v)||v!=value)continue;
        queue15[i].answers[answered]=value;
        queue15[kept++]=queue15[i];
    }
    answered++;candidates=kept;
    return next15();
}
static int fold15(const struct report15 *r,const struct t14_table *t,int *out,int *hist){
    if(!current15(r))return STALE;
    int acc=0;
    for(int i=0;t&&i<t->count;i++){
        int rc=step15(r,t->rows[i].field,acc,&acc);
        if(rc)return rc;
        if(hist)hist[i]=acc;
    }
    *out=acc;return OK;
}
static int install15(int undo){
    if(!t14_get(0))return HANDLE;
    int i=shelf.active;
    struct report15 *r=undo?shelf.prior+i:queue15;
    if((!undo&&!offered)||!replay15(r))return STALE;
    int result=0;
    int rc=fold15(r,t14_get(0),&result,0);
    if(rc)return rc;
    struct report15 next=*r;
    shelf.prior[i]=shelf.now[i];
    next.level=3;shelf.now[i]=next;
    vals("LIVE",next.edge,5);
    cancel15();return OK;
}
void desk_pack(int *p){memcpy(p,&shelf,sizeof(shelf));}
int desk_check(const int *p){
    struct shelf15 tmp;
    memcpy(&tmp,p,sizeof(tmp));
    if((unsigned)tmp.active>=2)return MALFORMED;
    for(int i=0;i<4;i++){
        struct report15 *r=i<2?tmp.now+i:tmp.prior+i-2;
        if(!r->level){
            static const struct report15 zero;
            if(memcmp(r,&zero,sizeof(zero)))return MALFORMED;
            continue;
        }
        for(int j=0;j<128&&r->title[j];j++)
            if(r->title[j]<32||r->title[j]>126)return MALFORMED;
        if(r->level!=3||r->title[127]||!r->title[0]||(unsigned)r->style>2||
           (unsigned)r->event>1||!replay15(r))return STALE;
    }
    return OK;
}
void desk_unpack(const int *p){memcpy(&shelf,p,sizeof(shelf));cancel15();}
