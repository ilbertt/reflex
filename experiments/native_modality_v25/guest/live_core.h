/* Personal ABI 2. COM2 admits typed words, never host instructions. */
enum { L25_COL=6, L25_ROWS=256, L25_LIMIT=40, L25_FORMAT=0x52323501 };
struct l25_field { int id,type; unsigned char name[16]; };
struct l25_fn {
    int id,revision,has,result,red,size,position,visible,event,period,mode,seed,cmp,threshold,steps;
    int tape[L25_LIMIT][2];
};
struct l25_data {
    int format,rev,cols,rows,created,invoked,modified,focus;
    unsigned char title[24];
    struct l25_field col[L25_COL];
    struct l25_fn fn[4];
    int row[L25_ROWS][L25_COL];
    unsigned char text[L25_ROWS][L25_COL][16];
};
static struct l25_data l25_current,l25_work,l25_tmp;
static int l25_init,l25_tx,l25_sel,l25_month,l25_undo,l25_fault,l25_seq,l25_open,l25_rollback;
static int l25_clock[4],l25_count[4],l25_error[4];
_Static_assert(sizeof(struct l25_data)<=32768,"Personal snapshot too large");

static int l25_find(const struct l25_data *s,int id){
    for(int i=0;i<4;i++)if(s->fn[i].id==id)return i;
    return -1;
}
static int l25_index(const struct l25_data *s,int id){
    for(int i=0;i<s->cols;i++)if(s->col[i].id==id)return i;
    return -1;
}
static int l25_emit(struct r16_program *p,int op,int a,int b,int c){
    if(p->n>=96)return 1;
    int *w=p->rows[p->n++];
    w[0]=op;w[1]=a;w[2]=b;w[3]=c;
    return 0;
}
/* R0 input reference, R1..10 stack, R11..14 temporaries, R15 zero. */
static int l25_compile(const struct l25_data *s,const struct l25_fn *f,struct r16_program *p,int complete){
    int d=0;
    p->n=0;
    if((unsigned)f->steps>L25_LIMIT)return 1;
#define L25_EMIT(op,a,b,c) do{if(l25_emit(p,(op),(a),(b),(c)))return 1;}while(0)
    for(int i=0;i<f->steps;i++){
        int op=f->tape[i][0],v=f->tape[i][1];
        if(op<1||op>24||(op>2&&op<=22&&v))return 1;
        if(op<=6||op==21||op>=23){
            if(d==10||(op==21&&!d))return 1;
            d++;
            if(op==2)L25_EMIT(5,d,v,0);
            else if(op==3)L25_EMIT(3,d,0,0);
            else if(op==21)L25_EMIT(11,d,d-1,0);
            else {
                int k;
                if(op==23){
                    k=l25_find(s,v);
                    if(k<0||!v||!s->fn[k].has||v==f->id)return 1;
                    k+=9;
                }else if(op==1||op==24){
                    k=l25_index(s,v);
                    if(k<0||s->col[k].type==2||(op==24&&s->col[k].type!=3))return 1;
                }else k=op+2;
                L25_EMIT(5,11,k,0);
                L25_EMIT(18,d,0,11);
                if(op==24){L25_EMIT(5,11,100,0);L25_EMIT(20,d,d,11);}
            }
        }else if(op==22){
            if(d!=1||i!=f->steps-1)return 1;
            L25_EMIT(13,1,0,0);
            return r16_validate(p);
        }else if(op==17||op==19||op==20){
            if(!d)return 1;
            if(op==17)L25_EMIT(10,d,d,15);
            else{
                if(op==19){
                    L25_EMIT(9,11,d,15);
                    L25_EMIT(15,11,p->n+2,0);
                }
                L25_EMIT(7,d,15,d);
            }
        }else if(op==18){
            if(d<3)return 1;
            /* if condition is zero, copy false operand */
            L25_EMIT(15,d-2,p->n+3,0);
            L25_EMIT(11,d-2,d-1,0);
            L25_EMIT(14,p->n+2,0,0);
            L25_EMIT(11,d-2,d,0);
            d-=2;
        }else{
            if(d<2)return 1;
            static const int codes[]={6,7,8,20,21,9,10,9};
            if(op<=14){
                L25_EMIT(codes[op-7],d-1,op==14?d:d-1,op==14?d-1:d);
            }else{
                L25_EMIT(10,11,d-1,15);
                L25_EMIT(10,12,d,15);
                L25_EMIT(op==15?6:8,11,11,12);
                L25_EMIT(10,d-1,11,15);
            }
            d--;
        }
    }
#undef L25_EMIT
    return complete?1:0;
}
static int l25_color(const struct l25_fn *f){
    int v=f->result,t=f->threshold;
    return f->has&&(f->cmp==12?v<t:f->cmp==13?v==t:f->cmp==14?v>t:0);
}
static int l25_eval(struct l25_data *s,struct l25_fn *f){
    struct r16_program p;
    if(l25_compile(s,f,&p,1))return 1;
    int value=f->seed;
    int start=f->mode||!s->rows?0:s->rows-1,end=!f->mode&&!s->rows?1:s->rows;
    for(int i=start;i<end;i++){
        int a[13]={0},used=0,st=value;
        if(s->rows)for(int j=0;j<s->cols;j++)a[j]=s->row[i][j];
        a[6]=s->rows;a[7]=i;a[8]=l25_month;
        for(int j=0;j<4;j++)a[9+j]=s->fn[j].result;
        int rc=r16_run(&p,a,13,&st,128,&value,&used);
        if(rc)return rc;
    }
    f->has=1;f->result=value;f->red=l25_color(f);
    s->invoked=s->focus=f->id;
    return 0;
}
/* Topologically order a subset of callbacks. Unscheduled dependencies
   are read as last committed or already staged values, never auto-invoked. */
static int l25_run(struct l25_data *s,int todo,int evaluate){
    while(todo){
        int before=todo;
        for(int j=0;j<4;j++)if(todo&(1<<j)){
            struct l25_fn *f=&s->fn[j];
            if((unsigned)f->steps>40)return 1;
            int deps=0;
            for(int i=0;i<f->steps;i++)if(f->tape[i][0]==23){
                int k=l25_find(s,f->tape[i][1]);
                if(k<0||!s->fn[k].id)return 1;
                deps|=1<<k;
            }
            if(deps&todo)continue;
            if(evaluate){
                int rc=l25_eval(s,f);
                if(rc)return rc;
            }
            todo&=~(1<<j);
        }
        if(before==todo)return 1;
    }
    return 0;
}
static int l25_plain(const unsigned char *p,int n){
    int done=0;
    for(int i=0;i<n;i++){
        if(!p[i])done=1;
        else if(done||p[i]<32||p[i]>126)return 0;
    }
    return 1;
}
static int l25_string(unsigned char *dst,int n,const int *p){
    for(int i=0;i<n;i++){
        if((unsigned)p[i]>126)return 1;
        dst[i]=(unsigned char)p[i];
    }
    return !l25_plain(dst,n);
}
static int l25_date(int x){
    int m=x/100%100,d=x%100,y=x/10000;
    static const int days[]={0,31,28,31,30,31,30,31,31,30,31,30,31};
    return y>=1&&y<=9999&&m>=1&&m<=12&&d>=1&&d<=days[m]+(m==2&&y%4==0&&(y%100!=0||y%400==0));
}
static int l25_valid(struct l25_data *s){
    if(s->format!=L25_FORMAT||s->rev<0||(unsigned)s->cols>6||(unsigned)s->rows>256||
       (s->rows&&!s->cols)||!l25_plain(s->title,24))return 0;
    int links[]={s->created,s->invoked,s->modified,s->focus};
    for(int j=0;j<4;j++)if(links[j]&&l25_find(s,links[j])<0)return 0;
    for(int j=0;j<s->cols;j++){
        struct l25_field *f=&s->col[j];
        if(f->id<100||l25_index(s,f->id)!=j||f->type<1||f->type>3||
           !f->name[0]||!l25_plain(f->name,16))return 0;
        for(int i=0;i<s->rows;i++){
            if(f->type==2&&(!l25_plain(s->text[i][j],16)||s->row[i][j]!=i*6+j+1))return 0;
            if(f->type==3&&!l25_date(s->row[i][j]))return 0;
        }
    }
    int mask=0;
    for(int j=0;j<4;j++){
        struct l25_fn *f=&s->fn[j];
        if(!f->id){
            if(f->event||f->has||f->steps)return 0;
            continue;
        }
        struct r16_program p;
        if(f->id<10||f->id>99||l25_find(s,f->id)!=j||f->revision<1||
           f->has!=1||(unsigned)f->mode>1||(unsigned)f->visible>1||
           (unsigned)f->event>2||f->period<1||f->period>86400||(unsigned)f->position>2||
           (f->size!=1&&f->size!=2)||(f->cmp&&(f->cmp<12||f->cmp>14))||
           f->red!=l25_color(f)||l25_compile(s,f,&p,1))return 0;
        mask|=1<<j;
    }
    return !l25_run(s,mask,0);
}
static int l25_publish(struct l25_data *s){
    if(l25_current.rev==2147483647)return 2;
    if(!l25_valid(s))return 1;
    int was=s->rev;
    s->rev=l25_current.rev+1;
    if(live_save(s,sizeof(*s))){s->rev=was;return 10;}
    for(int j=0;j<4;j++){
        struct l25_fn *old=&l25_current.fn[j],*f=&s->fn[j];
        if(f->id!=old->id||f->event!=old->event||f->period!=old->period){
            l25_clock[j]=l25_count[j]=l25_error[j]=0;
            if(f->id!=old->id)l25_sel&=~(64<<j);
        }
    }
    l25_current=*s;l25_tx=0;l25_sel&=1024-64+(1<<s->cols)-1;
    l25_undo=1;
    return 0;
}
static int l25_previous(struct l25_data *s){
    if(!l25_undo)return 2;
    if(l25_current.rev==1){
        memset(s,0,sizeof(*s));s->format=L25_FORMAT;
    }else if(live_load(s,sizeof(*s),1)||!l25_valid(s))return 2;
    s->rev=l25_current.rev;
    return 0;
}
static int l25_apply(struct l25_data *s,int op,const int *w,int n){
    if(op==21)return n||l25_seq?1:l25_previous(s);
    if(op==10)return n!=24||l25_string(s->title,24,w);
    if(op==11){
        if(n!=18||s->cols==6||w[0]<100||l25_index(s,w[0])>=0||
           w[1]<1||w[1]>3||!w[2]||(s->rows&&w[1]==3))return 1;
        struct l25_field *c=&s->col[s->cols];
        if(l25_string(c->name,16,w+2))return 1;
        c->id=w[0];c->type=w[1];
        for(int i=0;i<s->rows;i++)s->row[i][s->cols]=w[1]==2?i*6+s->cols+1:0;
        s->cols++;
        return 0;
    }
    if(op==16){
        if(n!=17||!w[1])return 1;
        int j=l25_index(s,w[0]);
        return j<0||l25_string(s->col[j].name,16,w+1);
    }
    if(!n||*w<10||*w>99)return 1;
    int id=*w++,slot=l25_find(s,id);
    n--;
    if(slot<0&&op==12){
        slot=l25_find(s,0);
        if(slot<0)return 4;
        s->fn[slot]=(struct l25_fn){.id=id,.size=1,.visible=1,.period=1};
        s->created=id;
    }
    if(slot<0)return 2;
    struct l25_fn *f=&s->fn[slot];
    s->focus=id;
    if(op==22)return n!=0;
    if(op==20)return n?1:l25_eval(s,f);
    if(op!=13){
        if(s->rev==2147483647)return 2;
        s->modified=id;f->revision=s->rev+1;
    }
    switch(op){
    case 12:
        if(n!=2||(unsigned)w[0]>1)return 1;
        f->mode=w[0];f->seed=w[1];f->steps=f->has=f->result=f->red=0;
        memset(f->tape,0,sizeof(f->tape));
        break;
    case 13:{
        if(n!=2||f->steps==40||l25_open!=id)return 1;
        f->tape[f->steps][0]=w[0];f->tape[f->steps++][1]=w[1];
        struct r16_program p;
        if(l25_compile(s,f,&p,0))return 1;
        if(w[0]==22)return l25_eval(s,f);
        break;
    }
    case 14:
        if(n!=2)return 1;
        if(w[0]==1&&(w[1]==1||w[1]==2))f->size=w[1];
        else if(w[0]==2&&(unsigned)w[1]<3)f->position=w[1];
        else if(w[0]==3&&(unsigned)w[1]<2)f->visible=w[1];
        else return 1;
        break;
    case 15:
        if(n!=2||(unsigned)w[0]>2||w[1]<1||w[1]>86400)return 1;
        f->event=w[0];f->period=w[1];
        break;
    case 17:
        if(n)return 1;
        memset(f,0,sizeof(*f));
        s->modified=s->focus=0;
        if(s->created==id)s->created=0;
        if(s->invoked==id)s->invoked=0;
        break;
    case 18:
        if(n!=2||(w[0]&&(w[0]<12||w[0]>14)))return 1;
        f->cmp=w[0];f->threshold=w[1];f->red=l25_color(f);
        break;
    case 19:
        if(n!=3||(unsigned)w[0]>=(unsigned)f->steps)return 1;
        f->tape[w[0]][0]=w[1];f->tape[w[0]][1]=w[2];
        return l25_eval(s,f);
    case 23:{
        if(n!=2||l25_index(s,w[1])<0)return 1;
        int changed=0;
        for(int i=0;i<f->steps;i++)if((f->tape[i][0]==1||f->tape[i][0]==24)&&f->tape[i][1]==w[0]){
            f->tape[i][1]=w[1];changed=1;
        }
        return changed?l25_eval(s,f):2;
    }
    default:return 1;
    }
    return 0;
}
/* At most 17+36+4*(19+80)+256*6*4 words. */
static int live_view(int *out){
    struct l25_data *s=l25_tx?&l25_work:&l25_current;
    int header[]={s->rev,l25_tx,s->cols,s->rows,l25_sel,s->created,s->invoked,
                  s->modified,s->focus,l25_month,l25_undo};
    int k=11;
    memcpy(out,header,sizeof header);
    memcpy(out+k,s->title,24);k+=6;
    for(int j=0;j<s->cols;j++){
        out[k++]=s->col[j].id;out[k++]=s->col[j].type;
        memcpy(out+k,s->col[j].name,16);k+=4;
    }
    for(int j=0;j<4;j++){
        struct l25_fn *f=&s->fn[j];
        unsigned hash=0;
        struct r16_program p;
        if(f->has&&!l25_compile(s,f,&p,1)){
            hash=2166136261u;
            for(int i=0;i<p.n;i++)for(int t=0;t<4;t++)
                hash=(hash^(unsigned)p.rows[i][t])*16777619u;
        }
        int words[]={f->id,f->revision,f->has,f->result,f->red,f->size,f->position,f->visible,
                     f->event,f->period,f->mode,f->seed,f->cmp,f->threshold,f->steps,
                     (int)hash,l25_count[j],l25_error[j],j};
        memcpy(out+k,words,sizeof words);k+=19;
        memcpy(out+k,f->tape,f->steps*8);k+=2*f->steps;
    }
    for(int i=0;i<s->rows;i++)for(int j=0;j<s->cols;j++){
        if(s->col[j].type==2){memcpy(out+k,s->text[i][j],16);k+=4;}
        else out[k++]=s->row[i][j];
    }
    return k;
}
static int l25_cmd(const int *w,int n){
    if(n<3||l25_fault)return 10;
    int op=w[0],rev=w[1],tx=w[2];
    w+=3;n-=3;
    if(!op)return n?1:0;
    if(rev!=l25_current.rev)return 2;
    if(op==1){
        if(tx<=0||l25_tx||n)return 2;
        l25_work=l25_current;l25_tx=tx;l25_seq=l25_open=l25_rollback=0;
        return 0;
    }
    if(tx!=l25_tx)return 2;
    if(tx){
        if(op==3&&!n){l25_tx=0;return 0;}
        if(op==2&&!n)return (l25_open||!l25_seq)?1:l25_publish(&l25_work);
        if(op<0||op/256!=l25_seq||l25_seq>=96||l25_rollback)return 2;
        op%=256;
        if((op==13)!=(l25_open!=0))return 1;
        l25_tmp=l25_work;
        int rc=l25_apply(&l25_tmp,op,w,n);
        if(!rc){
            if(op==12)l25_open=w[0];
            if(op==13&&w[1]==22)l25_open=0;
            l25_rollback=op==21;
            l25_work=l25_tmp;l25_seq++;
        }
        return rc;
    }
    if(op==4&&!n){
        int rc=l25_previous(&l25_tmp);
        return rc?rc:l25_publish(&l25_tmp);
    }
    if(op==5){
        int bits=0;
        for(int i=0;i<n;i++){
            int j=l25_index(&l25_current,w[i]);
            if(j<0){
                j=l25_find(&l25_current,w[i]);
                if(!w[i]||j<0)return 2;
                j+=6;
            }
            bits|=1<<j;
        }
        l25_sel=bits;
        return 0;
    }
    if(op==8&&n==1&&w[0]>=101&&w[0]<=999912&&w[0]%100>=1&&w[0]%100<=12){
        l25_month=w[0];return 0;
    }
    l25_tmp=l25_current;
    int todo=0;
    if(op==6){
        int i=l25_tmp.rows,k=0;
        if(i==256||!l25_tmp.cols)return 4;
        for(int j=0;j<l25_tmp.cols;j++){
            int type=l25_tmp.col[j].type;
            if(k>=n)return 1;
            if(type==2){
                if(k+16>n||l25_string(l25_tmp.text[i][j],16,w+k))return 1;
                k+=16;l25_tmp.row[i][j]=i*6+j+1;
            }else{
                if(type==3&&!l25_date(w[k]))return 1;
                l25_tmp.row[i][j]=w[k++];
            }
        }
        if(k!=n)return 1;
        l25_tmp.rows++;
        for(int j=0;j<4;j++)if(l25_tmp.fn[j].event==1)todo|=1<<j;
    }else if(op==7&&n==1){
        int j=l25_find(&l25_tmp,w[0]);
        if(!w[0]||j<0)return 2;
        todo=1<<j;
    }else return 1;
    int rc=l25_run(&l25_tmp,todo,1);
    return rc?rc:l25_publish(&l25_tmp);
}
static int live_request(const int *in,int count,int *out){
    if(!l25_init){
        l25_init=1;
        int rc=live_load(&l25_current,sizeof(l25_current),0);
        if(rc||!l25_valid(&l25_current)){
            memset(&l25_current,0,sizeof(l25_current));
            l25_current.format=L25_FORMAT;
            l25_fault=rc!=1;
        }else l25_undo=l25_current.rev>0;
        memset(l25_clock,0,sizeof l25_clock);
        memset(l25_count,0,sizeof l25_count);
        memset(l25_error,0,sizeof l25_error);
    }
    if(count==3&&in[0]==9){live25_diag(out);return 13;}
    out[0]=l25_cmd(in,count);
    return 1+live_view(out+1);
}
static void live_tick(void){
    if(!l25_init||l25_fault||l25_tx)return;
    int todo=0;
    for(int j=0;j<4;j++){
        struct l25_fn *f=&l25_current.fn[j];
        if(f->event!=2)continue;
        int wait=0;
        if(!l25_month)for(int i=0;i<f->steps;i++)if(f->tape[i][0]==6)wait=1;
        if(wait||++l25_clock[j]<f->period)continue;
        l25_clock[j]=0;todo|=1<<j;
    }
    if(!todo)return;
    l25_tmp=l25_current;
    int rc=l25_run(&l25_tmp,todo,1);
    if(!rc&&memcmp(l25_tmp.fn,l25_current.fn,sizeof l25_tmp.fn))rc=l25_publish(&l25_tmp);
    for(int j=0;j<4;j++)if(todo&(1<<j)){
        l25_error[j]=rc;
        if(l25_count[j]<2147483647)l25_count[j]++;
    }
}
