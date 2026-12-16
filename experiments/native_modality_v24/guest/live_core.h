/* Live ABI 1. Input is untrusted. Only the marked virtual disk can commit. */
enum { L24_COL=6, L24_ROWS=32, L24_LIMIT=40, L24_FORMAT=0x52323401 };
struct l24_field { int id,type; unsigned char name[16]; };
struct l24_data {
    int format,rev,cols,rows,has,result,red,size,position,event,period,mode,seed,cmp,threshold,steps;
    unsigned char title[24];
    struct l24_field col[L24_COL];
    int row[L24_ROWS][L24_COL];
    unsigned char text[L24_ROWS][L24_COL][16];
    int tape[L24_LIMIT][2];
};
static struct l24_data l24_current,l24_work,l24_tmp;
static int l24_init,l24_tx,l24_sel,l24_month,l24_clock,l24_count,l24_undo,l24_fault,l24_last,l24_seq,l24_open;
_Static_assert(sizeof(struct l24_data)<=32768,"Live snapshot too large");

static int l24_index(const struct l24_data *s,int id){
    for(int i=0;i<s->cols;i++)if(s->col[i].id==id)return i;
    return -1;
}
static int l24_emit(struct r16_program *p,int op,int a,int b,int c){
    if(p->n>=96)return 1;
    int *w=p->rows[p->n++];
    w[0]=op;w[1]=a;w[2]=b;w[3]=c;
    return 0;
}
/* R0 input reference, R1..10 stack, R11..14 temporaries, R15 zero. */
static int l24_compile(const struct l24_data *s,struct r16_program *p,int complete){
    int d=0;
    p->n=0;
    if((unsigned)s->steps>L24_LIMIT)return 1;
#define L24_EMIT(op,a,b,c) do{if(l24_emit(p,(op),(a),(b),(c)))return 1;}while(0)
    for(int i=0;i<s->steps;i++){
        int op=s->tape[i][0],v=s->tape[i][1];
        if(op<1||op>22||(op>2&&v))return 1;
        if(op<=6||op==21){
            if(d==10||(op==21&&!d))return 1;
            d++;
            if(op==2)L24_EMIT(5,d,v,0);
            else if(op==3)L24_EMIT(3,d,0,0);
            else if(op==21)L24_EMIT(11,d,d-1,0);
            else {
                int k=op==1?l24_index(s,v):op+2;
                if(k<0||(op==1&&s->col[k].type==2))return 1;
                L24_EMIT(5,11,k,0);
                L24_EMIT(18,d,0,11);
            }
        }else if(op==22){
            if(d!=1||i!=s->steps-1)return 1;
            L24_EMIT(13,1,0,0);
            return r16_validate(p);
        }else if(op==17||op==19||op==20){
            if(!d)return 1;
            if(op==17)L24_EMIT(10,d,d,15);
            else{
                if(op==19){
                    L24_EMIT(9,11,d,15);
                    L24_EMIT(15,11,p->n+2,0);
                }
                L24_EMIT(7,d,15,d);
            }
        }else if(op==18){
            if(d<3)return 1;
            /* if condition is zero, copy false operand */
            L24_EMIT(15,d-2,p->n+3,0);
            L24_EMIT(11,d-2,d-1,0);
            L24_EMIT(14,p->n+2,0,0);
            L24_EMIT(11,d-2,d,0);
            d-=2;
        }else{
            if(d<2)return 1;
            static const int codes[]={6,7,8,20,21,9,10,9};
            if(op<=14){
                L24_EMIT(codes[op-7],d-1,op==14?d:d-1,op==14?d-1:d);
            }else{
                L24_EMIT(10,11,d-1,15);
                L24_EMIT(10,12,d,15);
                L24_EMIT(op==15?6:8,11,11,12);
                L24_EMIT(10,d-1,11,15);
            }
            d--;
        }
    }
#undef L24_EMIT
    return complete?1:0;
}
static int l24_color(struct l24_data *s){
    int v=s->result,t=s->threshold;
    return s->has&&(s->cmp==12?v<t:s->cmp==13?v==t:s->cmp==14?v>t:0);
}
static int l24_eval(struct l24_data *s){
    struct r16_program p;
    if(l24_compile(s,&p,1))return 1;
    int value=s->seed;
    for(int i=s->mode?0:(s->rows?s->rows-1:0);i<(s->mode?s->rows:(s->rows?s->rows:1));i++){
        int a[9]={0},used=0,st=value;
        if(s->rows)for(int j=0;j<s->cols;j++)a[j]=s->row[i][j];
        a[6]=s->rows;a[7]=i;a[8]=l24_month;
        int rc=r16_run(&p,a,9,&st,128,&value,&used);
        if(rc)return rc;
    }
    s->has=1;s->result=value;s->red=l24_color(s);
    return 0;
}
static int l24_plain(const unsigned char *p,int n){
    int done=0;
    for(int i=0;i<n;i++){
        if(!p[i])done=1;
        else if(done||p[i]<32||p[i]>126)return 0;
    }
    return 1;
}
static int l24_string(unsigned char *dst,int n,const int *p){
    for(int i=0;i<n;i++){
        if((unsigned)p[i]>126)return 1;
        dst[i]=(unsigned char)p[i];
    }
    return !l24_plain(dst,n);
}
static int l24_date(int x){
    int m=x/100%100,d=x%100,y=x/10000;
    static const int days[]={0,31,28,31,30,31,30,31,31,30,31,30,31};
    return y>=1&&y<=9999&&m>=1&&m<=12&&d>=1&&d<=days[m]+(m==2&&y%4==0&&(y%100!=0||y%400==0));
}
static int l24_valid(struct l24_data *s){
    if(s->format!=L24_FORMAT||s->rev<0||(unsigned)s->cols>6||(unsigned)s->rows>32||
       (s->rows&&!s->cols)||(unsigned)s->has>1||(unsigned)s->mode>1||
       (unsigned)s->event>2||s->period<1||s->period>86400||(unsigned)s->position>2||
       (s->size!=1&&s->size!=2)||!l24_plain(s->title,24)||
       (s->cmp&&(s->cmp<12||s->cmp>14))||s->red!=l24_color(s))return 0;
    for(int j=0;j<s->cols;j++){
        struct l24_field *f=&s->col[j];
        if(f->id<100||l24_index(s,f->id)!=j||f->type<1||f->type>3||
           !f->name[0]||!l24_plain(f->name,16))return 0;
        for(int i=0;i<s->rows;i++){
            if(f->type==2&&(!l24_plain(s->text[i][j],16)||s->row[i][j]!=i*6+j+1))return 0;
            if(f->type==3&&!l24_date(s->row[i][j]))return 0;
        }
    }
    if(!s->steps)return !s->has&&!s->event;
    struct r16_program p;
    return s->has&&!l24_compile(s,&p,1);
}
static int l24_publish(struct l24_data *s){
    if(l24_current.rev==2147483647)return 2;
    if(!l24_valid(s))return 1;
    int was=s->rev;
    s->rev=l24_current.rev+1;
    if(live_save(s,sizeof(*s))){s->rev=was;return 10;}
    l24_current=*s;l24_tx=0;l24_sel&=(1<<s->cols)-1;
    l24_undo=1;l24_clock=0;
    return 0;
}
static int l24_apply(struct l24_data *s,int op,const int *args,int n){
    struct r16_program p;
    switch(op){
    case 10:
        return n!=24||l24_string(s->title,24,args);
    case 11:{
        if(n!=18||s->cols==6||args[0]<100||l24_index(s,args[0])>=0||
           args[1]<1||args[1]>3||!args[2]||(s->rows&&args[1]==3))return 1;
        struct l24_field *f=&s->col[s->cols];
        if(l24_string(f->name,16,args+2))return 1;
        f->id=args[0];f->type=args[1];
        for(int i=0;i<s->rows;i++)s->row[i][s->cols]=args[1]==2?i*6+s->cols+1:0;
        s->cols++;
        break;
    }
    case 12:
        if(n!=2||(unsigned)args[0]>1)return 1;
        s->mode=args[0];s->seed=args[1];s->steps=s->has=s->result=s->red=0;
        memset(s->tape,0,sizeof(s->tape));
        break;
    case 13:
        if(n!=2||s->steps==40)return 1;
        s->tape[s->steps][0]=args[0];s->tape[s->steps++][1]=args[1];
        if(l24_compile(s,&p,0))return 1;
        if(args[0]==22)return l24_eval(s);
        break;
    case 14:
        if(n!=2)return 1;
        if(args[0]==1&&(args[1]==1||args[1]==2))s->size=args[1];
        else if(args[0]==2&&(unsigned)args[1]<3)s->position=args[1];
        else return 1;
        break;
    case 15:
        if(n!=2||(unsigned)args[0]>2||args[1]<1||args[1]>86400)return 1;
        s->event=args[0];s->period=args[1];
        break;
    case 16:{
        if(n!=17||!args[1])return 1;
        int j=l24_index(s,args[0]);
        return j<0||l24_string(s->col[j].name,16,args+1);
    }
    case 17:
        if(n||!s->steps)return 1;
        s->steps=s->event=s->has=s->result=s->red=s->cmp=0;
        memset(s->tape,0,sizeof(s->tape));
        break;
    case 18:
        if(n!=2||(args[0]&& (args[0]<12||args[0]>14)))return 1;
        s->cmp=args[0];s->threshold=args[1];s->red=l24_color(s);
        break;
    default:return 1;
    }
    return 0;
}
static int live_view(int *out){
    struct l24_data *s=l24_tx?&l24_work:&l24_current;
    int fields[]={s->rev,l24_tx,s->cols,s->rows,l24_sel,s->has,s->result,s->red,
                  s->size,s->position,s->event,s->steps};
    int k=0;
    for(int i=0;i<12;i++)out[k++]=fields[i];
    for(int i=0;i<24;i++)out[k++]=s->title[i];
    for(int j=0;j<s->cols;j++){
        out[k++]=s->col[j].id;out[k++]=s->col[j].type;
        for(int t=0;t<16;t++)out[k++]=s->col[j].name[t];
    }
    for(int i=0;i<s->rows;i++)for(int j=0;j<s->cols;j++)out[k++]=s->row[i][j];
    int extra[]={s->mode,s->seed,s->cmp,s->threshold,l24_month,l24_count,s->period,l24_undo,l24_last};
    for(int i=0;i<9;i++)out[k++]=extra[i];
    for(int i=0;i<s->steps;i++){out[k++]=s->tape[i][0];out[k++]=s->tape[i][1];}
    for(int i=0;i<s->rows;i++)for(int j=0;j<s->cols;j++)if(s->col[j].type==2)
        for(int t=0;t<16;t++)out[k++]=s->text[i][j][t];
    return k;
}
static int l24_cmd(const int *w,int n){
    if(n<3||l24_fault)return 10;
    int op=w[0],rev=w[1],tx=w[2];
    w+=3;n-=3;
    if(!op)return n?1:0;
    if(rev!=l24_current.rev)return 2;
    if(op==1){
        if(tx<=0||l24_tx||n)return 2;
        l24_work=l24_current;l24_tx=tx;l24_seq=l24_open=0;
        return 0;
    }
    if(tx!=l24_tx)return 2;
    if(tx){
        if(op==3&&!n){l24_tx=0;return 0;}
        if(op==2&&!n)return (l24_open||!l24_seq)?1:l24_publish(&l24_work);
        if(op<0||op/256!=l24_seq||l24_seq>=96)return 2;
        if((op%256==13)!=l24_open)return 1;
        l24_tmp=l24_work;
        int rc=l24_apply(&l24_tmp,op%256,w,n);
        if(!rc){
            if(op%256==12)l24_open=1;
            if(op%256==13&&w[0]==22)l24_open=0;
            l24_work=l24_tmp;l24_seq++;
        }
        return rc;
    }
    if(op==4&&!n){
        if(!l24_undo)return 2;
        if(l24_current.rev==1){
            memset(&l24_tmp,0,sizeof(l24_tmp));
            l24_tmp.format=L24_FORMAT;l24_tmp.size=l24_tmp.period=1;
        }else if(live_load(&l24_tmp,sizeof(l24_tmp),1)||!l24_valid(&l24_tmp))return 2;
        return l24_publish(&l24_tmp);
    }
    if(op==5){
        int bits=0;
        for(int i=0;i<n;i++){
            int j=l24_index(&l24_current,w[i]);
            if(j<0)return 2;
            bits|=1<<j;
        }
        l24_sel=bits;
        return 0;
    }
    if(op==8&&n==1&&w[0]>=101&&w[0]<=999912&&w[0]%100>=1&&w[0]%100<=12){
        l24_month=w[0];return 0;
    }
    l24_tmp=l24_current;
    if(op==6){
        int i=l24_tmp.rows,k=0;
        if(i==32||!l24_tmp.cols)return 4;
        for(int j=0;j<l24_tmp.cols;j++){
            int type=l24_tmp.col[j].type;
            if(k>=n)return 1;
            if(type==2){
                if(k+16>n||l24_string(l24_tmp.text[i][j],16,w+k))return 1;
                k+=16;l24_tmp.row[i][j]=i*6+j+1;
            }else{
                if(type==3&&!l24_date(w[k]))return 1;
                l24_tmp.row[i][j]=w[k++];
            }
        }
        if(k!=n)return 1;
        l24_tmp.rows++;
        if(l24_tmp.event==1){
            int rc=l24_eval(&l24_tmp);
            if(rc)return rc;
        }
    }else if(op==7&&!n){
        int rc=l24_eval(&l24_tmp);if(rc)return rc;
    }else return 1;
    return l24_publish(&l24_tmp);
}
static int live_request(const int *in,int count,int *out){
    if(!l24_init){
        l24_init=1;
        int rc=live_load(&l24_current,sizeof(l24_current),0);
        if(rc||!l24_valid(&l24_current)){
            memset(&l24_current,0,sizeof(l24_current));
            l24_current.format=L24_FORMAT;l24_current.period=l24_current.size=1;
            l24_fault=rc!=1;
        }else l24_undo=l24_current.rev>0;
    }
    out[0]=l24_cmd(in,count);
    return 1+live_view(out+1);
}
static void live_tick(void){
    if(!l24_init||l24_fault||l24_tx||l24_current.event!=2)return;
    if(!l24_month)for(int i=0;i<l24_current.steps;i++)
        if(l24_current.tape[i][0]==6)return;
    if(++l24_clock<l24_current.period)return;
    l24_clock=0;
    l24_tmp=l24_current;
    l24_last=l24_eval(&l24_tmp);
    if(!l24_last&&l24_tmp.result!=l24_current.result)l24_last=l24_publish(&l24_tmp);
    if(l24_count<2147483647)l24_count++;
}
