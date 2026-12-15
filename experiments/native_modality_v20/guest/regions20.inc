/* G20 vector to explicit typed graph. Row emission never assigns physical registers.
   lower19 remains responsible for allocation, edge binding and verification. */
enum { SPACE20=21600, LIMIT20=512, CHOICES20=29 };
static const int arity20[8]={3,4,5,5,3,3,4,2};
static void decode20(int key,int *v){
    for(int k=7;k>=0;k--){
        v[k]=key%arity20[k];
        key/=arity20[k];
    }
}
static void emit20(struct graph19 *g,int op,int a,int b,int c){
    if(g->n>=N19){g->n=N19+1;return;}
    int *row=g->rows[g->n++];
    row[0]=op;row[1]=a;row[2]=b;row[3]=c;
}
static void block20(struct graph19 *g,int label,int n,int ref){
    emit20(g,23,label,0,0);
    for(int k=0;k<n;k++)emit20(g,24,k,k==0&&ref,0);
}
static void args20(struct graph19 *g,int side,int n,const int *binding){
    for(int k=0;k<n;k++)emit20(g,25,side,binding[k],0);
}
static void finish20(struct graph19 *g,int value,int save){
    if(save)emit20(g,4,value,0,0);
    emit20(g,13,value,0,0);
}
static int build20(struct graph19 *g,const int *v){
    for(int k=0;k<8;k++)if((unsigned)v[k]>=(unsigned)arity20[k])return 1;
    int seed=v[0],stop=v[1],gate=v[2],term=v[3],join=v[4],carry=v[5],post=v[6],save=v[7];
    int helper=post==2||(term==3&&(post==3||(!post&&!gate)));
    int n=carry?4:3;
    const int live[]={0,1,2,3},init[]={0,1,2,1},skip[]={0,8,2,3},next[]={0,5,9,10};
    const int operands[]={6,4,1,8,8};
    memset(g,0,sizeof(*g));
    emit20(g,22,0,1,0);
    block20(g,0,1,1);
    emit20(g,5,1,0,0);
    emit20(g,seed==1?3:5,2,seed==2,0);
    args20(g,0,n,init);
    emit20(g,14,1,0,0);
    block20(g,1,n,1);
    emit20(g,2,4,0,0);
    emit20(g,9,5,1,4);
    args20(g,0,n-2,live+2);
    args20(g,1,n,live);
    emit20(g,15,5,5,stop?2:gate?3:4);
    if(stop){
        block20(g,2,n,1);
        emit20(g,18,4,0,1);
        emit20(g,stop==3?3:5,5,0,0);
        emit20(g,stop==2?9:10,6,4,5);
        args20(g,0,n,live);
        args20(g,1,n-2,live+2);
        emit20(g,15,6,gate?3:4,5);
    }
    if(gate){
        block20(g,3,n,1);
        emit20(g,18,4,0,1);
        emit20(g,gate==3?3:5,5,0,0);
        if(gate==1)emit20(g,9,6,5,4);
        else emit20(g,gate==2?9:10,6,4,5);
        emit20(g,5,7,1,0);
        emit20(g,6,8,1,7);
        args20(g,0,n,gate==4?live:skip);
        args20(g,1,n,gate==4?skip:live);
        emit20(g,15,6,gate==4?4:1,gate==4?1:4);
    }
    block20(g,4,n,1);
    emit20(g,5,4,1,0);
    emit20(g,6,5,1,4);
    if(!term||term>=3)emit20(g,18,6,0,1);
    if(term==3)emit20(g,helper?12:8,8,helper?1:6,6);
    if(term==4){emit20(g,3,7,0,0);emit20(g,7,8,6,7);}
    emit20(g,6+join,9,2,operands[term]);
    if(carry)emit20(g,6,10,3,carry==1?9:4);
    args20(g,0,n,next);
    emit20(g,14,1,0,0);
    block20(g,5,n-2,0);
    if(carry)emit20(g,6,2,0,1);
    int r=carry?2:0;
    if(post==2){
        emit20(g,12,3,1,r);
        finish20(g,3,save);
    }else if(post){
        emit20(g,post==1?5:3,3,0,0);
        emit20(g,9,4,r,3);
        emit20(g,25,0,r,0);
        emit20(g,25,1,post==1?r:3,0);
        emit20(g,15,4,6,post==1?7:6);
        block20(g,6,1,0);
        finish20(g,0,save);
        if(post==1){
            block20(g,7,1,0);
            emit20(g,5,1,0,0);
            emit20(g,7,2,1,0);
            finish20(g,2,save);
        }
    }else finish20(g,r,save);
    if(helper){
        emit20(g,22,1,0,0);
        block20(g,0,1,0);
        emit20(g,8,1,0,0);
        emit20(g,13,1,0,0);
    }
    return g->n>N19;
}
