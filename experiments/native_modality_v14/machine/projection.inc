/* Column selection belongs to the operator. Values projected into X and Y
   stay exact i32, including fixed hundredths. A pad has at most one owner. */
_Static_assert(NB_VALUES>=T14_ROWS,"projection storage");
int v14_table_status(int rc){
    return rc==3?QUOTA:rc;
}
static void fill(struct data *d,const struct t14_table *t){
    d->paired=1;d->n=t->count;d->revision++;d->source_rev=t->version;
    for(int i=0;i<d->n;i++){
        d->v[i]=t->rows[i].field[d->xcol];
        d->ys[i]=t->rows[i].field[d->ycol];
    }
    for(int i=d->n;i<NB_VALUES;i++)d->v[i]=d->ys[i]=0;
}
static int can_change(int id,const int *types){
    if((unsigned)id>=T14_TABLES)return HANDLE;
    for(int i=0;i<NB_PADS;i++)if(pads[i].source==id+1){
        if(pads[i].revision==2147483647)return QUOTA;
        const struct t14_table *t=t14_get(id);
        if(!t||(types&&memcmp(types,t->types,sizeof(t->types))))return STALE;
    }
    return OK;
}
static int describe(int id){
    const struct t14_table *t=t14_get(id);
    if(!t||!t->version)return HANDLE;
    int a[]={id,t->version,t->count,t->types[0],t->types[1],t->types[2]};
    vals("TABLE",a,6);
    return OK;
}
int v14_export(int id){
    int rc=describe(id);if(rc)return rc;
    const struct t14_table *t=t14_get(id);
    for(int j=0;j<t->count;j++)vals("ENTRY",t->rows[j].field,3);
    return OK;
}
static int refresh(int id,int rc){
    if(rc)return v14_table_status(rc);
    const struct t14_table *t=t14_get(id);
    if(!t)return HANDLE;
    describe(id);
    /* Publish all linked pads before delivering the first change event. */
    for(int i=0;i<NB_PADS;i++)if(pads[i].source==id+1)fill(pads+i,t);
    for(int i=0;i<NB_PADS;i++)if(pads[i].source==id+1)notify(i);
    return OK;
}
int v14_create(int id,const int types[3]){
    if((unsigned)id>=T14_TABLES)return HANDLE;
    const struct t14_table *old=t14_get(id);
    if(old&&old->version)return STALE;
    return refresh(id,t14_create(id,types));
}
int v14_import(int id,int rev,const int types[3],int count){
    int rc=can_change(id,types);
    if(rc)return rc;
    const struct t14_table *old=t14_get(id);
    if(old&&old->version&&memcmp(old->types,types,sizeof(old->types)))return TYPE;
    return v14_table_status(t14_begin(id,rev,types,count));
}
int v14_commit(int id){
    int rc=can_change(id,0);
    return rc?rc:refresh(id,t14_commit(id));
}
int v14_append(int id,const int row[3]){
    int rc=can_change(id,0);
    return rc?rc:refresh(id,t14_append(id,row));
}
int v14_project(int table,int pad,int x,int y){
    if((unsigned)table>=T14_TABLES||(unsigned)pad>=NB_PADS||(unsigned)x>=3||(unsigned)y>=3)return HANDLE;
    const struct t14_table *t=t14_get(table);
    if(!t||!t->version)return HANDLE;
    struct data *d=pads+pad;
    if(d->revision)return STALE;
    d->source=table+1;d->xcol=x;d->ycol=y;
    fill(d,t);
    int meta[]={table,pad,x,y,t->types[x],t->types[y]};
    vals("PROJECT",meta,6);
    return v12_get(pad);
}
