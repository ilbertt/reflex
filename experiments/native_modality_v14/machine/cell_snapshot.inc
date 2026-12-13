/* Run dependents in the single dispatcher's private transaction. Do not
   publish a new pin or advance subscriptions until every check succeeds. */
static struct cell checked[NB_CELLS];
int v14_recheck_cells(void){
    memcpy(checked,cells,sizeof(cells));
    for(int i=0;i<NB_CELLS;i++){
        struct cell *c=checked+i;
        if(c->level!=CELL_CONFIRMED||!needs_check(c))continue;
        int rc=c->revision==2147483647?QUOTA:recheck(c);
        int row[]={i,rc,c->revision,c->last_failure_status,c->last_failure_value,c->confirmed.status,c->confirmed.value};
        vals("CELL_RECHECK",row,7);
        if(rc)return rc;
        c->revision++;
    }
    return OK;
}
void v14_publish_cells(void){
    for(int i=0;i<NB_CELLS;i++)if(subscriptions[i]&&subscriptions[i]==cells[i].revision)
        subscriptions[i]=checked[i].revision;
    memcpy(cells,checked,sizeof(cells));
}
int v14_uses_op(int slot){
    for(int i=0;i<NB_CELLS;i++)if(cells[i].level==CELL_CONFIRMED&&
        (cells[i].plan.op==slot||cells[i].plan.gate==slot))return 1;
    return 0;
}
void v14_pack(struct notebook *out){
    memcpy(out->pads,pads,sizeof(pads));memcpy(out->cells,cells,sizeof(cells));
    memcpy(out->previous,previous,sizeof(previous));memcpy(out->subscriptions,subscriptions,sizeof(subscriptions));
    memcpy(out->bad,bad,sizeof(bad));
    for(int i=0;i<T14_TABLES;i++){
        const struct t14_table *t=t14_get(i);
        if(t&&t->version)out->tables[i]=*t;
        else memset(out->tables+i,0,sizeof(*t));
    }
}
static int data_valid(const struct data *d){
    return d->revision>=0&&(unsigned)d->n<=NB_VALUES&&(unsigned)d->paired<2&&
        (unsigned)d->source<=T14_TABLES&&(!d->source||
        (d->paired&&d->revision&&d->source_rev>0&&(unsigned)d->xcol<3&&(unsigned)d->ycol<3));
}
static int cell_valid(const struct cell *c){
    static const struct cell empty;
    if(c->level==CELL_EMPTY)return !memcmp(c,&empty,sizeof(empty));
    const struct recipe p=c->plan;
    return (c->level==CELL_CONFIRMED||c->level==CELL_INVALID)&&c->revision>0&&
        (unsigned)p.pad<NB_PADS&&(unsigned)p.op<V10_SLOTS&&(unsigned)p.carry<=1&&
        (p.gate==-1||(unsigned)p.gate<V10_SLOTS)&&data_valid(&c->confirmed.inputs)&&
        c->confirmed.inputs.revision>0&&(!c->confirmed.status||c->confirmed.status==V10_OVERFLOW);
}
int v14_unpack(const struct notebook *in){
    for(int i=0;i<NB_PADS;i++){
        const struct data *d=in->pads+i;
        static const struct data empty;
        if(!data_valid(d)||(!d->revision&&memcmp(d,&empty,sizeof(empty))))return MALFORMED;
        if(d->source){
            const struct t14_table *t=in->tables+d->source-1;
            if(d->source_rev!=t->version||d->n!=t->count)return STALE;
            for(int j=0;j<d->n;j++)if(d->v[j]!=t->rows[j].field[d->xcol]||
                                        d->ys[j]!=t->rows[j].field[d->ycol])return STALE;
        }
    }
    for(int i=0;i<NB_CELLS;i++){
        if(!cell_valid(in->cells+i)||!cell_valid(in->previous+i)||in->subscriptions[i]<0||
           in->subscriptions[i]>in->cells[i].revision)return MALFORMED;
    }
    /* Restore validates confirmed historical inputs, even when today's rows
       differ. Older recipes are checked again before an explicit undo. */
    static struct data saved_pads[NB_PADS];
    memcpy(saved_pads,pads,sizeof(pads));memcpy(pads,in->pads,sizeof(pads));
    int rc=OK;
    for(int i=0;i<NB_CELLS;i++){
        struct cell tmp=in->cells[i];
        if(tmp.level!=CELL_CONFIRMED)continue;
        const struct data *d=pads+tmp.plan.pad;
        if(needs_check(&tmp)||tmp.confirmed.inputs.revision>d->revision||
           tmp.confirmed.inputs.source!=d->source||
           (tmp.plan.gate==-1&&tmp.gate_pin)||recheck(&tmp)){rc=STALE;break;}
    }
    if(!rc)rc=v14_table_status(t14_restore(in->tables));
    if(rc){memcpy(pads,saved_pads,sizeof(pads));return rc;}
    memcpy(cells,in->cells,sizeof(cells));memcpy(previous,in->previous,sizeof(previous));
    memcpy(subscriptions,in->subscriptions,sizeof(subscriptions));memcpy(bad,in->bad,sizeof(bad));
    memset(pending,0,sizeof(pending));
    return OK;
}
