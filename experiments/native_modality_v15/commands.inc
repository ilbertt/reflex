/* Operator controls. Negative return delegates unchanged to the v14 terminal. */
static int edit15(int index,const int row[3]){
    const struct t14_table *t=t14_get(0);
    if(!t||(unsigned)index>=(unsigned)t->count)return HANDLE;
    int rc=v14_import(0,t->version,t->types,t->count);
    if(rc)return rc; /* Do not abort another outstanding import. */
    for(int i=0;i<t->count&&!rc;i++)
        rc=v14_table_status(t14_push(0,i==index?row:t->rows[i].field));
    if(!rc)rc=v14_commit(0);
    if(rc)t14_abort(0);
    return rc;
}
static int desk_command(char *s){
    const char *p;
    int v[5],bytes=0,pinned=0;
    skip_frame=after(s,"/block ")!=0;
    if(equal(s,"/reset")){
        memset(&shelf,0,sizeof(shelf));cancel15();
        forwards15=tries15=replies15=reused15=0;
        dirty[0]=dirty[1]=1;ui.first=0;mode15=4;
        return -1;
    }
    if(equal(s,"/cancel")){cancel15();return -1;}
    if(equal(s,"/restore")){dirty[0]=dirty[1]=1;return -1;}
    if(equal(s,"/stats")||equal(s,"/confirm")||equal(s,"/rollback")||equal(s,"/revoke")){
        for(int i=0;i<4;i++){
            const struct report15 *r=i<2?shelf.now+i:shelf.prior+i-2;
            if(!r->level)continue;
            bytes+=sizeof(*r);
            if(r->ref[0]==slot||r->ref[1]==slot)pinned=1;
        }
        if(!equal(s,"/stats"))return pinned?STALE:-1;
        for(int i=0;i<3;i++)if(v11_allowed(i))bytes+=sizeof(struct v10_program);
        int stats[]={forwards15,tries15,replies15,reused15,bytes};
        vals("STATS15",stats,5);value64("PAINT15",paint_cycles);
        return OK;
    }
    if((p=after(s,"/mode "))){
        if(!numbers(&p,v,1)||*p||v[0]<1||v[0]>7)return MALFORMED;
        mode15=v[0];cancel15();forwards15=tries15=replies15=reused15=0;
        return OK;
    }
    if((p=after(s,"/report "))){
        if(!numbers(&p,v,1)||*p||(unsigned)v[0]>1)return MALFORMED;
        shelf.active=v[0];cancel15();return OK;
    }
    if((p=after(s,"/page "))){
        if(!numbers(&p,v,1)||*p||(unsigned)v[0]>=T14_ROWS)return MALFORMED;
        ui.first=v[0];return OK;
    }
    if((p=after(s,"/edit "))){
        if(!numbers(&p,v,4)||*p)return MALFORMED;
        return edit15(v[0],v+1);
    }
    if((p=after(s,"/plan ")))return plan15(p,0);
    if((p=after(s,"/oracle "))){
        if(mode15!=5||!numbers(&p,v,5)||*p)return MALFORMED;
        return plan15("Diagnostic",v);
    }
    if((p=after(s,"/reply "))){
        if(!numbers(&p,v,1)||*p)return MALFORMED;
        return reply15(v[0]);
    }
    if(equal(s,"/keep")||equal(s,"/undo")){
        int rc=install15(equal(s,"/undo"));
        if(!rc)dirty[shelf.active]=1;
        return rc;
    }
    if(equal(s,"/refresh")){dirty[shelf.active]=1;return OK;}
    if(equal(s,"/catalog")){catalog15(1);return OK;}
    if((p=after(s,"/score "))){
        if(!numbers(&p,v,4)||*p)return MALFORMED;
        int result=0;
        int rc=step15(&shelf.now[shelf.active],v,v[3],&result);
        int out[]={rc,rc?0:result};vals("OUT15",out,2);
        return rc;
    }
    if(equal(s,"/help15")){
        say("/table 0 1 1 1 creates a signed table. /row 0 X Y KEY appends. /edit INDEX X Y KEY replaces.\n");
        say("/report 0 or /report 1 selects a panel. /plan REQUEST proposes a report. /catalog lists objects.\n");
        say("ASK15 X Y KEY ACC asks for the next total. /reply NUMBER then /keep after OFFER, or /cancel.\n");
        say("/undo swaps versions. /refresh recalculates. /page INDEX scrolls. /stats shows costs.\n");
        return OK;
    }
    return -1;
}
