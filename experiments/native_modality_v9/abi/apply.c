#include "v9.h"
static int compatible(int field,int kind){
    if(field==V9_PREFERRED)return kind==V9_CLASS;
    if(field==V9_EVENT)return kind==V9_EVENTREF;
    if(field==V9_BATCH||field==V9_DEADLINE)return kind==V9_MS;
    return kind==V9_INT||kind==V9_MIB;
}
int v9_apply(const struct v9_state *s,const struct v9_action *a,struct v9_state *next){
    if(!s||!a||!next)return V9_MALFORMED;
    *next=*s;
    if(a->revision!=s->revision)return V9_STALE;
    if(a->n<1||a->n>V9_MAX_ROWS||a->count<0||a->count>V9_MAX_OBJECTS)return V9_MALFORMED;
    struct v9_state tmp=*s;
    int used=0;
    for(int i=0;i<a->n;i++){
        struct v9_row row=a->rows[i];
        if(row.op==V9_INSPECT||row.op==V9_REJECT){
            if(a->n!=1)return V9_MALFORMED;
            return row.op==V9_INSPECT?V9_OK:V9_DECLINED;
        }
        if(row.field<0||row.field>4||row.arg<0||row.arg>=a->count)return V9_HANDLE;
        int bit=1<<row.field;
        if(used&bit)return V9_MALFORMED;
        used|=bit;
        if((row.field==V9_EVENT)!=(row.op==V9_BIND))return V9_TYPE;
        int kind=a->objects[row.arg][0];
        long long val=a->objects[row.arg][1];
        if(kind==V9_FIELD){
            if(val<0||val>4||!(s->active&(1<<(int)val)))return V9_HANDLE;
            if(val!=row.field && !((val==1||val==2)&&(row.field==1||row.field==2)))return V9_TYPE;
            val=s->value[val];
        }else if(!compatible(row.field,kind))return V9_TYPE;
        if(row.op==V9_ADD||row.op==V9_SUB){
            if(row.field==V9_PREFERRED||row.field==V9_EVENT)return V9_TYPE;
            if(!(s->active&bit))return V9_HANDLE;
            val=(long long)s->value[row.field]+(row.op==V9_ADD?val:-val);
        }else if(row.op!=V9_SET && row.op!=V9_BIND)return V9_MALFORMED;
        if((row.field==0 && (val<1||val>3)) || (row.field==4 && (val<1||val>7)))return V9_HANDLE;
        if((row.field==1||row.field==2) && (val<0||val>60000))return V9_QUOTA;
        if(row.field==3 && (val< -65535||val>65535))return V9_QUOTA;
        tmp.value[row.field]=(int)val;tmp.active|=bit;
    }
    if(s->revision<0 || s->revision==2147483647)return V9_QUOTA;
    tmp.revision++;
    *next=tmp;
    return V9_OK;
}
