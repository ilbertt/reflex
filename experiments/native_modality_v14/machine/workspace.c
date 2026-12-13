/* Reuse the finite compiler and CPL3 trial implementation. Revocation advances the
   physical revision, drops the executable and preserves the last committed result. */
#include "../../native_modality_v10/machine/workspace.c"
int v11_deactivate(int slot) {
    if((unsigned)slot>=V10_SLOTS)return HANDLE;
    struct object *old=&objects[slot];
    if(old->revision==2147483647)return QUOTA;
    int last=old->last,revision=old->revision+1;
    if(active_slot==slot){v10_drop_code();active_slot=-1;}
    memset(old,0,sizeof(*old));old->last=last;old->revision=revision;
    return OK;
}
int v11_last(int slot){return (unsigned)slot<V10_SLOTS?objects[slot].last:0;}

/* Recovery accepts numerical programs only. Recompile every live object after
   its callees, then replay labels before the dispatcher resumes. */
int v14_rebuild(int slot,int revision,int last,const struct v10_program *p){
    if(revision<=0||revision>=2147483647)return MALFORMED;
    if(p){
        int rc=v10_install(slot,0,p);
        if(rc)return rc;
    }
    objects[slot].revision=revision;
    objects[slot].last=last;
    return OK;
}

/* A deadline may expire between verifying a candidate and publishing its native
   page. Keep the prior object and restore the active mapping if it does. */
extern int v13_commit_guard(void);
int v13_install(int slot,int expected,const struct v10_program *p){
    int rc=prepare(slot,expected,p);
    if(rc)return rc;
    rc=seal_code(staged.image,staged.size);
    if(rc)return rc;
    if(v13_commit_guard()){
        if(active_slot<0 || seal_code(objects[active_slot].image,objects[active_slot].size)){
            v10_drop_code();active_slot=-1;
        }
        return QUOTA;
    }
    objects[slot]=staged;active_slot=slot;
    return OK;
}
