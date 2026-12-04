/* The v9 boot environment owns every mapping. These v10 checks additionally
   identify the populated compact and workspace weight and state regions. */
#include "../../native_modality_v9/guest/platform.c"
extern const u8 lm_weights[] __attribute__((weak));
extern const u8 v8_weights[] __attribute__((weak));
extern const u8 v10_compact_head[] __attribute__((weak));
extern const void *v10_object_page(void);

void v10_drop_code(void) {
    code_perm(PRESENT|WRITE|NX);
    memset(code_page,0,PAGE);
    set_page(code_page,(uptr)code_page|PRESENT|NX);
    generated_bytes=0;
}

void v10_pages(void) {
    int rwx=0,private_pages=0,user_pages=0,params_ok=1,scratch_ok=1;
    for(uptr p=(uptr)text_start;p<(uptr)image_end;p+=PAGE) {
        const int flags=perms((void *)p);
        if(flags&4)user_pages++;else private_pages++;
        if((flags&11)==3)rwx++;
        if(p>=(uptr)weights_start&&p<(uptr)weights_end&&flags!=9)params_ok=0;
        if(p>=(uptr)scratch_start&&p<(uptr)scratch_end&&flags!=11)scratch_ok=0;
    }
    const int v[]={private_pages,user_pages,rwx,params_ok,scratch_ok,
                   lm_weights?perms(lm_weights):0,v8_weights?perms(v8_weights):0,
                   v10_compact_head?perms(v10_compact_head):0,perms(v10_object_page())};
    vals("PAGES",v,9);
}

void v10_workspace_protection(void) {
    /* Only these compiled-in locations can be probed by the conformance test.
       Reuse the fixed CPL3 test convention and restore the old mapping and bytes. */
    const void *const targets[]={lm_weights,v8_weights,v10_compact_head,v10_object_page()};
    const u64 old_mapping=*entry(code_page);
    const unsigned old_size=generated_bytes;
    memcpy(backup,code_page,PAGE);
    int fault[4]={0};
    for(int i=0;i<4;i++) {
        if(!targets[i])continue;
        uptr address=(uptr)targets[i];
        u8 check[12]={0x48,0xb8};
        memcpy(check+2,&address,8);
        check[10]=i==3?0x8b:0x89;check[11]=0;
        seal_code(check,sizeof(check));
        int status=run_code();
        fault[i]=(status==1&&last_ring==3&&last_address==address)?(int)last_error:-1;
    }
    code_perm(PRESENT|WRITE|NX);memcpy(code_page,backup,PAGE);
    set_page(code_page,old_mapping);generated_bytes=old_size;
    vals("WORKSPACE_PROTECTION",fault,4);
}
