/* Host fault harness for the 3-slot store. Not part of the guest image.
   cc -std=c11 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=undefined \
      retention_test.c -o retention_test
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do{ \
    if(!(cond)){ \
        fprintf(stderr, "retention fail %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
}while(0)

enum { BLOCKS=388, MAX_WRITES=130, N=1301 };
_Static_assert(1+3*129==BLOCKS, "disk must cover three historic slots");
_Static_assert((1301+511)/512==3, "legacy payload block count");
_Static_assert((65536+511)/512==128, "max payload block count");

typedef unsigned char Sector[512];
static Sector visible[BLOCKS], durable[BLOCKS], image[BLOCKS];
static unsigned char a[65536], b[65536], c[65536], d[65536];
static unsigned char out[65536], slotbuf[65536];
static int write_calls, flush_calls, bad_read, bad_write, bad_flush, prefix, phases;
static int wrote[MAX_WRITES], wrote_n, trials;

static int disk16_read(int lba, unsigned char *block){
    CHECK(lba>0 && lba<BLOCKS);
    if(lba==bad_read) return 1;
    memcpy(block, visible[lba], 512);
    return 0;
}
static int disk16_write(int lba, const unsigned char *block){
    CHECK(lba>0 && lba<BLOCKS);
    CHECK(wrote_n<MAX_WRITES);
    wrote[wrote_n++]=lba;
    if(++write_calls==bad_write){
        CHECK(prefix>=0 && prefix<=512);
        if(prefix) memcpy(visible[lba], block, (size_t)prefix);
        return 1;
    }
    memcpy(visible[lba], block, 512);
    return 0;
}
static int disk16_flush(void){
    if(++flush_calls==bad_flush) return 1;
    memcpy(durable, visible, sizeof durable);
    return 0;
}
static void disk16_phase(int phase){
    CHECK(phase==phases+1);
    CHECK(phase>=1 && phase<=5);
    phases=phase;
}
#include "store.h"

static void commit_image(void){
    memcpy(durable, visible, sizeof visible);
    memcpy(image, visible, sizeof image);
}
static void reset(void){
    bad_read=bad_write=bad_flush=prefix=0;
    write_calls=flush_calls=phases=wrote_n=0;
    memcpy(visible, image, sizeof visible);
    memcpy(durable, image, sizeof durable);
}
static void wipe(int fill){
    memset(visible, fill, sizeof visible);
    memset(visible[0], 0xee, 512);
    commit_image();
}
static void plant(int slot, const unsigned char *p, int n, int gen){
    int base=s16_base(slot);
    int blocks=(n+511)/512;
    for(int i=0;i<blocks;i++){
        unsigned char sec[512];
        int len=n-i*512;
        if(len>512) len=512;
        memset(sec, 0, sizeof sec);
        memcpy(sec, p+i*512, (size_t)len);
        memcpy(visible[base+1+i], sec, 512);
    }
    unsigned char h[512];
    memset(h, 0, sizeof h);
    s16_put(h, 0x36584652u);
    s16_put(h+4, (unsigned)slot);
    s16_put(h+8, (unsigned)n);
    s16_put(h+12, (unsigned)gen);
    s16_put(h+16, ~s16_crc(~0u, p, n));
    s16_put(h+508, ~s16_crc(~0u, h, 508));
    memcpy(visible[base], h, 512);
}
static int same_slot(const Sector *disk, int slot){
    int base=s16_base(slot);
    for(int i=0;i<129;i++)
        if(memcmp(disk[base+i], image[base+i], 512)) return 0;
    return 1;
}
static int lba_in_slot(int lba, int slot){
    int base=s16_base(slot);
    return lba>=base && lba<base+129;
}
static void expect_latest(const unsigned char *p, int n, int gen){
    CHECK(store16_load(out, n, 0)==0);
    CHECK(store16_generation()==gen);
    CHECK(memcmp(out, p, (size_t)n)==0);
}
static void expect_prior(const unsigned char *p, int n, int gen){
    CHECK(store16_load(out, n, 1)==0);
    CHECK(store16_generation()==gen);
    CHECK(memcmp(out, p, (size_t)n)==0);
}
static void expect_no_prior(int n, int gen){
    memset(out, 0x5a, (size_t)n);
    CHECK(store16_load(out, n, 1)!=0);
    CHECK(out[0]==0x5a);
    CHECK(store16_generation()==gen);
}
/* Kept slots must be byte-identical in both views. A new generation may
   appear only in visible, and only in the spare/oldest target. Durable
   media must still present the pre-save latest and previous. */
static void after_fault(int n, int target, int new_gen,
                        const unsigned char *fresh,
                        int latest_gen, const unsigned char *latest,
                        const unsigned char *prior,
                        int keep_a, int keep_b){
    CHECK(keep_a!=target && keep_b!=target && keep_a!=keep_b);
    CHECK(wrote_n>0);
    CHECK(same_slot(visible, keep_a));
    CHECK(same_slot(visible, keep_b));
    CHECK(same_slot(durable, keep_a));
    CHECK(same_slot(durable, keep_b));
    CHECK(memcmp(visible[0], image[0], 512)==0);
    CHECK(memcmp(durable[0], image[0], 512)==0);
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], target));
    int g=s16_check(target, n, slotbuf);
    if(g==new_gen){
        CHECK(memcmp(slotbuf, fresh, (size_t)n)==0);
        expect_latest(fresh, n, new_gen);
        expect_prior(latest, n, new_gen);
    }else{
        expect_latest(latest, n, latest_gen);
        expect_prior(prior, n, latest_gen);
    }
    memcpy(visible, durable, sizeof visible);
    CHECK(s16_check(target, n, slotbuf)!=new_gen);
    expect_latest(latest, n, latest_gen);
    expect_prior(prior, n, latest_gen);
}
static void fixture_v16_two(int n){
    wipe(0xa5);
    plant(0, a, n, 1);
    plant(1, b, n, 2);
    commit_image();
    reset();
    expect_latest(b, n, 2);
    expect_prior(a, n, 2);
    CHECK(s16_check(2, n, slotbuf)==0);
}
static void sweep_all(int n, int target, int new_gen, const unsigned char *fresh,
                      int latest_gen, const unsigned char *latest,
                      const unsigned char *prior, int keep_a, int keep_b){
    int writes=2+(n+511)/512;
    for(int w=1;w<=writes;w++){
        for(int k=0;k<=512;k++){
            reset();
            bad_write=w;
            prefix=k;
            CHECK(store16_save(fresh, n)!=0);
            after_fault(n, target, new_gen, fresh, latest_gen, latest,
                        prior, keep_a, keep_b);
            trials++;
        }
    }
    for(int f=1;f<=3;f++){
        reset();
        bad_flush=f;
        CHECK(store16_save(fresh, n)!=0);
        after_fault(n, target, new_gen, fresh, latest_gen, latest,
                    prior, keep_a, keep_b);
        trials++;
    }
}
static void sweep_edges(int n, int target, int new_gen, const unsigned char *fresh,
                        int latest_gen, const unsigned char *latest,
                        const unsigned char *prior, int keep_a, int keep_b){
    static const int ks[]={0,1,3,4,8,12,16,20,507,508,511,512};
    int writes=2+(n+511)/512;
    for(int w=1;w<=writes;w++){
        for(unsigned ki=0;ki<sizeof ks/sizeof ks[0];ki++){
            reset();
            bad_write=w;
            prefix=ks[ki];
            CHECK(store16_save(fresh, n)!=0);
            after_fault(n, target, new_gen, fresh, latest_gen, latest,
                        prior, keep_a, keep_b);
            trials++;
        }
    }
    for(int f=1;f<=3;f++){
        reset();
        bad_flush=f;
        CHECK(store16_save(fresh, n)!=0);
        after_fault(n, target, new_gen, fresh, latest_gen, latest,
                    prior, keep_a, keep_b);
        trials++;
    }
}
static void test_rejects(void){
    wipe(0xa5);
    reset();
    CHECK(store16_load(out, N, 0)!=0);
    CHECK(store16_generation()==0);
    CHECK(store16_load(out, N, 1)!=0);
    CHECK(store16_load(0, N, 0)!=0);
    CHECK(store16_load(out, N, -1)!=0);
    CHECK(store16_load(out, N, 2)!=0);
    CHECK(store16_load(out, 0, 0)!=0);
    CHECK(store16_load(out, 65537, 0)!=0);
    CHECK(store16_load(out, -1, 0)!=0);
    CHECK(store16_save(0, N)!=0);
    CHECK(store16_save(a, 0)!=0);
    CHECK(store16_save(a, 65537)!=0);
    CHECK(store16_save(a, -1)!=0);
    CHECK(write_calls==0);
    CHECK(wrote_n==0);
}
static void test_happy(void){
    unsigned char h[512];
    wipe(0xa5);
    reset();
    CHECK(store16_save(a, N)==0);
    CHECK(phases==5 && flush_calls==3 && write_calls==5);
    CHECK(store16_generation()==1);
    CHECK(memcmp(visible, durable, sizeof visible)==0);
    expect_latest(a, N, 1);
    expect_no_prior(N, 1);
    CHECK(s16_check(1, N, slotbuf)==0);
    CHECK(s16_check(2, N, slotbuf)==0);
    CHECK(same_slot(visible, 1));
    CHECK(same_slot(visible, 2));
    CHECK(disk16_read(s16_base(0), h)==0);
    CHECK(s16_word(h)==0x36584652u);
    CHECK(s16_word(h+4)==0u);
    CHECK(s16_word(h+8)==(unsigned)N);
    CHECK(s16_word(h+12)==1u);

    write_calls=flush_calls=phases=wrote_n=0;
    CHECK(store16_save(b, N)==0);
    CHECK(phases==5 && store16_generation()==2);
    expect_latest(b, N, 2);
    expect_prior(a, N, 2);
    CHECK(s16_check(2, N, slotbuf)==0);
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], 1));

    write_calls=flush_calls=phases=wrote_n=0;
    CHECK(store16_save(c, N)==0);
    CHECK(phases==5 && flush_calls==3 && store16_generation()==3);
    CHECK(s16_base(2)==259);
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], 2));
    expect_latest(c, N, 3);
    expect_prior(b, N, 3);
    CHECK(s16_check(0, N, slotbuf)==1);
    CHECK(memcmp(slotbuf, a, (size_t)N)==0);
    CHECK(disk16_read(s16_base(2), h)==0);
    CHECK(s16_word(h+4)==2u);
    CHECK(s16_word(h+12)==3u);

    write_calls=flush_calls=phases=wrote_n=0;
    CHECK(store16_save(d, N)==0);
    CHECK(store16_generation()==4);
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], 0));
    expect_latest(d, N, 4);
    expect_prior(c, N, 4);
    CHECK(s16_check(1, N, slotbuf)==2);
    CHECK(memcmp(slotbuf, b, (size_t)N)==0);

    visible[s16_base(0)+1][0]^=1;
    expect_latest(c, N, 3);
    expect_prior(b, N, 3);
}
/* Two committed v16 generations, persist dies at phase 4, then reboot. */
static void test_reboot_retry(void){
    fixture_v16_two(N);
    bad_flush=3;
    CHECK(store16_save(c, N)!=0);
    CHECK(phases==4);
    CHECK(flush_calls==3);
    CHECK(write_calls==5);
    CHECK(store16_generation()==2);
    CHECK(same_slot(visible, 0));
    CHECK(same_slot(visible, 1));
    CHECK(same_slot(durable, 0));
    CHECK(same_slot(durable, 1));
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], 2));
    CHECK(s16_check(2, N, slotbuf)==3);
    CHECK(memcmp(slotbuf, c, (size_t)N)==0);
    expect_latest(c, N, 3);
    expect_prior(b, N, 3);
    memcpy(visible, durable, sizeof visible);
    CHECK(s16_check(2, N, slotbuf)==0);
    expect_latest(b, N, 2);
    expect_prior(a, N, 2);
    bad_flush=0;
    write_calls=flush_calls=phases=wrote_n=0;
    CHECK(store16_save(c, N)==0);
    CHECK(phases==5 && store16_generation()==3);
    for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], 2));
    expect_latest(c, N, 3);
    expect_prior(b, N, 3);
    CHECK(s16_check(0, N, slotbuf)==1);
    CHECK(memcmp(slotbuf, a, (size_t)N)==0);
    trials++;
}
static void test_v16_three_commit_image(void){
    wipe(0xa5);
    plant(0, c, N, 3);
    plant(1, b, N, 2);
    commit_image();
    reset();
    expect_latest(c, N, 3);
    expect_prior(b, N, 3); /* global latest stays 3 when reading prior */
    CHECK(s16_check(2, N, slotbuf)==0);
    bad_flush=3;
    CHECK(store16_save(d, N)!=0);
    CHECK(phases==4);
    after_fault(N, 2, 4, d, 3, c, b, 0, 1);
    trials++;
}
static void test_orientations(void){
    for(int oldest=0;oldest<3;oldest++){
        int mid=(oldest+1)%3, neu=(oldest+2)%3;
        wipe(0xa5);
        plant(oldest, a, N, 1);
        plant(mid, b, N, 2);
        plant(neu, c, N, 3);
        commit_image();
        reset();
        expect_latest(c, N, 3);
        expect_prior(b, N, 3);
        write_calls=flush_calls=phases=wrote_n=0;
        CHECK(store16_save(d, N)==0);
        CHECK(store16_generation()==4 && phases==5);
        for(int i=0;i<wrote_n;i++) CHECK(lba_in_slot(wrote[i], oldest));
        CHECK(same_slot(visible, mid));
        CHECK(same_slot(visible, neu));
        expect_latest(d, N, 4);
        expect_prior(c, N, 4);

        wipe(0xa5);
        plant(oldest, a, N, 1);
        plant(mid, b, N, 2);
        plant(neu, c, N, 3);
        commit_image();
        reset();
        bad_flush=3;
        CHECK(store16_save(d, N)!=0);
        CHECK(phases==4);
        after_fault(N, oldest, 4, d, 3, c, b, mid, neu);
        trials++;
        sweep_edges(N, oldest, 4, d, 3, c, b, mid, neu);
    }
}
static void test_locks(void){
    unsigned char h[512];
    fixture_v16_two(N);
    memset(h, 0, sizeof h);
    s16_put(h, 0x36584652u);
    s16_put(h+4, 2u);
    s16_put(h+8, 100u);
    s16_put(h+12, 9u);
    s16_put(h+16, 0u);
    s16_put(h+508, ~s16_crc(~0u, h, 508));
    memcpy(visible[s16_base(2)], h, 512);
    commit_image();
    reset();
    CHECK(store16_load(out, N, 0)!=0);
    CHECK(store16_save(c, N)!=0);
    CHECK(write_calls==0 && wrote_n==0);
    CHECK(same_slot(visible, 0));
    CHECK(same_slot(visible, 1));
    CHECK(same_slot(visible, 2));

    wipe(0xa5);
    memset(h, 0, sizeof h);
    s16_put(h, 0x36584652u);
    s16_put(h+4, 0u);
    s16_put(h+8, 64u);
    s16_put(h+12, 1u);
    s16_put(h+508, ~s16_crc(~0u, h, 508));
    memcpy(visible[s16_base(0)], h, 512);
    commit_image();
    reset();
    CHECK(store16_save(a, N)!=0);
    CHECK(write_calls==0);

    wipe(0xa5);
    plant(0, a, N, 7);
    plant(1, b, N, 7);
    commit_image();
    reset();
    CHECK(store16_load(out, N, 0)!=0);
    CHECK(store16_save(c, N)!=0);
    CHECK(write_calls==0);
    wipe(0xa5);
    plant(0, a, N, 4);
    plant(1, b, N, 5);
    plant(2, c, N, 4);
    commit_image();
    reset();
    CHECK(store16_load(out, N, 0)!=0);
    CHECK(store16_save(d, N)!=0);
    CHECK(write_calls==0);

    wipe(0xa5);
    plant(0, a, N, 1);
    plant(1, b, N, 2147483647);
    commit_image();
    reset();
    expect_latest(b, N, 2147483647);
    expect_prior(a, N, 2147483647);
    CHECK(store16_save(c, N)!=0);
    CHECK(write_calls==0);
    CHECK(store16_generation()==2147483647);
    expect_latest(b, N, 2147483647);
    expect_prior(a, N, 2147483647);
}
static void test_read_errors(void){
    fixture_v16_two(N);
    for(int slot=0;slot<3;slot++){
        reset();
        bad_read=s16_base(slot);
        CHECK(store16_save(c, N)!=0);
        CHECK(write_calls==0 && wrote_n==0);
        bad_read=0;
        expect_latest(b, N, 2);
        expect_prior(a, N, 2);
        trials++;
    }
    for(int slot=0;slot<2;slot++){
        for(int i=1;i<=3;i++){
            reset();
            bad_read=s16_base(slot)+i;
            CHECK(store16_save(c, N)!=0);
            CHECK(write_calls==0 && wrote_n==0);
            bad_read=0;
            expect_latest(b, N, 2);
            expect_prior(a, N, 2);
            trials++;
        }
    }
}
static void test_corrupt_fallback(void){
    fixture_v16_two(N);
    visible[s16_base(1)+1][0]^=1;
    expect_latest(a, N, 1);
    expect_no_prior(N, 1);
    reset();
    visible[s16_base(1)][15]^=1;
    expect_latest(a, N, 1);
    expect_no_prior(N, 1);
}
static void test_max_payload(void){
    fixture_v16_two(65536);
    bad_flush=3;
    CHECK(store16_save(c, 65536)!=0);
    CHECK(phases==4);
    CHECK(flush_calls==3);
    CHECK(write_calls==130);
    after_fault(65536, 2, 3, c, 2, b, a, 0, 1);
    trials++;
    reset();
    bad_write=130;
    prefix=511;
    CHECK(store16_save(c, 65536)!=0);
    after_fault(65536, 2, 3, c, 2, b, a, 0, 1);
    trials++;
    reset();
    bad_write=2;
    prefix=1;
    CHECK(store16_save(c, 65536)!=0);
    after_fault(65536, 2, 3, c, 2, b, a, 0, 1);
    trials++;
}
int main(void){
    for(unsigned i=0;i<sizeof a;i++){
        a[i]=(unsigned char)((i*29u+1u)&255u);
        b[i]=(unsigned char)((i*37u+3u)&255u);
        c[i]=(unsigned char)((i*13u+7u)&255u);
        d[i]=(unsigned char)((i*17u+9u)&255u);
    }
    CHECK(s16_base(0)==1 && s16_base(1)==130 && s16_base(2)==259);
    test_rejects();
    test_happy();
    test_reboot_retry();
    fixture_v16_two(N);
    sweep_all(N, 2, 3, c, 2, b, a, 0, 1);
    test_v16_three_commit_image();
    test_orientations();
    test_locks();
    test_read_errors();
    test_corrupt_fallback();
    test_max_payload();
    printf("retention %d fault trials: migration, torn sectors, flushes, preservation passed\n", trials);
    return 0;
}
