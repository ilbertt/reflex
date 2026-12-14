/* Adapted from Grok 4.7's independent cached-media harness. Reference the
   deployed format directly (header 1+129*s, body 2+129*s) without using
   implementation constants or CRC helpers. A kill drops volatile sectors. */
#include <stdio.h>
#include <string.h>
enum { NSEC = 264 };
static unsigned char stable[NSEC][512], cache[NSEC][512], dirty[NSEC], image[NSEC][512];
static unsigned char big[65536], alt[65536], got[65536], neu[256];
static int fail_w, fail_r, fail_f, wlim = -1, tear_at = -1, tear_n = 512;
static int kill_at, nphase, writes, flushes, oor, nfails, phases[6];
static int disk16_read(int lba, unsigned char *block) {
    if (lba < 1 || lba > 8191 || lba >= NSEC) { oor++; return 1; }
    if (fail_r) return 1;
    memcpy(block, dirty[lba] ? cache[lba] : stable[lba], 512);
    return 0;
}
static int disk16_write(int lba, const unsigned char *block) {
    if (lba < 1 || lba > 8191 || lba >= NSEC) { oor++; return 1; }
    if (fail_w || (wlim >= 0 && writes >= wlim)) return 1;
    memcpy(cache[lba], block, 512);
    dirty[lba] = 1;
    writes++;
    return 0;
}
static int disk16_flush(void) {
    int i, c, n;
    if (fail_f) return 1;
    flushes++;
    n = (tear_at == flushes) ? tear_n : 512;
    if (n < 0) n = 0;
    if (n > 512) n = 512;
    for (i = 0; i < NSEC; i++) if (dirty[i]) {
        for (c = 0; c < n; c++) stable[i][c] = cache[i][c];
        dirty[i] = 0;
    }
    return 0;
}
static void disk16_phase(int phase) {
    if (nphase < 6) phases[nphase++] = phase;
    if (kill_at && kill_at == phase) {
        memset(dirty, 0, sizeof dirty);
        if (phase < 5) { fail_w = 1; fail_f = 1; }
    }
}
#include "store.h"
static void expect(int cond, const char *m) {
    if (!cond) { fprintf(stderr, "fail %s\n", m); nfails++; }
}
static void fill(unsigned char *p, int n, int seed) {
    int i;
    for (i = 0; i < n; i++) p[i] = (unsigned char)(seed + i * 17);
}
static unsigned tcrc(const unsigned char *p, int n) {
    unsigned crc = ~0u;
    int i, j;
    for (i = 0; i < n; i++) {
        crc ^= p[i];
        for (j = 0; j < 8; j++)
            crc = (crc >> 1) ^ ((0u - (crc & 1u)) & 0xedb88320u);
    }
    return ~crc;
}
static unsigned tu32(const unsigned char *p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8) |
        ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
static void ctl(void) {
    fail_w = fail_r = fail_f = nphase = writes = flushes = kill_at = 0;
    wlim = tear_at = -1;
    tear_n = 512;
}
static void reset_disk(void) {
    memset(stable, 0, sizeof stable);
    memset(cache, 0, sizeof cache);
    memset(dirty, 0, sizeof dirty);
    ctl();
}
static void snap(void) { memcpy(image, stable, sizeof stable); }
static void unsnp(void) {
    memcpy(stable, image, sizeof stable);
    memset(cache, 0, sizeof cache);
    memset(dirty, 0, sizeof dirty);
    ctl();
}
static int check(const unsigned char *p, int n, int gen) {
    /* Generation is cached by the deployed store, so scan media first. */
    return store16_load(got, n, 0) || store16_generation() != gen ||
        memcmp(got, p, (size_t)n);
}
static int boundary(const unsigned char *oldp, int n, int gold, const unsigned char *np) {
    int lim, rc = 1;
    snap();
    for (lim = 0; lim < 140; lim++) {
        unsnp();
        wlim = lim;
        rc = store16_save(np, n);
        wlim = -1;
        fail_w = 0;
        if (rc) {
            if (check(oldp, n, gold)) return 1;
            memset(dirty, 0, sizeof dirty);
            if (check(oldp, n, gold)) return 1;
        } else {
            if (check(np, n, gold + 1)) return 1;
            break;
        }
    }
    return rc;
}
static int killtest(const unsigned char *oldp, int n, int gold, const unsigned char *np) {
    int k, rc = 1;
    snap();
    for (k = 1; k <= 5; k++) {
        unsnp();
        kill_at = k;
        rc = store16_save(np, n);
        memset(dirty, 0, sizeof dirty);
        fail_w = fail_f = fail_r = 0;
        kill_at = 0;
        if (k < 5) {
            if (!rc || check(oldp, n, gold) || !store16_load(got, n, 1)) return 1;
        } else if (rc || check(np, n, gold + 1) || store16_load(got, n, 1) ||
            memcmp(got, oldp, (size_t)n)) return 1;
    }
    return 0;
}
int main(void) {
    static const int sizes[] = {1, 513, 65536};
    int si, n;
    expect(tcrc((const unsigned char *)"123456789", 9) == 0xCBF43926u, "crc vector");
    for (si = 0; si < 3; si++) {
        n = sizes[si];
        reset_disk();
        fill(big, n, 11);
        fill(alt, n, 29);
        expect(store16_load(got, n, 0) && store16_generation() == 0, "empty");
        expect(!store16_save(big, n) && !check(big, n, 1) && store16_load(got, n, 1), "save1");
        expect(!boundary(big, n, 1, alt), "write boundary");
        expect(nphase == 5 && phases[0] == 1 && phases[1] == 2 && phases[2] == 3 &&
            phases[3] == 4 && phases[4] == 5, "phases");
        expect(!check(alt, n, 2) && !store16_load(got, n, 1) &&
            !memcmp(got, big, (size_t)n), "latest/prior");
    }
    stable[258][511] ^= 1;
    expect(!check(big, 65536, 1), "max corruption fallback");
    reset_disk();
    fill(big, 100, 3);
    expect(store16_save(0, 1) && store16_save(big, 0) && store16_save(big, 65537), "bad save");
    expect(store16_load(0, 1, 0) && store16_load(got, 1, 2), "bad load");
    expect(!store16_save(big, 100), "s100");
    expect(tu32(stable[1]) == 0x36584652u && tu32(stable[1] + 4) == 0u &&
        tu32(stable[1] + 8) == 100u && tu32(stable[1] + 12) == 1u &&
        tu32(stable[1] + 16) == tcrc(big, 100) &&
        tu32(stable[1] + 508) == tcrc(stable[1], 508), "header crc");
    expect(!stable[2][100] && !stable[2][511], "partial pad");
    stable[2][200] ^= 1;
    expect(!check(big, 100, 1), "pad ignored");
    stable[2][99] ^= 1;
    expect(store16_load(got, 100, 0), "partial corruption");
    reset_disk();
    fill(big, 200, 7);
    fill(alt, 200, 8);
    fill(neu, 200, 9);
    expect(!store16_save(big, 200) && !store16_save(alt, 200), "two");
    snap();
    ctl();
    expect(store16_save(big, 199) && !writes && !memcmp(stable, image, sizeof image)
        && !check(alt, 200, 2), "size lock");
    unsnp();
    expect(tu32(stable[1] + 12) == 1u && tu32(stable[130] + 12) == 2u, "slots");
    snap();
    stable[130][0] ^= 1;
    expect(!check(big, 200, 1), "hdr corruption");
    unsnp();
    stable[131][0] ^= 1;
    expect(!check(big, 200, 1), "payload corruption");
    unsnp();
    stable[1][0] ^= 1;
    stable[130][0] ^= 1;
    expect(store16_load(got, 200, 0) && !store16_generation(), "both corrupt");
    unsnp();
    tear_at = 3;
    tear_n = 8;
    store16_save(neu, 200);
    memset(dirty, 0, sizeof dirty);
    fail_w = fail_f = fail_r = 0;
    expect(!check(alt, 200, 2), "partial sector");
    unsnp();
    expect(!killtest(alt, 200, 2, neu), "phase kill");
    expect(!oor && !stable[0][0] && !stable[0][511], "lba range");
    if (nfails) { fprintf(stderr, "%d failed\n", nfails); return 1; }
    printf("cache barriers, size lock, CRC, all write boundaries and phase kills passed\n");
    return 0;
}
