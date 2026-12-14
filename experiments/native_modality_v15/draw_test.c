#include "draw.h"
#include "draw.h"
#include <stdio.h>
#include <string.h>
#include <limits.h>

#define W 800
#define H 600
#define PAD 8
#define SENT 0xA5A5A5A5u

static unsigned a[PAD + W * H + PAD];
static unsigned b[PAD + W * H + PAD];
static int fails;

static void check(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "fail: %s\n", msg);
        fails++;
    }
}

static void wipe(unsigned *m, unsigned v)
{
    int i;

    for (i = 0; i < PAD; i++)
        m[i] = m[PAD + W * H + i] = SENT;
    for (i = 0; i < W * H; i++)
        m[PAD + i] = v;
}

static int guards(const unsigned *m)
{
    int i;

    for (i = 0; i < PAD; i++) {
        if (m[i] != SENT || m[PAD + W * H + i] != SENT)
            return 0;
    }
    return 1;
}

static unsigned px(const unsigned *m, int x, int y)
{
    return m[PAD + y * W + x];
}

static int fb_eq(void)
{
    return memcmp(a + PAD, b + PAD, sizeof(unsigned) * (size_t)W * H) == 0;
}

static void test_rect(void)
{
    unsigned char *bp;
    unsigned word;

    wipe(a, SENT);
    d_init(a + PAD);
    d_rect(2, 3, 4, 2, 0x80A1B2C3u);
    check(px(a, 2, 3) == 0x80A1B2C3u, "rect origin");
    check(px(a, 5, 4) == 0x80A1B2C3u, "rect far");
    check(px(a, 1, 3) == SENT, "rect left");
    check(px(a, 6, 3) == SENT, "rect right");
    check(px(a, 2, 2) == SENT, "rect above");
    check(px(a, 2, 5) == SENT, "rect below");
    word = 0x80A1B2C3u;
    bp = (unsigned char *)&word;
    if (bp[0] == 0xC3 && bp[1] == 0xB2 && bp[2] == 0xA1 && bp[3] == 0x80) {
        bp = (unsigned char *)&a[PAD + 3 * W + 2];
        check(bp[0] == 0xC3 && bp[1] == 0xB2 && bp[2] == 0xA1 && bp[3] == 0x80,
              "little-endian XRGB");
    }
    d_rect(3, 3, 2, 2, 0x11u);
    check(px(a, 2, 3) == 0x80A1B2C3u, "rect keep");
    check(px(a, 3, 3) == 0x11u, "rect overwrite");

    wipe(a, SENT);
    d_init(a + PAD);
    d_rect(-4, 10, 7, 3, 0x111u);
    check(px(a, 0, 10) == 0x111u && px(a, 2, 12) == 0x111u, "clip left on");
    check(px(a, 3, 10) == SENT && px(a, 0, 13) == SENT, "clip left off");

    wipe(a, SENT);
    d_init(a + PAD);
    d_rect(797, 597, 10, 10, 0x222u);
    check(px(a, 799, 599) == 0x222u, "br corner");
    check(px(a, 796, 597) == SENT && px(a, 797, 596) == SENT, "br outside");
    check(guards(a), "rect guards");

    wipe(a, SENT);
    d_init(a + PAD);
    d_rect(0, 0, INT_MAX, 1, 0x55u);
    check(px(a, 0, 0) == 0x55u && px(a, 799, 0) == 0x55u, "full row");
    check(px(a, 0, 1) == SENT, "row below");
    d_rect(0, 2, 1, INT_MAX, 0x66u);
    check(px(a, 0, 2) == 0x66u && px(a, 0, 599) == 0x66u, "full col");
    check(px(a, 1, 2) == SENT, "col right");
    check(guards(a), "span guards");
}

static void test_frame(void)
{
    wipe(a, SENT);
    d_init(a + PAD);
    d_frame(10, 20, 30, 15, 0xABCDu);
    check(px(a, 10, 20) == 0xABCDu && px(a, 39, 20) == 0xABCDu, "frame top");
    check(px(a, 10, 34) == 0xABCDu && px(a, 39, 34) == 0xABCDu, "frame bot");
    check(px(a, 11, 21) == SENT, "frame interior");
    check(px(a, 9, 20) == SENT && px(a, 10, 19) == SENT, "frame outside");

    wipe(a, SENT);
    d_init(a + PAD);
    d_frame(4, 4, 1, 5, 0x77u);
    check(px(a, 4, 4) == 0x77u && px(a, 4, 8) == 0x77u, "frame vline");
    check(px(a, 5, 4) == SENT && px(a, 3, 4) == SENT, "frame vline side");

    wipe(a, SENT);
    d_init(a + PAD);
    d_frame(-2, -2, 6, 6, 0x77u);
    check(px(a, 3, 0) == 0x77u, "clipped frame right");
    check(px(a, 0, 3) == 0x77u, "clipped frame bottom");
    check(px(a, 0, 0) == SENT, "clipped frame hole");
    check(guards(a), "frame guards");
}

static void test_text(void)
{
    unsigned snap[8][6];
    int r, c, dy, dx, any, bad;
    const unsigned col = 0x0033CC77u;

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(4, 6, "AB", 0x00FFu, 1);
    d_init(b + PAD);
    d_text(4, 6, "A", 0x00FFu, 1);
    d_text(4 + 6, 6, "B", 0x00FFu, 1);
    check(fb_eq(), "advance 6");

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(4, 6, "AB", 0x00FFu, 3);
    d_init(b + PAD);
    d_text(4, 6, "A", 0x00FFu, 3);
    d_text(4 + 18, 6, "B", 0x00FFu, 3);
    check(fb_eq(), "advance 18");

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(2, 2, "Hello-9", col, 2);
    d_init(b + PAD);
    d_text(2, 2, "HELLO-9", col, 2);
    check(fb_eq(), "case fold");

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(0, 0, "A\001B", col, 1);
    d_init(b + PAD);
    d_text(0, 0, "A", col, 1);
    d_text(12, 0, "B", col, 1);
    check(fb_eq(), "unknown advances 6");

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(0, 0, " ", col, 1);
    check(fb_eq(), "space blank");
    d_text(0, 0, "-", col, 1);
    check(!fb_eq(), "minus paints");

    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_text(8, 8, "0", col, 1);
    d_init(b + PAD);
    d_text(8, 8, "1", col, 1);
    check(!fb_eq(), "digits differ");
    d_init(b + PAD);
    wipe(b, SENT);
    d_text(8, 8, "A", col, 1);
    wipe(a, SENT);
    d_init(a + PAD);
    d_text(8, 8, "a", col, 1);
    check(fb_eq(), "a maps to A");
    wipe(b, SENT);
    d_init(b + PAD);
    d_text(8, 8, "B", col, 1);
    check(!fb_eq(), "letters differ");

    wipe(a, SENT);
    d_init(a + PAD);
    d_text(30, 40, "Q", col, 1);
    any = 0;
    for (r = 0; r < 8; r++) {
        for (c = 0; c < 6; c++) {
            snap[r][c] = px(a, 30 + c, 40 + r);
            if (snap[r][c] == col)
                any = 1;
        }
    }
    check(any, "glyph painted");
    check(px(a, 36, 40) == SENT, "cell width");
    check(px(a, 30, 48) == SENT, "cell height");
    check(px(a, 29, 40) == SENT && px(a, 30, 39) == SENT, "cell outside");

    wipe(a, SENT);
    d_text(30, 40, "Q", col, 2);
    bad = 0;
    for (r = 0; r < 8 && !bad; r++) {
        for (c = 0; c < 6 && !bad; c++) {
            for (dy = 0; dy < 2; dy++) {
                for (dx = 0; dx < 2; dx++) {
                    unsigned got = px(a, 30 + c * 2 + dx, 40 + r * 2 + dy);
                    unsigned want = snap[r][c] == SENT ? SENT : col;
                    if (got != want)
                        bad = 1;
                }
            }
        }
    }
    check(!bad, "scale 2 block");
    check(px(a, 42, 40) == SENT && px(a, 30, 56) == SENT, "scale cell edge");

    wipe(a, SENT);
    d_init(a + PAD);
    d_text(0, 1, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
           1u, 1);
    check(px(a, 0, 0) == SENT && px(a, 0, 9) == SENT, "text vertical bounds");
    any = 0;
    for (c = 0; c < W; c++) {
        if (px(a, c, 1) != SENT)
            any = 1;
    }
    check(any, "punctuation painted");

    wipe(a, SENT);
    d_init(a + PAD);
    d_text(796, 2, "HELLO", 5u, 1);
    check(px(a, 0, 3) == SENT && px(a, 0, 10) == SENT, "no wrap");
    d_text(-3, -2, "A", 5u, 2);
    d_text(0, 0, "", 5u, 1);
    d_text(0, 0, (const char *)0, 5u, 1);
    check(guards(a) && guards(b), "text guards");
}

static void expect_num(int value, const char *text)
{
    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_num(8, 9, value, 0x112233u, 1);
    d_init(b + PAD);
    d_text(8, 9, text, 0x112233u, 1);
    check(fb_eq(), text);
    check(guards(a) && guards(b), "num guards");
}

static void test_num(void)
{
    check(sizeof(int) == 4, "32-bit int");
    check(INT_MAX == 2147483647, "INT_MAX");
    expect_num(0, "0");
    expect_num(42, "42");
    expect_num(-42, "-42");
    expect_num(100, "100");
    expect_num(-1, "-1");
    expect_num(INT_MAX, "2147483647");
    expect_num(INT_MIN, "-2147483648");

    wipe(a, SENT);
    d_init(a + PAD);
    d_num(790, 590, -12345, 0x99u, 2);
    d_num(INT_MIN, 0, INT_MIN, 0x99u, 1);
    d_num(0, INT_MIN, 1, 0x99u, 1);
    d_num(0, 0, 7, 0x99u, 0);
    d_num(0, 0, 7, 0x99u, INT_MIN);
    check(guards(a), "num extreme guards");
}

static void test_pointer(void)
{
    int r, c, n;

    wipe(a, SENT);
    d_init(a + PAD);
    d_pointer(40, 50);
    d_pointer(40, 50);
    check(px(a, 40, 50) == 0u, "pointer tip");
    check(px(a, 41, 52) == 0x00FFFFFFu, "pointer fill");
    n = 0;
    for (r = 0; r < 13; r++) {
        for (c = 0; c < 9; c++) {
            if (px(a, 40 + c, 50 + r) != SENT)
                n++;
        }
    }
    check(n == 55, "pointer pixels");
    check(px(a, 49, 50) == SENT && px(a, 40, 63) == SENT, "pointer box");

    wipe(a, SENT);
    d_init(a + PAD);
    d_pointer(-1, -1);
    check(px(a, 0, 0) == 0u, "pointer clip in");
    check(guards(a), "pointer clip guards");

    wipe(a, SENT);
    d_init(a + PAD);
    d_pointer(799, 599);
    check(px(a, 799, 599) == 0u, "pointer br tip");
    check(px(a, 798, 599) == SENT, "pointer br side");
    check(guards(a), "pointer br guards");
}

static void test_extremes(void)
{
    wipe(a, SENT);
    wipe(b, SENT);
    d_init(a + PAD);
    d_rect(INT_MIN, INT_MIN, INT_MAX, INT_MAX, 1u);
    d_rect(INT_MAX, 0, INT_MAX, 10, 1u);
    d_rect(0, INT_MAX, 10, INT_MAX, 1u);
    d_rect(10, 10, INT_MIN, INT_MAX, 1u);
    d_rect(10, 10, 5, -1, 1u);
    d_rect(10, 10, 0, 5, 1u);
    d_rect(INT_MIN, 100, 50, 10, 1u);
    d_frame(INT_MIN, INT_MIN, INT_MAX, INT_MAX, 1u);
    d_frame(10, 10, INT_MIN, 4, 1u);
    d_frame(10, 10, 4, 0, 1u);
    d_text(INT_MIN, INT_MIN, "Z", 1u, 1);
    d_text(INT_MAX, 0, "Z", 1u, INT_MAX);
    d_text(1000, 0, "Z", 1u, INT_MAX);
    d_text(0, 0, "Z", 1u, 0);
    d_text(0, 0, "Z", 1u, INT_MIN);
    d_text(0, INT_MIN, "HELLO", 1u, 1);
    d_text(INT_MIN, 0, "HELLO", 1u, 1);
    d_pointer(INT_MIN, INT_MIN);
    d_pointer(INT_MAX, INT_MAX);
    d_pointer(800, 600);
    d_init(0);
    d_rect(0, 0, 10, 10, 1u);
    d_text(0, 0, "HI", 1u, 1);
    d_num(0, 0, -3, 1u, 1);
    d_frame(0, 0, 4, 4, 1u);
    d_pointer(1, 1);
    check(fb_eq(), "extremes clean");
    check(guards(a) && guards(b), "extreme guards");
}

int main(void)
{
    d_rect(0, 0, 1, 1, 1u);
    d_frame(0, 0, 1, 1, 1u);
    d_text(0, 0, "a", 1u, 1);
    d_num(0, 0, 1, 1u, 1);
    d_pointer(0, 0);

    test_rect();
    test_frame();
    test_text();
    test_num();
    test_pointer();
    test_extremes();

    if (fails) {
        fprintf(stderr, "%d failed\n", fails);
        return 1;
    }
    printf("ok\n");
    return 0;
}
