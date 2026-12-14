/* cc -std=c11 -Wall -Wextra -Werror -fsanitize=undefined,address draw_test.c */
#include <assert.h>
#include <limits.h>
#include <string.h>
#include "draw.h"

enum {SIZE=800*600};
static unsigned guard[SIZE+2],expected[SIZE];
static unsigned *const fb=guard+1;

static void number_matches(int n,const char *s){
    d_rect(0,0,800,600,0);
    d_num(0,0,n,7,2);
    memcpy(expected,fb,sizeof(expected));
    d_rect(0,0,800,600,0);
    d_text(0,0,s,7,2);
    assert(!memcmp(expected,fb,sizeof(expected)));
}

int main(void){
    guard[0]=0xcafef00d;
    guard[SIZE+1]=0x12345678;
    d_init(0);
    d_pointer(0,0);
    d_rect(0,0,800,600,1);
    d_init(fb);
    d_rect(-2,-2,3,3,8);
    assert(fb[0]==8&&fb[1]==0&&fb[800]==0);
    d_rect(799,599,INT_MAX,INT_MAX,9);
    assert(fb[SIZE-1]==9&&fb[SIZE-2]==0);
    d_frame(-1,-1,4,4,1);
    assert(fb[0]==8&&fb[2]==1&&fb[1600]==1&&fb[1603]==0);
    d_frame(799,0,1,1,42);
    assert(fb[799]==42);
    d_rect(0,0,800,600,0);
    d_text(0,0,"aA",2,2);
    assert(fb[0]==0&&fb[2]==2&&fb[7]==2&&fb[8]==0);
    for(int y=0;y<16;y++){
        assert(!memcmp(fb+y*800,fb+y*800+12,12*sizeof(unsigned)));
        assert(fb[y*800+10]==0&&fb[y*800+11]==0);
    }
    for(int x=0;x<24;x++)assert(!fb[14*800+x]&&!fb[15*800+x]);
    number_matches(INT_MIN,"-2147483648");
    number_matches(INT_MAX,"2147483647");
    number_matches(0,"0");
    number_matches(-9,"-9");
    fb[SIZE-1]=0x123456;
    d_pointer(799,599);
    assert(fb[SIZE-1]==0);
    d_pointer(INT_MAX,INT_MAX);
    d_pointer(INT_MIN,INT_MIN);
    d_frame(INT_MAX,INT_MAX,INT_MAX,INT_MAX,7);
    d_frame(INT_MIN,INT_MIN,INT_MIN,INT_MIN,7);
    d_text(INT_MIN,INT_MIN,"A",1,INT_MAX);
    d_text(799,599,"0",9,2);
    d_text(-6,-2,"\xff?",9,2);
    d_text(0,0,"X",2,0);
    d_rect(0,0,0,-1,1);
    assert(guard[0]==0xcafef00d&&guard[SIZE+1]==0x12345678);
    return 0;
}
