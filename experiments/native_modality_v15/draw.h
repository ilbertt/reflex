/* 800 x 600 XRGB console. Original 5 x 7 glyphs in 6 x 8 cells.
   Coordinates widen before all edge, scaling and clipping arithmetic. */
#ifndef REFLEX15_DRAW_H
#define REFLEX15_DRAW_H

static unsigned *d_surface;

static void d_init(unsigned *fb){d_surface=fb;}

static void d_fill(long long x,long long y,long long w,long long h,unsigned rgb){
    if(!d_surface||w<=0||h<=0||x>=800||y>=600||x+w<=0||y+h<=0)return;
    int x0=x<0?0:(int)x, x1=x+w>800?800:(int)(x+w);
    int y0=y<0?0:(int)y, y1=y+h>600?600:(int)(y+h);
    for(int j=y0;j<y1;j++){
        unsigned *row=d_surface+j*800;
        for(int i=x0;i<x1;i++)row[i]=rgb;
    }
}

static void d_rect(int x,int y,int w,int h,unsigned rgb){
    d_fill(x,y,w,h,rgb);
}

static void d_frame(int x,int y,int w,int h,unsigned rgb){
    if(w<=0||h<=0)return;
    d_fill(x,y,w,1,rgb);
    d_fill(x,(long long)y+h-1,w,1,rgb);
    d_fill(x,y,1,h,rgb);
    d_fill((long long)x+w-1,y,1,h,rgb);
}

static void d_text(int x,int y,const char *s,unsigned rgb,int scale){
    /* Each row uses the low five bits, leftmost pixel at bit 4. */
    static const unsigned char glyph[128][7]={
        ['A']={14,17,17,31,17,17,17}, ['B']={30,17,17,30,17,17,30},
        ['C']={14,17,16,16,16,17,14}, ['D']={30,17,17,17,17,17,30},
        ['E']={31,16,16,30,16,16,31}, ['F']={31,16,16,30,16,16,16},
        ['G']={14,17,16,23,17,17,15}, ['H']={17,17,17,31,17,17,17},
        ['I']={14,4,4,4,4,4,14},      ['J']={7,2,2,2,2,18,12},
        ['K']={17,18,20,24,20,18,17}, ['L']={16,16,16,16,16,16,31},
        ['M']={17,27,21,21,17,17,17}, ['N']={17,25,25,21,19,19,17},
        ['O']={14,17,17,17,17,17,14}, ['P']={30,17,17,30,16,16,16},
        ['Q']={14,17,17,17,21,18,13}, ['R']={30,17,17,30,20,18,17},
        ['S']={15,16,16,14,1,1,30},   ['T']={31,4,4,4,4,4,4},
        ['U']={17,17,17,17,17,17,14}, ['V']={17,17,17,17,17,10,4},
        ['W']={17,17,17,21,21,27,17}, ['X']={17,17,10,4,10,17,17},
        ['Y']={17,17,10,4,4,4,4},     ['Z']={31,1,2,4,8,16,31},
        ['0']={14,17,19,21,25,17,14}, ['1']={4,12,4,4,4,4,14},
        ['2']={14,17,1,2,4,8,31},     ['3']={30,1,1,14,1,1,30},
        ['4']={2,6,10,18,31,2,2},     ['5']={31,16,16,30,1,1,30},
        ['6']={14,16,16,30,17,17,14}, ['7']={31,1,2,4,8,8,8},
        ['8']={14,17,17,14,17,17,14}, ['9']={14,17,17,15,1,1,14},
        ['!']={4,4,4,4,4,0,4},      ['"']={10,10,10,0,0,0,0},
        ['#']={10,10,31,10,31,10,10},['$']={4,15,20,14,5,30,4},
        ['%']={25,25,2,4,8,19,19},   ['&']={12,18,20,8,21,18,13},
        ['\'']={4,4,8,0,0,0,0},     ['(']={2,4,8,8,8,4,2},
        [')']={8,4,2,2,2,4,8},      ['*']={0,4,21,14,21,4,0},
        ['+']={0,4,4,31,4,4,0},     [',']={0,0,0,0,0,4,8},
        ['-']={0,0,0,31,0,0,0},     ['.']={0,0,0,0,0,6,6},
        ['/']={1,1,2,4,8,16,16},    [':']={0,6,6,0,6,6,0},
        [';']={0,6,6,0,6,4,8},      ['<']={2,4,8,16,8,4,2},
        ['=']={0,0,31,0,31,0,0},    ['>']={8,4,2,1,2,4,8},
        ['?']={14,17,1,2,4,0,4},    ['@']={14,17,23,21,23,16,15},
        ['[']={14,8,8,8,8,8,14},    ['\\']={16,16,8,4,2,1,1},
        [']']={14,2,2,2,2,2,14},    ['^']={4,10,17,0,0,0,0},
        ['_']={0,0,0,0,0,0,31},     [96]={8,4,2,0,0,0,0},
        ['{']={3,4,4,8,4,4,3},      ['|']={4,4,4,4,4,4,4},
        ['}']={24,4,4,2,4,4,24},    ['~']={0,0,8,21,2,0,0}
    };
    if(!s||!d_surface||scale<=0||y>=600||y+7LL*scale<=0)return;
    long long left=x;
    while(left<800&&*s){
        unsigned c=(unsigned char)*s++;
        if(c>='a'&&c<='z')c-='a'-'A';
        if(c<32||c>126)c='?';
        if(left+5LL*scale>0){
            for(int j=0;j<7;j++)for(int i=0;i<5;i++)
                if(glyph[c][j]&(16>>i))
                    d_fill(left+(long long)i*scale,y+(long long)j*scale,scale,scale,rgb);
        }
        left+=6LL*scale;
    }
}

static void d_num(int x,int y,int value,unsigned rgb,int scale){
    char digits[12];
    char *p=digits+sizeof(digits);
    *--p=0;
    unsigned n=value<0?0u-(unsigned)value:(unsigned)value;
    do{*--p=(char)('0'+n%10);n/=10;}while(n);
    if(value<0)*--p='-';
    d_text(x,y,p,rgb,scale);
}

static void d_pointer(int x,int y){
    static const unsigned char width[]={1,2,3,4,5,6,7,8,9,10,11,7,8,8,9,9,8};
    for(int i=0;i<17;i++){
        int start=i<11?0:i<13?4:i<15?5:6;
        int n=width[i]-start;
        d_fill((long long)x+start,(long long)y+i,n,1,0x101928);
        if(n>2&&i!=10&&i!=16)
            d_fill((long long)x+start+1,(long long)y+i,n-2,1,0xffffff);
    }
}
#endif
