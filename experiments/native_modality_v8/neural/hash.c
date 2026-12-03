/* RFC 7693 BLAKE2s, unkeyed, four-byte digest used by the frozen request encoder. */
typedef unsigned u32;
static const u32 iv[8] = {
    0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
};
static const unsigned char sigma[10][16] = {
 {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
 {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
 {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
 {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
 {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
 {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
 {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
 {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
 {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
 {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0}
};
static u32 rotate(u32 x,int n){return (x>>n)|(x<<(32-n));}
static void mix(u32 *a,u32 *b,u32 *c,u32 *d,u32 x,u32 y){
    *a+=*b+x;*d=rotate(*d^*a,16);*c+=*d;*b=rotate(*b^*c,12);
    *a+=*b+y;*d=rotate(*d^*a,8);*c+=*d;*b=rotate(*b^*c,7);
}
unsigned v8_hash(const char *text,unsigned n){
    u32 h[8],v[16],m[16],total=0;
    for(int i=0;i<8;i++) h[i]=iv[i];
    h[0]^=0x01010004;
    do{
        unsigned take=n>64?64:n;
        for(int i=0;i<16;i++) m[i]=0;
        for(unsigned i=0;i<take;i++) m[i/4]|=(u32)(unsigned char)text[i]<<(8*(i%4));
        total+=take; text+=take; n-=take;
        for(int i=0;i<8;i++){v[i]=h[i];v[i+8]=iv[i];}
        v[12]^=total;
        if(!n) v[14]=~v[14];
        for(int r=0;r<10;r++){
            const unsigned char *s=sigma[r];
#define MIX(a,b,c,d,i) mix(&v[a],&v[b],&v[c],&v[d],m[s[i]],m[s[(i)+1]])
            MIX(0,4,8,12,0); MIX(1,5,9,13,2); MIX(2,6,10,14,4); MIX(3,7,11,15,6);
            MIX(0,5,10,15,8); MIX(1,6,11,12,10); MIX(2,7,8,13,12); MIX(3,4,9,14,14);
#undef MIX
        }
        for(int i=0;i<8;i++) h[i]^=v[i]^v[i+8];
    }while(n);
    return h[0];
}
