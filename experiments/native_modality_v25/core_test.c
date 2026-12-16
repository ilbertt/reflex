/* Boat host harness for the exact freestanding implementation. */
#include <stdio.h>
#include <string.h>
#include "vm.h"
static unsigned char media[2][65536];
static int generations,failed;
static int live_load(void *dst,int n,int prior){
    if(n>65536||generations<=prior)return 1;
    memcpy(dst,media[prior],n);
    return 0;
}
static int live_save(const void *src,int n){
    if(failed||n>65536)return 1;
    memcpy(media[1],media[0],n);
    memcpy(media[0],src,n);
    generations++;
    return 0;
}
static void live25_diag(int *p){memset(p,0,13*sizeof(int));}
#include "guest/live_core.h"

int main(void){
    int in[4096],out[8192],n;
    while(scanf("%d",&n)==1){
        if(n==-1){live_tick();n=3;in[0]=in[1]=in[2]=0;}
        else if(n==-2){l25_init=l25_tx=l25_sel=l25_undo=l25_month=0;n=3;in[0]=in[1]=in[2]=0;}
        else if(n==-3){failed=!failed;n=3;in[0]=in[1]=in[2]=0;}
        else{
            if(n<=0||n>4096)return 1;
            for(int i=0;i<n;i++)if(scanf("%d",in+i)!=1)return 2;
        }
        int k=live_request(in,n,out);
        for(int i=0;i<k;i++)printf("%d%c",out[i],i+1==k?'\n':' ');
        fflush(stdout);
    }
    return 0;
}
