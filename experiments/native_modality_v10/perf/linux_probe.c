/* Native Linux measurement process. It accepts a mode and ONE human prompt per stdin line.
   The output contains counters, actual predicted rows and complete numerical digests. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "lm.h"
#include "v9.h"
#include "head.h"
#include "perf.h"
static int ids[128],ends[128], objects[48][4];
static float hidden[128*1024], last[1024];
static unsigned long long ns(void){
    struct timespec v;
    clock_gettime(CLOCK_MONOTONIC,&v);
    return (unsigned long long)v.tv_sec*1000000000ull+v.tv_nsec;
}
int main(int argc,char **argv){
    if(argc!=2 || (strcmp(argv[1],"cold") && strcmp(argv[1],"reuse")))return 2;
    lm_reuse(!strcmp(argv[1],"reuse"));
    char text[1026];
    while(fgets(text,sizeof(text),stdin)){
        text[strcspn(text,"\r\n")]=0;
        if(!*text){lm_clear_cache();continue;}
        unsigned long long t0=ns();
        int n=lm_encode(text,ids,128);
        if(n<1||n>128||lm_dim()>1024)return 3;
        for(int i=0;i<n;i++)ends[i]=lm_offset(i);
        unsigned long long t1=ns();
        if(lm_forward(ids,n,last,hidden))return 4;
        unsigned long long t2=ns();
        int count=v9_objects(text,objects,48),state[5]={0},rows[2][3];
        if(count<0)return 5;
        int nr=v9_score(hidden,n,lm_dim(),ends,&objects[0][0],count,state,0,rows);
        unsigned long long t3=ns(),c[V10_COUNTERS],hash[6];
        lm_profile(c);lm_digest(hash);
        printf("{\"ids\":[");
        for(int i=0;i<n;i++)printf("%s%d",i?",":"",ids[i]);
        printf("],\"objects\":[");
        for(int i=0;i<count;i++)printf("%s[%d,%d,%d,%d]",i?",":"",objects[i][0],objects[i][1],objects[i][2],objects[i][3]);
        printf("],\"rows\":[");
        for(int i=0;i<nr;i++)printf("%s[%d,%d,%d]",i?",":"",rows[i][0],rows[i][1],rows[i][2]);
        printf("],\"counters\":[");
        for(int i=0;i<V10_COUNTERS;i++)printf("%s%llu",i?",":"",c[i]);
        printf("],\"digest\":[");
        for(int i=0;i<6;i++)printf("%s%llu",i?",":"",hash[i]);
        printf("],\"encode_ns\":%llu,\"forward_ns\":%llu,\"head_with_catalog_ns\":%llu,\"wall_ns\":%llu}\n",
               t1-t0,t2-t1,t3-t2,t3-t0);
    }
    return 0;
}
