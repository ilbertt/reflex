#ifndef READOUT16_H
#define READOUT16_H
#include "scan.h"
#include "weights.h"
static int token16(int c){return (c>='a'&&c<='z')||(c>='0'&&c<='9');}
static int fold16(int c){return c>='A'&&c<='Z'?c+32:c;}
static void logits16(const char *s,int *v){
    for(int i=0;i<17;i++)v[i]=0;
    unsigned hashes[3]={0};int n=0;
    while(*s){
        if(!token16(fold16(*s))){s++;continue;}
        if(n<3)n++;
        for(int i=n-1;i>0;i--)hashes[i]=(hashes[i-1]^32u)*16777619u;
        hashes[0]=2166136261u;
        while(token16(fold16(*s))){
            unsigned c=fold16(*s++);
            for(int i=0;i<n;i++)hashes[i]=(hashes[i]^c)*16777619u;
        }
        for(int i=0;i<n;i++){
            int lo=0,hi=sizeof(model16)/sizeof(*model16);
            while(lo<hi){
                int mid=(lo+hi)/2;
                if(model16[mid].key<hashes[i])lo=mid+1;
                else if(model16[mid].key>hashes[i])hi=mid;
                else{
                    for(int j=0;j<17;j++)v[j]+=model16[mid].weight[j];
                    break;
                }
            }
        }
    }
}
static void predict16(const char *s,int *d){
    int v[17];logits16(s,v);
    int offsets[]={0,4,9,12,14,17};
    for(int i=0;i<5;i++){
        int best=offsets[i];
        for(int j=best+1;j<offsets[i+1];j++)if(v[j]>v[best])best=j;
        d[i]=best-offsets[i];
    }
}
#endif
