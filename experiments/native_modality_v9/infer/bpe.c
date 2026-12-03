#include "lm.h"
#include "lm_layout.h"

enum { TEXT_LIMIT=1024 };
typedef unsigned u32;
struct pair {u32 left,right,rank,result;};
struct added {u32 id,n;char text[64];};
static int ends[TEXT_LIMIT];

static int length(const char *s) {
    int i=0;
    for (;s[i];i++) if(i>=TEXT_LIMIT || (unsigned char)s[i]<32 || (unsigned char)s[i]>126) return -1;
    return i;
}
static int digit(char c) { return c>='0'&&c<='9'; }
static int letter(char c) { return (c>='a'&&c<='z')||(c>='A'&&c<='Z'); }
static char lower(char c) { return c>='A'&&c<='Z' ? (char)(c+32) : c; }
static int contraction(const char *s,int left) {
    static const char *const parts[]={"'s","'t","'re","'ve","'m","'ll","'d"};
    for(int k=0;k<7;k++){
        int i=0;
        while(i<left&&parts[k][i]&&parts[k][i]==(LM_QWEN?lower(s[i]):s[i]))i++;
        if(!parts[k][i])return i;
    }
    return 0;
}
static int piece(const char *s,int n) {
    int i=0;
    if(s[0]=='\'' && (i=contraction(s,n)))return i;
    i=0;
    if(digit(s[0]))return 1;
    if(s[0]==' '){
        while(i<n && s[i]==' ')i++;
        if(i==n || (!LM_QWEN && digit(s[i])))return i;
        if(i>1)return i-1;
        if(LM_QWEN && digit(s[i]))return i;
        // A single leading space is part of the next word or punctuation span.
    } else if(LM_QWEN && !letter(s[0]) && n>1 && letter(s[1]))i=1;
    if(letter(s[i])) {while(i<n&&letter(s[i]))i++;return i;}
    while(i<n&&!letter(s[i])&&!digit(s[i])&&s[i]!=' ')i++;
    return i;
}
static const struct pair *lookup(const struct pair *table,int n,unsigned a,unsigned b) {
    int lo=0,hi=n;
    while(lo<hi){
        int m=lo+(hi-lo)/2;
        if(table[m].left==a && table[m].right==b)return table+m;
        if(table[m].left<a || (table[m].left==a && table[m].right<b))lo=m+1;
        else hi=m;
    }
    return 0;
}
static int segment(const char *s,int n,int off,int *out,int cap) {
    const u32 *hdr=(const u32*)lm_vocab;
    const struct pair *table=(const struct pair*)(hdr+260);
    int tok[TEXT_LIMIT],tail[TEXT_LIMIT];
    for(int i=0;i<n;i++){tok[i]=(int)hdr[4+(unsigned char)s[i]];tail[i]=off+i+1;}
    while(n>1){
        const struct pair *best=0;
        int idx=0;
        for(int i=0;i+1<n;i++){
            const struct pair *p=lookup(table,(int)hdr[1],(unsigned)tok[i],(unsigned)tok[i+1]);
            if(p && (!best || p->rank<best->rank)){best=p;idx=i;}
        }
        if(!best)break;
        tok[idx]=(int)best->result;tail[idx]=tail[idx+1];
        for(int j=idx+1;j<n-1;j++){tok[j]=tok[j+1];tail[j]=tail[j+1];}
        n--;
    }
    if(n>cap)return -1;
    for(int i=0;i<n;i++){out[i]=tok[i];ends[off+i]=tail[i];}
    return n;
}
int lm_offset(int position){return position>=0&&position<TEXT_LIMIT?ends[position]:-1;}
int lm_encode(const char *text,int *ids,int cap){
    const u32 *hdr=(const u32*)lm_vocab;
    if(!text||!ids||cap<=0||hdr[0]!=0x39455042)return -1;
    const struct pair *pairs=(const struct pair*)(hdr+260);
    const struct added *added=(const struct added*)(pairs+hdr[1]);
    int n=length(text),nr=0,offsets[TEXT_LIMIT];
    if(n<1)return -1;
    int special_at[TEXT_LIMIT+1];
    // Honor existing public added-token boundaries before ordinary regex/BPE segmentation.
    for(int i=0;i<n;i++){
        special_at[i]=-1;
        for(unsigned j=0;j<hdr[2];j++){
            if(text[i]!=added[j].text[0] || added[j].n>(unsigned)(n-i))continue;
            unsigned k=1;while(k<added[j].n && text[i+k]==added[j].text[k])k++;
            if(k==added[j].n){special_at[i]=(int)j;break;}
        }
    }
    for(int i=0;i<n;){
        if(nr>=cap || nr>=LM_CONTEXT)return -1;
        if(special_at[i]>=0){
            const struct added *a=added+special_at[i];
            ids[nr]=(int)a->id;i+=(int)a->n;offsets[nr++]=i;continue;
        }
        int end=i+1;while(end<n&&special_at[end]<0)end++;
        int len=piece(text+i,end-i);
        if(len<=0 || len>end-i)return -1;
        int count=segment(text+i,len,i,ids+nr,cap-nr);
        if(count<1 || nr+count>LM_CONTEXT)return -1;
        for(int j=0;j<count;j++)offsets[nr+j]=ends[i+j];
        nr+=count;i+=len;
    }
    for(int i=0;i<nr;i++)ends[i]=offsets[i];
    return nr;
}
