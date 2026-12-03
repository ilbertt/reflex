/* Lexical input capabilities. No action or application intent is inferred here. */
#include "v9.h"
#define INPUT_BYTES 2048
struct part {int a,b;};
struct name {const char *name; int type,value;};
static const struct name names[]={
    {"interactive",V9_CLASS,1},{"image",V9_CLASS,2},{"images",V9_CLASS,2},{"indexing",V9_CLASS,3},{"index",V9_CLASS,3},
    {"arrival",V9_EVENTREF,1},{"arrivals",V9_EVENTREF,1},{"timer",V9_EVENTREF,2},{"completion",V9_EVENTREF,3},{"completions",V9_EVENTREF,3},
    {"failure",V9_EVENTREF,4},{"failures",V9_EVENTREF,4},{"input",V9_EVENTREF,5},{"resource change",V9_EVENTREF,6},{"capacity change",V9_EVENTREF,6},
    {"cancel",V9_EVENTREF,7},{"cancelled",V9_EVENTREF,7},{"cancellation",V9_EVENTREF,7},
    {"priority",V9_FIELD,0},{"preferred class",V9_FIELD,0},{"batch floor",V9_FIELD,1},{"batch duration",V9_FIELD,1},
    {"batch delay",V9_FIELD,1},{"batch",V9_FIELD,1},{"batching floor",V9_FIELD,1},{"deadline",V9_FIELD,2},{"maximum wait",V9_FIELD,2},
    {"maximum age",V9_FIELD,2},{"cutoff",V9_FIELD,2},{"threshold",V9_FIELD,3},{"resource cap",V9_FIELD,3},{"subscription",V9_FIELD,4}
};
static int digit(char c){return c>='0'&&c<='9';}
static char lower(char c){return c>='A'&&c<='Z'?(char)(c+32):c;}
static int letter(char c){return lower(c)>='a'&&lower(c)<='z';}
static int ws(char c){return c==' '||c=='\t'||c=='\r'||c=='\n';}
static int eq(const char *s,struct part t,const char *q){
    int i=t.a;
    while(i<t.b && *q && lower(s[i])==*q){i++;q++;}
    return i==t.b && !*q;
}
static int tokens(const char *s,struct part *p){
    int n=0,i=0;
    while(s[i]){
        if(i>=INPUT_BYTES || (unsigned char)s[i]>126)return -1;
        if(ws(s[i])){i++;continue;}
        int start=i++;
        if(digit(s[start])){
            while(digit(s[i]) && i<INPUT_BYTES)i++;
            if(s[i]=='.' && digit(s[i+1])){i++;while(digit(s[i])&&i<INPUT_BYTES)i++;}
        }else if(letter(s[start])){
            while(letter(s[i]) && i<INPUT_BYTES)i++;
        }
        if(i>INPUT_BYTES || n>=INPUT_BYTES)return -1;
        p[n++]=(struct part){start,i};
    }
    return n;
}
static int small(const char *s,struct part t){
    static const char *words[]={"zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"};
    for(int i=0;i<28;i++)if(eq(s,t,words[i]))return i<20?i:20+(i-20)*10;
    return -1;
}
static int spelled(const char *s,const struct part *p,int n,int from,long long *value){
    int i=from,seen=0,last=-1,consumed=i;
    long long group=0,total=0;
    while(i<n){
        int w=small(s,p[i]);
        if(w>=0){
            if(last>=0 && !(last>=20 && w>0 && w<10))break;
            group+=w;seen=1;last=w;
        }else if(seen && last>0 && last<10 && eq(s,p[i],"hundred")){
            group*=100;last=-1;
        }else if(seen && group>0 && eq(s,p[i],"thousand")){
            if(total)break;
            total=group*1000;group=0;last=-1;
        }else break;
        consumed=++i;
        if(i<n-1 && (eq(s,p[i],"-")||eq(s,p[i],"and")) && small(s,p[i+1])>=0 &&
           (last<0 || (last>=20 && small(s,p[i+1])>0 && small(s,p[i+1])<10)))i++;
    }
    *value=total+group;
    return consumed;
}
static int decimal(const char *s,struct part t,long long *v,long long *div){
    int frac=0;
    *v=0;*div=1;
    for(int j=t.a;j<t.b;j++){
        char c=s[j];
        if(c=='.'){frac=1;continue;}
        if(frac && *div==1000000){if(c!='0')return -1;continue;}
        if(*v>2147483648000000LL)return -1;
        *v=*v*10+c-'0';
        if(frac)*div*=10;
    }
    return 0;
}
static int unit(const char *s,struct part t,int *type){
    const struct name units[]={{"ms",2,1000},{"millisecond",2,1000},{"milliseconds",2,1000},
        {"s",2,1000000},{"sec",2,1000000},{"secs",2,1000000},{"second",2,1000000},{"seconds",2,1000000},
        {"min",2,60000000},{"minute",2,60000000},{"minutes",2,60000000},
        {"us",2,1},{"microsecond",2,1},{"microseconds",2,1},{"mib",7,1}};
    for(unsigned i=0;i<sizeof(units)/sizeof(*units);i++)if(eq(s,t,units[i].name)){*type=units[i].type;return units[i].value;}
    return 0;
}
static int put(int out[][4],int *n,int cap,int kind,int val,int a,int b){
    if(*n>=cap)return -1;
    int *r=out[(*n)++]; r[0]=kind;r[1]=val;r[2]=a;r[3]=b;return 0;
}
int v9_objects(const char *s,int out[][4],int cap){
    if(!s||!out||cap<1||cap>V9_MAX_OBJECTS)return -1;
    struct part p[INPUT_BYTES];
    int total=tokens(s,p),n=0;
    if(total<0)return -1;
    for(int i=0;i<total;){
        int start=i,sign=1,t=V9_INT;
        int prefix=eq(s,p[i],"-")||eq(s,p[i],"minus")||eq(s,p[i],"negative")||eq(s,p[i],"+")||eq(s,p[i],"plus");
        if(prefix && i+1<total && (digit(s[p[i+1].a])||small(s,p[i+1])>=0)){
            sign=(eq(s,p[i],"+")||eq(s,p[i],"plus"))?1:-1;i++;
        }
        long long val=0,div=1;
        int end=i;
        if(digit(s[p[i].a])){
            if(decimal(s,p[i],&val,&div))return -2;
            end=i+1;
        }else if(small(s,p[i])>=0)end=spelled(s,p,total,i,&val);
        if(end>i){
            int factor=end<total?unit(s,p[end],&t):0;
            if(factor)end++;else factor=1;
            // Reduce the scale before multiplication to preserve checked signed arithmetic.
            long long divisor=div,mult=factor;
            while(divisor%10==0 && mult%10==0){divisor/=10;mult/=10;}
            if(val%divisor || val/divisor>9223372036854775807LL/mult)return -2;
            val=val/divisor*mult;
            if(t==V9_MS){if(val%1000)t=V9_US;else val/=1000;}
            val*=sign;
            if(val<(-2147483647LL-1)||val>2147483647LL)return -2;
            if(start>0 && eq(s,p[start-1],"policy"))t=V9_POLICY;
            if(put(out,&n,cap,t,(int)val,p[start].a,p[end-1].b))return -3;
            i=end;continue;
        }
        int match=-1,after=i;
        for(unsigned j=0;j<sizeof(names)/sizeof(*names);j++){
            int b=p[i].a,k=0;
            while(names[j].name[k] && lower(s[b])==names[j].name[k]){b++;k++;}
            if(names[j].name[k]||letter(s[b])||digit(s[b]))continue;
            int k2=i;while(k2<total&&p[k2].b<=b)k2++;
            if(k2>after){match=(int)j;after=k2;}
        }
        if(match>=0){
            if(put(out,&n,cap,names[match].type,names[match].value,p[i].a,p[after-1].b))return -3;
            i=after;
        }else i++;
    }
    for(int type=V9_CLASS;type<=V9_POLICY;type++){
        int lo=type==V9_FIELD?0:1,hi=type==V9_CLASS?3:type==V9_EVENTREF?7:type==V9_FIELD?4:1;
        for(int v=lo;v<=hi;v++){
            int found=0;
            for(int j=0;j<n;j++)if(out[j][0]==type&&out[j][1]==v){found=1;break;}
            if(!found && put(out,&n,cap,type,v,-1,-1))return -3;
        }
    }
    return n;
}
