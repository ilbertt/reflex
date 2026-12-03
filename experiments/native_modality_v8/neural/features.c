/* Three independent lexical contracts match v4.request_features, v6.words
   and v7.observed_numbers on bounded ASCII terminal inputs. */
#include "internal.h"
struct term {const char *p; int n;};
enum lexer { REQUEST, LOCAL, QUANTITY };
float v8_tokens[WORD_LIMIT][128], v8_sentence[1024];
float v8_number_features[NUMBER_LIMIT][2049];
int v8_ntokens, v8_numbers[NUMBER_LIMIT], v8_nnumbers;
static char lower[V8_INPUT+1], key[2*V8_INPUT+16], window[V8_INPUT+16];
static struct term tokens[V8_INPUT];
static int digit(char c){return c>='0'&&c<='9';}
static int letter(char c){return c>='a'&&c<='z';}
static int space(char c){return c==' '||(c>='\t'&&c<='\r');}
static int word(char c){return letter(c)||digit(c)||c=='_';}
static int next(const char **cursor, enum lexer mode,struct term *out){
    const char *p=*cursor;
    while(*p && (space(*p)||(mode!=REQUEST&&*p=='_')))p++;
    if(!*p){*cursor=p;return 0;}
    const char *s=p++;
    if(mode==REQUEST && word(*s)){while(word(*p))p++;}
    else if(mode!=REQUEST && letter(*s)){while(letter(*p))p++;}
    else if(mode!=REQUEST && digit(*s)){
        while(digit(*p))p++;
        if(mode==QUANTITY && *p=='.' && digit(p[1])){
            p+=2;while(digit(*p))p++;
        }
    }
    out->p=s;out->n=(int)(p-s);*cursor=p;return 1;
}
static void copy(char *d,const char *s,int n){for(int i=0;i<n;i++)d[i]=s[i];}
static void trigrams(float *values,int width,struct term t,int prefix,float weight){
    char tri[5]={'c','/',0,0,0};
    for(int i=0;i<t.n;i++){
        tri[2]=i==0?'^':t.p[i-1];tri[3]=t.p[i];tri[4]=i+1==t.n?'$':t.p[i+1];
        values[v8_hash(tri+(prefix?0:2),prefix?5:3)%(unsigned)width]+=weight;
    }
}
static void sentence(const char *src,float *values){
    for(int i=0;i<1024;i++) values[i]=0;
    struct term prev={0,0},t;
    while(next(&src,REQUEST,&t)){
        key[0]='w';key[1]='/';copy(key+2,t.p,t.n);
        values[v8_hash(key,t.n+2)%1024]+=2;
        if(prev.n){
            key[0]='b';copy(key+2,prev.p,prev.n);key[2+prev.n]='/';
            copy(key+3+prev.n,t.p,t.n);
            values[v8_hash(key,3+prev.n+t.n)%1024]+=1;
        }
        trigrams(values,1024,t,1,.35f);
        prev=t;
    }
    normalize(values,1024,1,1);
}
static int equal(struct term t,const char *word){
    int i=0;while(i<t.n && word[i] && t.p[i]==word[i])i++;
    return i==t.n&&!word[i];
}
static int quantity(struct term t,struct term unit){
    if(!digit(t.p[0]))return -1;
    int seconds=equal(unit,"s")||equal(unit,"sec")||equal(unit,"secs")||equal(unit,"second")||equal(unit,"seconds");
    int n=0,fraction=0,point=0;
    for(int i=0;i<t.n;i++){
        char c=t.p[i];
        if(c=='.'){point=1;continue;}
        if(point && fraction>=(seconds?3:0)){
            if(c!='0') return -1;
        }else{
            n=n*10+c-'0';
            if(n>65535)return -1;
            if(point)fraction++;
        }
    }
    if(seconds)while(fraction++<3){
        n*=10;if(n>65535)return -1;
    }
    return n;
}
static void side(int start,int end,float *out){
    int len=0;
    for(int i=start;i<end;i++){
        if(i>start)window[len++]=' ';
        copy(window+len,tokens[i].p,tokens[i].n);len+=tokens[i].n;
    }
    window[len]=0;sentence(window,out);
}
int v8_encode(const char *text){
    int len=0;
    while(text[len]){
        char c=text[len];
        if(len>=V8_INPUT)return 2;
        if((unsigned char)c>126||((unsigned char)c<32&&!space(c)))return 1;
        lower[len++]=(c>='A'&&c<='Z')?(char)(c+32):c;
    }
    lower[len]=0;sentence(lower,v8_sentence);
    const char *p=lower;struct term token;
    v8_ntokens=0;
    while(v8_ntokens<WORD_LIMIT && next(&p,LOCAL,&token)){
        float *row=v8_tokens[v8_ntokens++];
        for(int i=0;i<128;i++)row[i]=0;
        row[v8_hash(token.p,token.n)%128]=2;
        trigrams(row,128,token,0,.5f);normalize(row,128,1,1);
    }
    if(!v8_ntokens){v8_ntokens=1;for(int i=0;i<128;i++)v8_tokens[0][i]=0;}
    p=lower;int count=0;
    while(next(&p,QUANTITY,&token))tokens[count++]=token;
    v8_nnumbers=0;
    struct term empty={"",0};
    for(int i=0;i<count;i++){
        int n=quantity(tokens[i],i+1<count?tokens[i+1]:empty);
        if(n<0)continue;
        if(v8_nnumbers>=NUMBER_LIMIT)return 2;
        int idx=v8_nnumbers++;
        v8_numbers[idx]=n;
        side(i>6?i-6:0,i,v8_number_features[idx]);
        side(i+1,i+6<count?i+6:count,v8_number_features[idx]+1024);
        v8_number_features[idx][2048]=1;
    }
    return 0;
}
