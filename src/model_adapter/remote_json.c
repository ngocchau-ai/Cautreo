#include "model_adapter/remote_json.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 64u

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jkind;
typedef struct jval jval;
typedef struct { char *key; jval *value; } jmember;
struct jval {
    jkind kind;
    union {
        struct { char *p; size_t n; } str;
        struct { jval **v; size_t n; } arr;
        struct { jmember *v; size_t n; } obj;
    } u;
};
typedef struct { const unsigned char *p, *end; size_t depth; } parser;

static void drop(jval *v) {
    size_t i;
    if (!v) return;
    if (v->kind == J_STR) free(v->u.str.p);
    else if (v->kind == J_ARR) {
        for (i = 0; i < v->u.arr.n; ++i) drop(v->u.arr.v[i]);
        free(v->u.arr.v);
    } else if (v->kind == J_OBJ) {
        for (i = 0; i < v->u.obj.n; ++i) {
            free(v->u.obj.v[i].key);
            drop(v->u.obj.v[i].value);
        }
        free(v->u.obj.v);
    }
    free(v);
}
static void ws(parser *p) { while (p->p < p->end && (*p->p==' '||*p->p=='\t'||*p->p=='\r'||*p->p=='\n')) ++p->p; }
static int hex4(const unsigned char *s, uint32_t *x) {
    unsigned i; uint32_t v=0;
    for(i=0;i<4;i++){unsigned c=s[i],d;if(c>='0'&&c<='9')d=c-'0';else if(c>='a'&&c<='f')d=c-'a'+10;else if(c>='A'&&c<='F')d=c-'A'+10;else return 0;v=v*16+d;}*x=v;return 1;
}
static int put_utf8(char *o,size_t *n,uint32_t c){
    if(!c)return 0;
    if(c<=0x7f)o[(*n)++]=(char)c;
    else if(c<=0x7ff){o[(*n)++]=(char)(0xc0|(c>>6));o[(*n)++]=(char)(0x80|(c&63));}
    else if(c<=0xffff){o[(*n)++]=(char)(0xe0|(c>>12));o[(*n)++]=(char)(0x80|((c>>6)&63));o[(*n)++]=(char)(0x80|(c&63));}
    else if(c<=0x10ffff){o[(*n)++]=(char)(0xf0|(c>>18));o[(*n)++]=(char)(0x80|((c>>12)&63));o[(*n)++]=(char)(0x80|((c>>6)&63));o[(*n)++]=(char)(0x80|(c&63));}
    else return 0;
    return 1;
}
static int raw_utf8(const unsigned char **sp,const unsigned char *end,char *o,size_t *n){
    const unsigned char*s=*sp;unsigned c=*s++,need,i;uint32_t v;
    if(c<0x80){if(c<0x20)return 0;o[(*n)++]=(char)c;*sp=s;return 1;}
    if(c>=0xc2&&c<=0xdf){need=1;v=c&31;}else if(c>=0xe0&&c<=0xef){need=2;v=c&15;}else if(c>=0xf0&&c<=0xf4){need=3;v=c&7;}else return 0;
    if((size_t)(end-s)<need)return 0;
    for(i=0;i<need;i++){if((s[i]&0xc0)!=0x80)return 0;v=(v<<6)|(s[i]&63);}
    if((need==2&&v<0x800)||(need==3&&v<0x10000)||v>0x10ffff||(v>=0xd800&&v<=0xdfff))return 0;
    memcpy(o+*n,*sp,need+1);*n+=need+1;*sp=s+need;return 1;
}
static char *string(parser*p,size_t*outn){
    char*out;size_t n=0,cap=(size_t)(p->end-p->p)+1;
    if(p->p==p->end||*p->p++!='"')return NULL;
    out=(char*)malloc(cap);if(!out)return NULL;
    while(p->p<p->end&&*p->p!='"'){
        unsigned c=*p->p++;
        if(c=='\\'){
            uint32_t u,lo;
            if(p->p==p->end){free(out);return NULL;}c=*p->p++;
            if(c=='"'||c=='\\'||c=='/')out[n++]=(char)c;
            else if(c=='b')out[n++]='\b';else if(c=='f')out[n++]='\f';else if(c=='n')out[n++]='\n';else if(c=='r')out[n++]='\r';else if(c=='t')out[n++]='\t';
            else if(c=='u'){
                if((size_t)(p->end-p->p)<4||!hex4(p->p,&u)){free(out);return NULL;}p->p+=4;
                if(u>=0xd800&&u<=0xdbff){if((size_t)(p->end-p->p)<6||p->p[0]!='\\'||p->p[1]!='u'||!hex4(p->p+2,&lo)||lo<0xdc00||lo>0xdfff){free(out);return NULL;}p->p+=6;u=0x10000+((u-0xd800)<<10)+(lo-0xdc00);}
                else if(u>=0xdc00&&u<=0xdfff){free(out);return NULL;}
                if(!put_utf8(out,&n,u)){free(out);return NULL;}
            }else{free(out);return NULL;}
        }else{--p->p;if(!raw_utf8(&p->p,p->end,out,&n)){free(out);return NULL;}}
    }
    if(p->p==p->end){free(out);return NULL;}++p->p;out[n]=0;*outn=n;return out;
}
static jval *value(parser*p);
static jval *array(parser*p){
    jval*r=calloc(1,sizeof(*r));if(!r)return NULL;r->kind=J_ARR;++p->p;ws(p);if(p->p<p->end&&*p->p==']'){++p->p;return r;}
    for(;;){jval*x; jval**nv;if(!(x=value(p))){drop(r);return NULL;}nv=realloc(r->u.arr.v,(r->u.arr.n+1)*sizeof(*nv));if(!nv){drop(x);drop(r);return NULL;}r->u.arr.v=nv;r->u.arr.v[r->u.arr.n++]=x;ws(p);if(p->p==p->end){drop(r);return NULL;}if(*p->p==']'){++p->p;return r;}if(*p->p++!=','){drop(r);return NULL;}ws(p);}
}
static jval *object(parser*p){
    jval*r=calloc(1,sizeof(*r));if(!r)return NULL;r->kind=J_OBJ;++p->p;ws(p);if(p->p<p->end&&*p->p=='}'){++p->p;return r;}
    for(;;){char*k;size_t kn,i;jval*x;jmember*nv;if(!(k=string(p,&kn))){drop(r);return NULL;}for(i=0;i<r->u.obj.n;i++)if(strlen(r->u.obj.v[i].key)==kn&&!memcmp(r->u.obj.v[i].key,k,kn)){free(k);drop(r);return NULL;}ws(p);if(p->p==p->end||*p->p++!=':'){free(k);drop(r);return NULL;}ws(p);if(!(x=value(p))){free(k);drop(r);return NULL;}nv=realloc(r->u.obj.v,(r->u.obj.n+1)*sizeof(*nv));if(!nv){free(k);drop(x);drop(r);return NULL;}r->u.obj.v=nv;r->u.obj.v[r->u.obj.n].key=k;r->u.obj.v[r->u.obj.n++].value=x;ws(p);if(p->p==p->end){drop(r);return NULL;}if(*p->p=='}'){++p->p;return r;}if(*p->p++!=','){drop(r);return NULL;}ws(p);}
}
static int number(parser*p){
    const unsigned char*s=p->p;if(s<p->end&&*s=='-')s++;if(s==p->end)return 0;if(*s=='0')s++;else{if(*s<'1'||*s>'9')return 0;do{s++;}while(s<p->end&&*s>='0'&&*s<='9');}if(s<p->end&&*s=='.'){if(++s==p->end||*s<'0'||*s>'9')return 0;do{s++;}while(s<p->end&&*s>='0'&&*s<='9');}if(s<p->end&&(*s=='e'||*s=='E')){s++;if(s<p->end&&(*s=='+'||*s=='-'))s++;if(s==p->end||*s<'0'||*s>'9')return 0;do{s++;}while(s<p->end&&*s>='0'&&*s<='9');}p->p=s;return 1;
}
static jval *value(parser*p){
    jval*r;size_t n;ws(p);if(p->depth++>=JSON_MAX_DEPTH)return NULL;
    if(p->p<p->end&&*p->p=='{')r=object(p);else if(p->p<p->end&&*p->p=='[')r=array(p);else if(p->p<p->end&&*p->p=='"'){r=calloc(1,sizeof(*r));if(r){r->kind=J_STR;if(!(r->u.str.p=string(p,&n))){free(r);r=NULL;}else r->u.str.n=n;}}
    else{const unsigned char*s=p->p;jkind k=J_NULL;if((size_t)(p->end-s)>=4&&!memcmp(s,"null",4)){p->p+=4;k=J_NULL;}else if((size_t)(p->end-s)>=4&&!memcmp(s,"true",4)){p->p+=4;k=J_BOOL;}else if((size_t)(p->end-s)>=5&&!memcmp(s,"false",5)){p->p+=5;k=J_BOOL;}else if(number(p))k=J_NUM;else{p->depth--;return NULL;}r=calloc(1,sizeof(*r));if(r)r->kind=k;}
    p->depth--;return r;
}
static jval *parse(const char*j,size_t n){parser p={(const unsigned char*)j,(const unsigned char*)j+n,0};jval*r;if(!j||!n)return NULL;r=value(&p);ws(&p);if(!r||p.p!=p.end){drop(r);return NULL;}return r;}
static jval *field(jval*o,const char*k){size_t i;if(!o||o->kind!=J_OBJ)return NULL;for(i=0;i<o->u.obj.n;i++)if(!strcmp(o->u.obj.v[i].key,k))return o->u.obj.v[i].value;return NULL;}
static int seq(jval*s,const char*x){return s&&s->kind==J_STR&&s->u.str.n==strlen(x)&&!memcmp(s->u.str.p,x,s->u.str.n);}
bool ct_remote_json_openai_models_has_id(const char*j,size_t n,const char*id){
    jval*r=parse(j,n),*data;size_t i;int ok=0;if(!r||!id||!seq(field(r,"object"),"list")||(data=field(r,"data"))==NULL||data->kind!=J_ARR)goto done;
    for(i=0;i<data->u.arr.n;i++){jval*x=field(data->u.arr.v[i],"id");if(seq(x,id)){ok=1;break;}}done:drop(r);return ok!=0;
}
static char *content(jval*r,int openai,size_t*outn){jval*m,*c,*t;char*out;if(!outn)return NULL;if(openai){jval*a=field(r,"choices");if(!a||a->kind!=J_ARR||!a->u.arr.n)return NULL;m=field(a->u.arr.v[0],"message");}else m=field(r,"message");c=field(m,"content");t=field(m,"thinking");if((!c||c->kind!=J_STR||!c->u.str.n)&&t&&t->kind==J_STR&&t->u.str.n){c=t;}if(!c||c->kind!=J_STR)return NULL;out=malloc(c->u.str.n+1);if(!out)return NULL;memcpy(out,c->u.str.p,c->u.str.n+1);*outn=c->u.str.n;return out;}
char *ct_remote_json_openai_chat_content(const char*j,size_t n,size_t*outn){jval*r=parse(j,n);char*out=r?content(r,1,outn):NULL;drop(r);return out;}
char *ct_remote_json_ollama_chat_content(const char*j,size_t n,size_t*outn){jval*r=parse(j,n);char*out=r?content(r,0,outn):NULL;drop(r);return out;}
