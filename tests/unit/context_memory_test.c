#include "context_memory/context_memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(x,n) do { if(x) printf("  PASS %s\n",n); else { printf("  FAIL %s\n",n); failures++; } } while(0)

static ct_memory_put_t fact(const char *id, const char *content, size_t len,
                            uint64_t now, uint64_t expires) {
    ct_memory_put_t p={0};p.id=id;p.kind=CT_MEMORY_HARD_FACT;p.content=content;
    p.content_len=len;p.created_at_ms=now;p.expires_at_ms=expires;
    p.provenance.message_id="msg-17";p.provenance.tool_call_id="tool-9";
    p.provenance.source_offset=41;p.provenance.source_length=len==SIZE_MAX?strlen(content):len;
    p.provenance.source_hash="sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";return p;
}

int main(void) {
    const char *path="build/context_memory_test.log";
    const char *none_path="build/context_memory_none.log";
    remove(path);remove(none_path);
    ct_memory_options_t o={CT_MEMORY_PERSIST_COLD_LOG,path,8};
    ct_context_memory_t*m=NULL;CHECK(ct_context_memory_open(&o,&m)==CT_MEMORY_OK,"open cold log");

    const char exact[]="limit=15 tok/s\npath=C:\\models\\q4.gguf\ncode: x[2] != 7";
    ct_memory_put_t p=fact("fact-speed",exact,sizeof(exact)-1,100,0);uint64_t v=0;
    CHECK(ct_context_memory_put(m,&p,0,&v)==CT_MEMORY_OK&&v==1,"append typed hard fact v1");
    const ct_memory_item_t*x=ct_context_memory_get(m,"fact-speed",100);
    CHECK(x&&x->content_len==sizeof(exact)-1&&!memcmp(x->content,exact,sizeof(exact)-1),"code number and path preserved byte-exact");
    CHECK(x&&!strcmp(x->message_id,"msg-17")&&!strcmp(x->tool_call_id,"tool-9")&&x->source_offset==41&&x->source_length==sizeof(exact)-1&&!strcmp(x->source_hash,"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),"exact provenance retained");

    ct_memory_put_t changed=fact("fact-speed","limit=20 tok/s",SIZE_MAX,200,0);
    CHECK(ct_context_memory_put(m,&changed,0,NULL)==CT_MEMORY_CONFLICT,"stale contradictory update rejected");
    CHECK(ct_context_memory_put(m,&changed,1,&v)==CT_MEMORY_OK&&v==2,"explicit version update accepted");
    x=ct_context_memory_get(m,"fact-speed",200);CHECK(x&&x->version==2&&!strcmp(x->content,"limit=20 tok/s"),"latest version replaces prior value");

    ct_memory_put_t ttl=fact("temp","expires soon",SIZE_MAX,300,350);
    CHECK(ct_context_memory_put(m,&ttl,0,NULL)==CT_MEMORY_OK,"TTL item stored");
    CHECK(ct_context_memory_get(m,"temp",349)!=NULL&&ct_context_memory_get(m,"temp",350)==NULL,"TTL boundary enforced");
    const ct_memory_item_t*hits[2]={0};
    CHECK(ct_context_memory_retrieve(m,"limit tok",300,hits,2)==1&&!strcmp(hits[0]->id,"fact-speed"),"bounded deterministic lexical baseline");
    CHECK(ct_context_memory_checkpoint(m)==CT_MEMORY_OK,"checkpoint flushes append log");ct_context_memory_close(m);

    m=NULL;CHECK(ct_context_memory_open(&o,&m)==CT_MEMORY_OK,"restart replays valid checksummed log");
    x=ct_context_memory_get(m,"fact-speed",400);CHECK(x&&x->version==2&&!strcmp(x->content,"limit=20 tok/s"),"restart retains latest version");
    CHECK(ct_context_memory_delete(m,"fact-speed",1,500)==CT_MEMORY_CONFLICT,"stale delete rejected");
    CHECK(ct_context_memory_delete(m,"fact-speed",2,500)==CT_MEMORY_OK&&ct_context_memory_get(m,"fact-speed",500)==NULL,"versioned tombstone hides item");
    ct_context_memory_close(m);

    FILE*f=fopen(path,"r+b");CHECK(f!=NULL,"open log for corruption fixture");
    if(f){fseek(f,-1,SEEK_END);int c=fgetc(f);fseek(f,-1,SEEK_END);fputc(c^0x55,f);fclose(f);}
    m=NULL;CHECK(ct_context_memory_open(&o,&m)==CT_MEMORY_CORRUPT&&m==NULL,"checksum corruption fails closed on restart");
    f=fopen(path,"wb");CHECK(f!=NULL,"open truncation fixture");
    if(f){CHECK(fwrite("CTM1BAD",1,7,f)==7,"write truncated header");fclose(f);}
    m=NULL;CHECK(ct_context_memory_open(&o,&m)==CT_MEMORY_CORRUPT&&m==NULL,"truncated record fails closed transactionally");

    ct_memory_options_t no={CT_MEMORY_PERSIST_NONE,none_path,4};
    CHECK(ct_context_memory_open(&no,&m)==CT_MEMORY_OK,"open NONE persistence");
    char oversized_id[CT_MEMORY_ID_MAX+1];memset(oversized_id,'z',sizeof(oversized_id)-1);oversized_id[sizeof(oversized_id)-1]=0;
    p=fact(oversized_id,"invalid",SIZE_MAX,1,0);
    CHECK(ct_context_memory_put(m,&p,0,NULL)==CT_MEMORY_INVALID,"oversized provenance key rejected without mutation");
    p=fact("bad-span","invalid",SIZE_MAX,1,0);p.provenance.source_offset=UINT64_MAX;p.provenance.source_length=2;
    CHECK(ct_context_memory_put(m,&p,0,NULL)==CT_MEMORY_INVALID,"overflowing provenance span rejected");
    p=fact("bad-ttl","invalid",SIZE_MAX,10,9);
    CHECK(ct_context_memory_put(m,&p,0,NULL)==CT_MEMORY_INVALID,"TTL before creation rejected");
    p=fact("volatile","only RAM",SIZE_MAX,1,0);CHECK(ct_context_memory_put(m,&p,0,NULL)==CT_MEMORY_OK&&ct_context_memory_count(m,1)==1,"NONE stores in process without failed-write residue");
    CHECK(ct_context_memory_checkpoint(m)==CT_MEMORY_OK,"NONE checkpoint is explicit no-op");ct_context_memory_close(m);
    f=fopen(none_path,"rb");CHECK(f==NULL,"NONE creates no persistence artifact");if(f)fclose(f);
    CHECK(ct_context_memory_open(&no,&m)==CT_MEMORY_OK&&ct_context_memory_count(m,2)==0,"NONE restart begins empty");ct_context_memory_close(m);
    remove(path);remove(none_path);
    printf("%s (%d failures)\n",failures?"FAIL":"PASS",failures);return failures?1:0;
}
