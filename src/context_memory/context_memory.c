#include "context_memory/context_memory.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#define CM_MAGIC 0x314d5443u /* CTM1 */
#define CM_OP_PUT 1u
#define CM_OP_DELETE 2u
#define CM_DEFAULT_MAX 1024u

typedef struct {
    uint32_t magic, payload_len, checksum;
    uint8_t op, kind;
    uint16_t reserved;
    uint64_t version, created, updated, expires, offset, length;
    uint32_t id_len, content_len, msg_len, tool_len, hash_len;
} disk_header_t;

struct ct_context_memory {
    ct_memory_item_t *items;
    size_t count, capacity, max_items;
    ct_memory_persistence_t persistence;
    FILE *log;
};

static uint32_t checksum32(const void *data, size_t n, uint32_t h) {
    const unsigned char *p = data;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}
static bool copy_text(char *dst, size_t cap, const char *src) {
    size_t n = src ? strlen(src) : 0;
    if (n >= cap) return false;
    if (n) memcpy(dst, src, n);
    dst[n] = 0; return true;
}
static ct_memory_item_t *find_item(ct_context_memory_t *m, const char *id) {
    for (size_t i=0;i<m->count;i++) if (!strcmp(m->items[i].id,id)) return &m->items[i];
    return NULL;
}
static bool live(const ct_memory_item_t *x, uint64_t now) {
    return !x->deleted && (!x->expires_at_ms || now < x->expires_at_ms);
}
static bool ensure_slot(ct_context_memory_t *m) {
    if (m->count >= m->max_items) return false;
    if (m->count < m->capacity) return true;
    size_t next = m->capacity ? m->capacity * 2 : 16;
    if (next > m->max_items) next = m->max_items;
    if (next <= m->capacity || next > SIZE_MAX/sizeof(*m->items)) return false;
    void *p = realloc(m->items,next*sizeof(*m->items));
    if (!p) return false;
    m->items=p; m->capacity=next; return true;
}
static ct_memory_status_t append_record(ct_context_memory_t *m, uint8_t op,
                                         const ct_memory_item_t *x) {
    if (m->persistence == CT_MEMORY_PERSIST_NONE) return CT_MEMORY_OK;
    size_t il=strlen(x->id), ml=strlen(x->message_id), tl=strlen(x->tool_call_id),
           hl=strlen(x->source_hash), cl=op==CM_OP_PUT?x->content_len:0;
    if (il > SIZE_MAX-cl || il+cl > SIZE_MAX-ml || il+cl+ml > SIZE_MAX-tl ||
        il+cl+ml+tl > SIZE_MAX-hl) return CT_MEMORY_INVALID;
    size_t payload=il+cl+ml+tl+hl;
    if (payload > UINT32_MAX) return CT_MEMORY_INVALID;
    disk_header_t h={CM_MAGIC,(uint32_t)payload,0,op,(uint8_t)x->kind,0,x->version,
      x->created_at_ms,x->updated_at_ms,x->expires_at_ms,x->source_offset,x->source_length,
      (uint32_t)il,(uint32_t)cl,(uint32_t)ml,(uint32_t)tl,(uint32_t)hl};
    uint32_t sum=2166136261u;
    disk_header_t check=h;
    sum=checksum32(&check.op,sizeof(check)-offsetof(disk_header_t,op),sum);
    sum=checksum32(x->id,il,sum); sum=checksum32(x->content,cl,sum);
    sum=checksum32(x->message_id,ml,sum); sum=checksum32(x->tool_call_id,tl,sum);
    sum=checksum32(x->source_hash,hl,sum); h.checksum=sum;
    long start=ftell(m->log);
    if(start<0) return CT_MEMORY_IO;
    bool ok=fwrite(&h,sizeof(h),1,m->log)==1 && fwrite(x->id,1,il,m->log)==il &&
        fwrite(x->content,1,cl,m->log)==cl && fwrite(x->message_id,1,ml,m->log)==ml &&
        fwrite(x->tool_call_id,1,tl,m->log)==tl && fwrite(x->source_hash,1,hl,m->log)==hl &&
        fflush(m->log)==0;
    if(ok) return CT_MEMORY_OK;
    clearerr(m->log);
#ifdef _WIN32
    (void)_chsize_s(_fileno(m->log),(size_t)start);
#else
    (void)ftruncate(fileno(m->log),(off_t)start);
#endif
    (void)fseek(m->log,0,SEEK_END);
    return CT_MEMORY_IO;
}
static ct_memory_status_t apply_loaded(ct_context_memory_t *m, const disk_header_t *h,
                                        const unsigned char *p) {
    char id[CT_MEMORY_ID_MAX], msg[CT_MEMORY_ID_MAX], tool[CT_MEMORY_ID_MAX], hash[CT_MEMORY_HASH_MAX];
    if ((h->op!=CM_OP_PUT&&h->op!=CM_OP_DELETE)||h->kind>CT_MEMORY_SUMMARY||h->content_len>CT_MEMORY_CONTENT_MAX||
        h->id_len>=sizeof(id)||h->msg_len>=sizeof(msg)||h->tool_len>=sizeof(tool)||h->hash_len>=sizeof(hash)) return CT_MEMORY_CORRUPT;
    if (!h->id_len || !h->msg_len || !h->hash_len || h->version==0 ||
        h->offset > UINT64_MAX-h->length || (h->expires && h->expires < h->created) ||
        (h->op==CM_OP_DELETE && h->content_len)) return CT_MEMORY_CORRUPT;
    memcpy(id,p,h->id_len); id[h->id_len]=0; p+=h->id_len;
    const unsigned char *content=p; p+=h->content_len;
    memcpy(msg,p,h->msg_len);msg[h->msg_len]=0;p+=h->msg_len;
    memcpy(tool,p,h->tool_len);tool[h->tool_len]=0;p+=h->tool_len;
    memcpy(hash,p,h->hash_len);hash[h->hash_len]=0;
    ct_memory_item_t *x=find_item(m,id);
    uint64_t current=x?x->version:0;
    if (current==UINT64_MAX || h->version != current+1) return CT_MEMORY_CORRUPT;
    if (x && (h->created != x->created_at_ms || h->updated < x->updated_at_ms))
        return CT_MEMORY_CORRUPT;
    char *owned=NULL;
    if (h->op==CM_OP_PUT) { owned=malloc((size_t)h->content_len+1); if(!owned)return CT_MEMORY_NOMEM; memcpy(owned,content,h->content_len);owned[h->content_len]=0; }
    else if (h->op!=CM_OP_DELETE) return CT_MEMORY_CORRUPT;
    if (!x) { if(!ensure_slot(m)){free(owned);return CT_MEMORY_NOMEM;} x=&m->items[m->count++]; memset(x,0,sizeof(*x)); strcpy(x->id,id); }
    free(x->content); x->content=owned; x->content_len=h->content_len; x->kind=(ct_memory_kind_t)h->kind;
    strcpy(x->message_id,msg);strcpy(x->tool_call_id,tool);strcpy(x->source_hash,hash);
    x->source_offset=h->offset;x->source_length=h->length;x->version=h->version;
    x->created_at_ms=h->created;x->updated_at_ms=h->updated;x->expires_at_ms=h->expires;
    x->deleted=h->op==CM_OP_DELETE; return CT_MEMORY_OK;
}
static ct_memory_status_t replay(ct_context_memory_t *m) {
    rewind(m->log);
    for (;;) {
        disk_header_t h;
        size_t got=fread(&h,1,sizeof(h),m->log);
        if (!got) { if(feof(m->log)){clearerr(m->log);break;} return CT_MEMORY_IO; }
        if (got!=sizeof(h)||h.magic!=CM_MAGIC||(h.op!=CM_OP_PUT&&h.op!=CM_OP_DELETE)||h.payload_len>CT_MEMORY_CONTENT_MAX+
           CT_MEMORY_ID_MAX*3+CT_MEMORY_HASH_MAX) return CT_MEMORY_CORRUPT;
        size_t sum=(size_t)h.id_len+(size_t)h.content_len+(size_t)h.msg_len+
                   (size_t)h.tool_len+(size_t)h.hash_len;
        if (sum!=h.payload_len) return CT_MEMORY_CORRUPT;
        unsigned char *p=malloc(sum?sum:1); if(!p)return CT_MEMORY_NOMEM;
        if (fread(p,1,sum,m->log)!=sum){free(p);return CT_MEMORY_CORRUPT;}
        uint32_t expected=h.checksum; h.checksum=0; uint32_t actual=2166136261u;
        actual=checksum32(&h.op,sizeof(h)-offsetof(disk_header_t,op),actual);
        actual=checksum32(p,sum,actual);
        if(actual!=expected){free(p);return CT_MEMORY_CORRUPT;}
        ct_memory_status_t st=apply_loaded(m,&h,p);free(p);if(st!=CT_MEMORY_OK)return st;
    }
    return fseek(m->log,0,SEEK_END)==0?CT_MEMORY_OK:CT_MEMORY_IO;
}

ct_memory_status_t ct_context_memory_open(const ct_memory_options_t *o, ct_context_memory_t **out) {
    if(!o||!out||o->persistence>CT_MEMORY_PERSIST_COLD_LOG||
       (o->persistence==CT_MEMORY_PERSIST_COLD_LOG&&(!o->cold_log_path||!o->cold_log_path[0]))) return CT_MEMORY_INVALID;
    *out=NULL;ct_context_memory_t*m=calloc(1,sizeof(*m));if(!m)return CT_MEMORY_NOMEM;
    m->max_items=o->max_items?o->max_items:CM_DEFAULT_MAX;m->persistence=o->persistence;
    if(m->persistence==CT_MEMORY_PERSIST_COLD_LOG){m->log=fopen(o->cold_log_path,"a+b");if(!m->log){free(m);return CT_MEMORY_IO;}ct_memory_status_t st=replay(m);if(st!=CT_MEMORY_OK){ct_context_memory_close(m);return st;}}
    *out=m;return CT_MEMORY_OK;
}
void ct_context_memory_close(ct_context_memory_t*m){if(!m)return;if(m->log)fclose(m->log);for(size_t i=0;i<m->count;i++)free(m->items[i].content);free(m->items);free(m);}

ct_memory_status_t ct_context_memory_put(ct_context_memory_t*m,const ct_memory_put_t*p,uint64_t expected,uint64_t*outv){
    if(!m||!p||!p->id||!p->id[0]||p->kind>CT_MEMORY_SUMMARY||!p->content||
       !p->provenance.message_id||!p->provenance.message_id[0]||
       !p->provenance.source_hash||!p->provenance.source_hash[0]||
       p->provenance.source_offset>UINT64_MAX-p->provenance.source_length||
       (p->expires_at_ms&&p->expires_at_ms<p->created_at_ms))return CT_MEMORY_INVALID;
    size_t n=p->content_len==SIZE_MAX?strlen(p->content):p->content_len;if(n>CT_MEMORY_CONTENT_MAX)return CT_MEMORY_INVALID;
    ct_memory_item_t*x=find_item(m,p->id);uint64_t current=x?x->version:0;if(current!=expected)return CT_MEMORY_CONFLICT;if(current==UINT64_MAX)return CT_MEMORY_CONFLICT;
    if(!x&&!ensure_slot(m))return CT_MEMORY_NOMEM;
    ct_memory_item_t next={0};if(x)next=*x;char*owned=malloc(n+1);if(!owned)return CT_MEMORY_NOMEM;memcpy(owned,p->content,n);owned[n]=0;
    if(!copy_text(next.id,sizeof(next.id),p->id)||!copy_text(next.message_id,sizeof(next.message_id),p->provenance.message_id)||!copy_text(next.tool_call_id,sizeof(next.tool_call_id),p->provenance.tool_call_id)||!copy_text(next.source_hash,sizeof(next.source_hash),p->provenance.source_hash)){free(owned);return CT_MEMORY_INVALID;}
    next.content=owned;next.content_len=n;next.kind=p->kind;next.version=current+1;next.created_at_ms=current?x->created_at_ms:p->created_at_ms;next.updated_at_ms=p->created_at_ms;next.expires_at_ms=p->expires_at_ms;next.source_offset=p->provenance.source_offset;next.source_length=p->provenance.source_length;next.deleted=false;
    ct_memory_status_t st=append_record(m,CM_OP_PUT,&next);if(st!=CT_MEMORY_OK){free(owned);return st;}if(!x){x=&m->items[m->count++];memset(x,0,sizeof(*x));}free(x->content);*x=next;if(outv)*outv=next.version;return CT_MEMORY_OK;
}
ct_memory_status_t ct_context_memory_delete(ct_context_memory_t*m,const char*id,uint64_t expected,uint64_t now){if(!m||!id||!id[0])return CT_MEMORY_INVALID;ct_memory_item_t*x=find_item(m,id);if(!x)return CT_MEMORY_NOT_FOUND;if(x->version!=expected)return CT_MEMORY_CONFLICT;if(x->version==UINT64_MAX)return CT_MEMORY_CONFLICT;ct_memory_item_t next=*x;next.version++;next.updated_at_ms=now;next.deleted=true;ct_memory_status_t st=append_record(m,CM_OP_DELETE,&next);if(st!=CT_MEMORY_OK)return st;free(x->content);next.content=NULL;next.content_len=0;*x=next;return CT_MEMORY_OK;}
const ct_memory_item_t*ct_context_memory_get(const ct_context_memory_t*m,const char*id,uint64_t now){if(!m||!id)return NULL;for(size_t i=0;i<m->count;i++)if(!strcmp(m->items[i].id,id)&&live(&m->items[i],now))return &m->items[i];return NULL;}
size_t ct_context_memory_count(const ct_context_memory_t*m,uint64_t now){size_t n=0;if(m)for(size_t i=0;i<m->count;i++)n+=live(&m->items[i],now);return n;}
static size_t lexical_score(const char*q,const char*s){size_t score=0;char word[64];while(*q){while(*q&&!isalnum((unsigned char)*q))q++;size_t n=0;while(isalnum((unsigned char)*q)){if(n+1<sizeof(word))word[n++]=(char)tolower((unsigned char)*q);q++;}if(!n)continue;word[n]=0;for(const char*p=s;*p;p++){size_t j=0;while(j<n&&p[j]&&tolower((unsigned char)p[j])==(unsigned char)word[j])j++;if(j==n){score++;break;}}}return score;}
size_t ct_context_memory_retrieve(const ct_context_memory_t*m,const char*q,uint64_t now,const ct_memory_item_t**out,size_t cap){if(!m||!q||(!out&&cap))return 0;size_t n=0;for(size_t i=0;i<m->count;i++){const ct_memory_item_t*x=&m->items[i];if(!live(x,now))continue;size_t sc=lexical_score(q,x->content);if(!sc)continue;size_t pos=n<cap?n:cap;while(pos>0){const ct_memory_item_t*prev=out[pos-1];size_t ps=lexical_score(q,prev->content);if(ps>sc||(ps==sc&&strcmp(prev->id,x->id)<0))break;if(pos<cap)out[pos]=prev;pos--;}if(pos<cap)out[pos]=x;if(n<cap)n++;}return n;}
ct_memory_status_t ct_context_memory_checkpoint(ct_context_memory_t*m){if(!m)return CT_MEMORY_INVALID;if(!m->log)return CT_MEMORY_OK;return fflush(m->log)==0?CT_MEMORY_OK:CT_MEMORY_IO;}
