#include "context_manager/context_manager.h"
#include <stdlib.h>
#include <string.h>

static ct_profile_role_t profile_role(ct_message_role_t r) {
    if (r==CT_MSG_SYSTEM) return CT_PROFILE_ROLE_SYSTEM;
    if (r==CT_MSG_ASSISTANT) return CT_PROFILE_ROLE_ASSISTANT;
    if (r==CT_MSG_TOOL) return CT_PROFILE_ROLE_TOOL;
    return CT_PROFILE_ROLE_USER;
}
static bool inferred_protected(const ct_context_message_t *m) {
    if (m->protected_content || m->role==CT_MSG_TOOL) return true;
    return m->content && strstr(m->content,"```") != NULL;
}
ct_context_status_t ct_context_build(ct_engine_t *e,const ct_agent_profile_t*p,
 const ct_context_message_t*m,size_t n,ct_context_tokens_t*out,ct_context_budget_report_t*r) {
    if(!e||!p||!out||!r||(n&&!m)||!ct_agent_profile_validate(p,NULL,0))return CT_CONTEXT_INVALID;
    memset(out,0,sizeof(*out));memset(r,0,sizeof(*r));r->max_context_tokens=p->max_context;r->reserve_output_tokens=p->reserve_output;r->input_budget_tokens=p->max_context-p->reserve_output;
    if(n>SIZE_MAX/sizeof(bool))return CT_CONTEXT_INVALID;
    bool *keep=(bool*)calloc(n?n:1,sizeof(bool));if(!keep)return CT_CONTEXT_INVALID;
    for(size_t i=0;i<n;i++){if(!m[i].content){free(keep);return CT_CONTEXT_INVALID;}keep[i]=true;}
    for(;;){
        if(n>SIZE_MAX/sizeof(ct_profile_message_t)){free(keep);return CT_CONTEXT_INVALID;}
        ct_profile_message_t *pm=(ct_profile_message_t*)malloc(n?n*sizeof(*pm):sizeof(*pm));
        if(!pm){free(keep);return CT_CONTEXT_INVALID;}size_t k=0;
        for(size_t i=0;i<n;i++)if(keep[i])pm[k++]=(ct_profile_message_t){profile_role(m[i].role),m[i].content};
        size_t cap=1;
        for(size_t i=0;i<n;i++)if(keep[i]){
            size_t content_len=strlen(m[i].content);
            size_t overhead=(size_t)CT_PROFILE_TEXT_MAX*2;
            if(content_len>SIZE_MAX-overhead||cap>SIZE_MAX-content_len-overhead){free(pm);free(keep);return CT_CONTEXT_INVALID;}
            cap+=content_len+overhead;
        }
        if(cap>SIZE_MAX-CT_PROFILE_TEXT_MAX){free(pm);free(keep);return CT_CONTEXT_INVALID;}
        cap+=CT_PROFILE_TEXT_MAX;
        char *rendered=(char*)malloc(cap);if(!rendered){free(pm);free(keep);return CT_CONTEXT_INVALID;}
        if(ct_agent_profile_render(p,pm,k,true,rendered,cap)<0){free(rendered);free(pm);free(keep);return CT_CONTEXT_RENDER_ERROR;}free(pm);
        size_t nt=0;int32_t*t=ct_engine_tokenize(e,rendered,&nt);free(rendered);
        if(!t&&nt==0){free(keep);return CT_CONTEXT_TOKENIZE_ERROR;}
        if(nt<=r->input_budget_tokens){out->tokens=t;out->count=nt;r->input_tokens=nt;r->kept_messages=k;r->dropped_messages=n-k;r->truncated=(k<n);free(keep);return CT_CONTEXT_OK;}
        ct_engine_free_tokens(t);
        /* Never discard the current (last) message; fail explicitly if it cannot fit. */
        size_t drop=n;for(size_t i=0;i<n;i++)if(i+1<n&&keep[i]&&!inferred_protected(&m[i])){drop=i;break;}
        if(drop==n){free(keep);return CT_CONTEXT_BUDGET_EXCEEDED;}keep[drop]=false;
    }
}
void ct_context_tokens_free(ct_context_tokens_t*t){if(t){ct_engine_free_tokens(t->tokens);t->tokens=NULL;t->count=0;}}
