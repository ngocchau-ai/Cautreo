#include "server_protocol/openai_request.h"
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(x,n) do { if (x) printf("  PASS %s\n",n); else { printf("  FAIL %s\n",n); failures++; } } while(0)

static ct_oai_status_t parse(const char *json, ct_oai_request_t *request) {
    char error[128];
    return ct_oai_request_parse(json, strlen(json), request, error, sizeof(error));
}

int main(void) {
    static ct_oai_request_t request; /* request is intentionally too large for small stacks */
    const char *valid =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"line\\n\\u4f60\\u597d\"},"
        "{\"role\":\"tool\",\"content\":\"{\\\"ok\\\":true}\",\"name\":\"calc\","
        "\"tool_call_id\":\"call_1\"}],\"max_tokens\":32,\"stream\":true,"
        "\"cautreo_context_manager\":true,\"temperature\":0}";
    CHECK(parse(valid,&request)==CT_OAI_OK,"parse typed chat");
    CHECK(request.message_count==2&&request.messages[1].role==CT_MSG_TOOL,"roles");
    CHECK(strstr(request.messages[0].content,"\n")!=NULL,"escaped newline");
    CHECK(!strcmp(request.messages[1].name,"calc")&&!strcmp(request.messages[1].tool_call_id,"call_1"),"tool ids");
    CHECK(request.max_tokens==32&&request.stream&&request.use_context_manager,"options");

    const char *bad_role="{\"messages\":[{\"role\":\"bad\",\"content\":\"x\"}]}";
    CHECK(parse(bad_role,&request)==CT_OAI_INVALID_ROLE,"reject role");
    const char *missing_content="{\"messages\":[{\"role\":\"user\"}]}";
    CHECK(parse(missing_content,&request)==CT_OAI_MISSING_FIELD,"require content");
    CHECK(parse("{\"prompt\":\"a\",\"prompt\":\"b\"}",&request)==CT_OAI_INVALID_JSON,"reject duplicate root key");
    CHECK(parse("{\"messages\":[{\"role\":\"user\",\"role\":\"system\",\"content\":\"x\"}]}",&request)==CT_OAI_INVALID_JSON,"reject duplicate message key");
    CHECK(parse("{\"prompt\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"y\"}]}",&request)==CT_OAI_MISSING_FIELD,"reject prompt messages ambiguity");
    CHECK(parse("{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",&request)==CT_OAI_MISSING_FIELD,"tool requires call id");
    CHECK(parse("{\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"tool_call_id\":\"c\"}]}",&request)==CT_OAI_INVALID_TYPE,"non-tool rejects call id");
    CHECK(parse("{\"prompt\":\"\\u0000hidden\"}",&request)==CT_OAI_INVALID_JSON,"reject embedded NUL");
    CHECK(parse("{\"prompt\":\"\\udc00\"}",&request)==CT_OAI_INVALID_JSON,"reject lone low surrogate");
    CHECK(parse("{\"prompt\":\"\\ud800x\"}",&request)==CT_OAI_INVALID_JSON,"reject malformed surrogate pair");
    {
        const char invalid_utf8[] = {'{','"','p','r','o','m','p','t','"',':','"',(char)0xc0,(char)0xaf,'"','}',0};
        char error[32];
        CHECK(ct_oai_request_parse(invalid_utf8,sizeof(invalid_utf8)-1,&request,error,sizeof(error))==CT_OAI_INVALID_JSON,"reject overlong UTF-8");
    }
    CHECK(parse("{\"prompt\":\"x\",\"max_tokens\":1048577}",&request)==CT_OAI_LIMIT,"max token limit");
    CHECK(ct_oai_request_parse("{}",SIZE_MAX,&request,NULL,0)==CT_OAI_INVALID_JSON,"reject pointer length overflow");
    printf("%s (%d failures)\n",failures?"FAIL":"PASS",failures);
    return failures?1:0;
}
