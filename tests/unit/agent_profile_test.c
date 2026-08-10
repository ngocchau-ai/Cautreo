#include "agent_profile/agent_profile.h"
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(x, n) do { if (x) printf("  PASS %s\n", n); else { printf("  FAIL %s\n", n); failures++; } } while (0)

int main(void) {
    ct_agent_profile_t p;
    char error[128];
    ct_agent_profile_default(&p);
    CHECK(!strcmp(p.id, "legacy"), "legacy default id");
    CHECK(ct_agent_profile_validate(&p, error, sizeof(error)), "default validates");

    const char *json =
        "{\"id\":\"chatml\",\"system_prefix\":\"<|im_start|>system\\n\"," 
        "\"user_prefix\":\"<|im_start|>user\\n\","
        "\"assistant_prefix\":\"<|im_start|>assistant\\n\","
        "\"message_suffix\":\"<|im_end|>\\n\","
        "\"stop_strings\":[\"<|im_end|>\",\"<|endoftext|>\"],"
        "\"max_context\":8192,\"reserve_output\":512,\"memory_mode\":\"session\"}";
    CHECK(ct_agent_profile_parse_json(&p, json, error, sizeof(error)), "parse chatml profile");
    CHECK(p.stop_count == 2 && p.max_context == 8192, "parsed limits and stops");
    CHECK(p.memory_mode == CT_PROFILE_MEMORY_SESSION, "parsed memory mode");

    ct_profile_message_t messages[] = {
        {CT_PROFILE_ROLE_SYSTEM, "Be concise."},
        {CT_PROFILE_ROLE_USER, "Hello"}
    };
    char rendered[512];
    int n = ct_agent_profile_render(&p, messages, 2, true, rendered, sizeof(rendered));
    CHECK(n > 0 && strstr(rendered, "<|im_start|>system\nBe concise.<|im_end|>\n"),
          "canonical system message");
    CHECK(strstr(rendered, "<|im_start|>assistant\n") != NULL,
          "assistant generation prefix");

    ct_agent_profile_t unchanged = p;
    CHECK(!ct_agent_profile_parse_json(&p, "{\"max_context\":10}", error, sizeof(error)),
          "reject unsafe context budget");
    CHECK(!strcmp(p.id, unchanged.id), "failed parse is atomic");
    CHECK(ct_agent_profile_render(&unchanged, messages, 2, true, rendered, 8) < 0,
          "render rejects truncation");

    ct_agent_profile_default(&p);
    n = ct_agent_profile_render(&p, messages, 2, true, rendered, sizeof(rendered));
    CHECK(n > 0 && !strcmp(rendered,
          "[system] Be concise.\n[user] Hello\n[assistant]"),
          "legacy rendering remains compatible");

    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
