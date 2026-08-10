# Agent profiles

Agent profiles separate model-specific conversation formatting from the agent loop. If no
profile is supplied, CAUTREO uses the existing `[system]`, `[user]`, and `[assistant]`
format, so existing callers remain compatible.

```c
#include "agent/agent.h"

ct_agent_profile_t profile;
char error[128];
if (!ct_agent_profile_load_file(&profile, "profiles/chatml.json", error, sizeof(error))) {
    fprintf(stderr, "profile: %s\n", error);
}

ct_agent_options_t options = {0};
options.profile = &profile; /* ct_agent_create copies it */
ct_agent_t *agent = ct_agent_create(engine, &policy, &options);
```

Supported JSON fields are `id`, `system_prefix`, `user_prefix`, `assistant_prefix`, `tool_prefix`,
`message_suffix`, `stop_strings` (up to 8), `max_context`, `reserve_output`, and
`memory_mode` (`none`, `session`, or `correlative`). Strings and files are bounded;
invalid profiles are rejected atomically. Phase 1 uses role templates for canonical prompt
rendering and caps agent output at `reserve_output`. Stop strings are exposed as profile
metadata for a later tokenizer/generation integration phase.

The included profiles are `profiles/legacy.json` and `profiles/chatml.json`. A model must
use the same control tokens as its selected profile; profile selection does not replace the
model tokenizer.

The agent CLI accepts the same files:

```bash
./build/cautreo-agent.exe --model model.gguf --profile profiles/chatml.json
```
