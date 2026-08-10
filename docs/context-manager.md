# Context manager

`ct_context_build` accepts canonical typed messages, renders them with an immutable
`ct_agent_profile_t`, tokenizes through the selected engine adapter, and returns both owned
tokens and an exact token-budget report. It reserves `reserve_output` from `max_context` and
drops the oldest unprotected whole messages until the rendered prompt fits. The latest
message is always retained; if it cannot fit, the build fails explicitly.

Tool messages, explicitly protected messages, and messages containing fenced code are never
partially truncated. If protected content alone exceeds the budget the call fails with
`CT_CONTEXT_BUDGET_EXCEEDED`; callers must not silently corrupt code or tool JSON.

`ct_stop_matcher_t` is transport-independent. It withholds the maximum possible stop suffix,
so a stop sequence split across decoded token or network chunks is detected before any stop
bytes are emitted. Call `flush` only on normal generation completion. Server parser and
generation-loop wiring are intentionally outside this batch.

## Agent opt-in façade

`ct_agent_options_t.context_mode` defaults to `CT_AGENT_CONTEXT_LEGACY`, preserving the
existing prompt and generation path. `CT_AGENT_CONTEXT_MANAGER` renders and tokenizes the
typed history through `ct_context_build()` before synchronous generation.
`CT_AGENT_CONTEXT_CCE` keeps the legacy single-generation path while it fits the profile's
input budget; oversized synchronous chats are planned and executed through the engine-native
CCE runner. `cce_max_chains` optionally limits that plan. Any deferred/dropped CCE input is
treated as an explicit error rather than silently omitted.

P2 CCE rendering is currently the canonical legacy role format. Agent creation therefore
rejects `CT_AGENT_CONTEXT_CCE` with a non-legacy profile instead of silently formatting a
ChatML or model-specific conversation incorrectly. ContextManager mode remains profile-aware.

For synchronous chat, the final decoded reply passes through `ct_stop_matcher_t`, including
CCE final synthesis. `ct_agent_chat_stream_text()` is the decoded streaming façade: it
detokenizes the complete generated prefix, emits only the stable decoded delta through the
stop matcher, and commits the exact emitted assistant text. Stop strings may cross token
callbacks. A normal or stop completion emits exactly one terminal callback with
`CT_AGENT_FINISH_COMPLETE` or `CT_AGENT_FINISH_STOP`. If the consumer returns false, the
function aborts, returns false, emits no terminal callback, and does not commit a partial
turn. Data callbacks contain only complete, valid UTF-8 sequences; an invalid sequence or
an incomplete final code point fails closed without committing history. Successful decoded
streams atomically commit the user/assistant pair, update correlative memory once, and only
then request KV reuse. Failure at any earlier stage leaves all three uncommitted. The legacy
token-ID `ct_agent_chat_stream()` remains unchanged for compatibility.

The current compatibility façade detokenizes the full generated prefix for every token and
therefore has quadratic decode work in the output-token count. `max_gen_tokens` bounds that
work and the associated token/prefix allocations. Adapters must return a stable,
NUL-terminated decoded prefix with no embedded NUL bytes; prefix rewrites and invalid UTF-8
are rejected. The planned native decoded callback removes the repeated detokenization.

ContextManager mode is supported by decoded streaming. When an opted-in CCE conversation
overflows, the current P2 runner completes its internal chains synchronously and the façade
streams the final synthesis as one decoded chunk. Incremental CCE-chain streaming remains
future work. Server parsing and server generation remain unchanged.

Integration order for later work:

1. Add a native decoded-text callback at the engine/adapter boundary to avoid repeated
   prefix detokenization in the agent façade.
2. Add cancellable incremental CCE-chain streaming; P2 currently emits final synthesis only.
3. Replace the server's ad-hoc message parser with canonical typed messages, then call the
   same ContextManager/CCE APIs. Do not place JSON or socket logic inside these modules.
