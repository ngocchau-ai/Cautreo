# Remote text adapter

`remote-text` connects the model-adapter ABI to an Ollama or OpenAI-compatible text service.
It advertises `CT_MODEL_ADAPTER_CAP_REMOTE_TEXT`; it is not native inference. The provider owns
tokenization. CAUTREO's byte-token facade only transports bounded, valid UTF-8 text and rejects
NUL, invalid UTF-8, and inputs above 1 MiB. Token counts and TPS therefore must not be compared
with native tokenizer/model-runtime measurements. Timing is labeled
`CT_MODEL_TIMING_REMOTE_END_TO_END` and includes socket/provider latency.

Only `http://localhost`, `127.0.0.1`, or `::1` is accepted by default. Plain HTTP to another host
requires `allow_insecure_remote_http=true`. HTTPS is rejected because this native socket client
does not implement TLS; terminate TLS in a trusted local proxy or add a verified TLS transport.
API keys are supplied through `api_key` or `api_key_env`, remain in process memory, are cleared on
close, and are never written by the adapter.

Responses are bounded (16 MiB hard maximum), require HTTP 200, and require a consistent
Content-Length or valid chunked framing. KV save/load/reuse is unsupported: each request is text
serialization and the provider owns any remote session state.

Load probes are provider-specific. Ollama uses `POST /api/show` for the configured model.
OpenAI-compatible services use a bodyless `GET /v1/models` and accept the probe only when the
response is a model-list object containing the configured model ID. This proves only that the
authenticated discovery endpoint is reachable and advertises that ID. It does not prove chat
completion compatibility, inference quality, tokenizer parity, context length, KV behavior, or
benchmark/TPS comparability. `https://` remains unsupported and is rejected; the adapter never
downgrades it to plain HTTP.
