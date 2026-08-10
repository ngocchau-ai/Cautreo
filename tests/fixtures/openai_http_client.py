"""Stdlib OpenAI-style HTTP fixture; run against the hermetic scripted test server."""
import http.client
import json
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 19091
payload = {
    "messages": [
        {"role": "system", "content": "rules"},
        {"role": "assistant", "content": 'quoted "x"'},
        {"role": "tool", "name": "calc", "tool_call_id": "call_1", "content": '{"n":42}'},
        {"role": "user", "content": "go\nnow"},
    ],
    "max_tokens": 4,
    "cautreo_context_manager": True,
}
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
conn.request("POST", "/v1/chat/completions", json.dumps(payload, ensure_ascii=False),
             {"Content-Type": "application/json"})
response = conn.getresponse()
assert response.status == 200
decoded = json.loads(response.read())
assert decoded["choices"][0]["message"]["role"] == "assistant"
assert decoded["choices"][0]["finish_reason"] == "stop"
assert decoded["usage"]["total_tokens"] == (
    decoded["usage"]["prompt_tokens"] + decoded["usage"]["completion_tokens"]
)
conn.close()
