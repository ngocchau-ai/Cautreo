#include "model_adapter/remote_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int checks,failures;
#define T(x) do{checks++;if(!(x)){failures++;printf("FAIL line %d: %s\n",__LINE__,#x);}}while(0)
#define MODELS(x,id) ct_remote_json_openai_models_has_id((x),strlen(x),(id))
#define OPENAI(x) ct_remote_json_openai_chat_content((x),strlen(x),&n)
#define OLLAMA(x) ct_remote_json_ollama_chat_content((x),strlen(x),&n)
int main(void){size_t n=0;char*s;
 T(MODELS("{\"object\":\"list\",\"data\":[{\"id\":\"m\\u006fdel\"}]}","model"));
 T(!MODELS("{\"object\":\"list\",\"data\":[{\"nested\":{\"id\":\"model\"}}]}","model"));
 T(!MODELS("{\"object\":\"list\",\"object\":\"list\",\"data\":[]}","x"));
 T(!MODELS("{\"object\":\"list\",\"\\u006fbject\":\"list\",\"data\":[]}","x"));
 T(!MODELS("{\"object\":\"list\",\"data\":[]} garbage","x"));
 s=OPENAI("{\"choices\":[{\"message\":{\"content\":\"hi \\ud83d\\ude00\"}}]}");T(s&&n==7&&!memcmp(s,"hi \xf0\x9f\x98\x80",7));free(s);
 s=OPENAI("{\"content\":\"spoof\",\"choices\":[{\"message\":{\"content\":\"ok\"}}]}");T(s&&n==2&&!memcmp(s,"ok",2));free(s);
 T(!OPENAI("{\"choices\":[{\"message\":{\"content\":\"x\",\"\\u0063ontent\":\"y\"}}]}"));
 T(!OPENAI("{\"choices\":[{\"message\":{\"content\":\"\\ud800\"}}]}"));
 s=OLLAMA("{\"message\":{\"content\":\"ollama\"}}");T(s&&n==6&&!memcmp(s,"ollama",6));free(s);
 printf("remote_json: %d checks, %d failures\n",checks,failures);return failures?1:0;
}
