#include "engine/engine.h"
#include "model_adapter/remote_text_adapter.h"
#include "utils/threads.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <winsock2.h>
#define close_sock closesocket
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#define close_sock close
#endif
static int fail,get_seen,get_body;
#define CHECK(x,n) do{if(x)printf(" PASS %s\n",n);else{printf(" FAIL %s\n",n);fail++;}}while(0)
static int mock_server(void*x){(void)x;
#ifdef _WIN32
 WSADATA w;WSAStartup(MAKEWORD(2,2),&w);
#endif
 int ls=(int)socket(AF_INET,SOCK_STREAM,0);struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons(19192);a.sin_addr.s_addr=inet_addr("127.0.0.1");int one=1;setsockopt(ls,SOL_SOCKET,SO_REUSEADDR,(const char*)&one,sizeof(one));bind(ls,(struct sockaddr*)&a,sizeof(a));listen(ls,5);
 for(int q=0;q<5;q++){int s=(int)accept(ls,NULL,NULL);char req[8192]={0};int used=0,n;while((n=recv(s,req+used,(int)sizeof(req)-1-used,0))>0){used+=n;req[used]=0;char*e=strstr(req,"\r\n\r\n"),*cl=strstr(req,"Content-Length:");if(e&&(!cl||(size_t)used>=(size_t)(e+4-req)+strtoul(cl+15,NULL,10)))break;}if(q>=2){char*e=strstr(req,"\r\n\r\n");get_seen+=!strncmp(req,"GET /v1/models HTTP/1.1\r\n",25);get_body+=e&&e[4];}const char*body=q==0?"{\"model_info\":{}}":q==1?"{\"message\":{\"role\":\"assistant\",\"content\":\"Xin chao \\\"Vivy\\\"\"},\"done\":true}":q==2?"{\"object\":\"list\",\"data\":[{\"id\":\"test-model\"}]}":q==3?"{}":"{\"error\":{}}";char h[256];int hn=snprintf(h,sizeof(h),"HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",q==4?"401 Unauthorized":"200 OK",strlen(body));send(s,h,hn/2,0);send(s,h+hn/2,hn-hn/2,0);send(s,body,(int)strlen(body),0);close_sock(s);}close_sock(ls);return 0;}
static ct_engine_t*make_engine(ct_remote_text_config_t*c,const char*uri){ct_engine_options_t o={0};o.adapter_name="remote-text";o.adapter_spec.abi_version=CT_MODEL_ADAPTER_ABI_VERSION;o.adapter_spec.struct_size=sizeof(o.adapter_spec);o.adapter_spec.uri=uri;o.adapter_spec.config=c;o.adapter_spec.config_size=sizeof(*c);return ct_engine_create(&o);}
int main(void){thrd_t server;CHECK(thrd_create(&server,mock_server,NULL)==thrd_success,"mock socket start");thrd_sleep(&(struct timespec){0,50000000},NULL);ct_model_adapter_registry_reset_for_tests();CHECK(ct_remote_text_adapter_register(),"register remote text");ct_remote_text_config_t c={CT_REMOTE_OLLAMA,"vivy-gemma:1beta",NULL,NULL,3000,65536,false};ct_engine_t*e=make_engine(&c,"http://127.0.0.1:19192");CHECK(e&&ct_engine_load(e),"probe mock Ollama");size_t n=0;int32_t*t=ct_engine_tokenize(e,"hello",&n);ct_generation_t g={0};CHECK(t&&ct_engine_generate(e,t,n,16,.2f,&g)&&g.n_tokens>0,"remote generate non-empty");char*s=ct_engine_detokenize(e,g.tokens,g.n_tokens);CHECK(s&&!strcmp(s,"Xin chao \"Vivy\""),"JSON escaped text roundtrip");ct_engine_free_string(s);ct_engine_free_generation(&g);ct_engine_free_tokens(t);ct_engine_destroy(e);c.provider=CT_REMOTE_OPENAI;c.model="test-model";e=make_engine(&c,"http://127.0.0.1:19192");CHECK(e&&ct_engine_load(e),"OpenAI model-list probe");ct_engine_destroy(e);e=make_engine(&c,"http://127.0.0.1:19192");CHECK(e&&!ct_engine_load(e),"invalid OpenAI model-list rejected");ct_engine_destroy(e);e=make_engine(&c,"http://127.0.0.1:19192");CHECK(e&&!ct_engine_load(e),"OpenAI 401 rejected");ct_engine_destroy(e);CHECK(make_engine(&c,"https://127.0.0.1:19192")==NULL,"HTTPS unsupported without downgrade");thrd_join(server,NULL);CHECK(get_seen==3,"OpenAI probe uses GET /v1/models");CHECK(!get_body,"OpenAI GET has no body");printf("remote adapter: %d failures\n",fail);return fail?1:0;}
