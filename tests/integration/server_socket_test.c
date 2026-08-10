#include "server/server.h"
#include "model_adapter/model_adapter.h"
#include "utils/threads.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#define closesocket close
#define Sleep(x) usleep((x)*1000)
#endif
static int failures;
#define CHECK(x,n) do{if(x)printf("  PASS %s\n",n);else{printf("  FAIL %s\n",n);failures++;}}while(0)
static bool op_open(const ct_model_adapter_spec_t*s,void*u,void**c){(void)s;*c=u;return true;}static void op_close(void*c){(void)c;}static bool op_load(void*c,ct_model_adapter_info_t*i){(void)c;memset(i,0,sizeof(*i));i->n_vocab=256;i->max_context=1024;return true;}
static int32_t*tok(void*c,const char*s,size_t*n){(void)c;*n=strlen(s);int32_t*t=malloc((*n?*n:1)*sizeof(*t));if(!t)return NULL;for(size_t i=0;i<*n;i++)t[i]=(unsigned char)s[i];return t;}static char*detok(void*c,const int32_t*t,size_t n){(void)c;char*s=malloc(n+1);if(!s)return NULL;for(size_t i=0;i<n;i++)s[i]=(char)t[i];s[n]=0;return s;}static bool gen(void*c,const int32_t*p,size_t np,uint32_t max,float temp,int32_t**out,size_t*n){(void)c;(void)p;(void)np;(void)temp;const char*r="A\xE2\x82\xAC";*n=strlen(r);if(*n>max)*n=max;*out=malloc(*n*sizeof(**out));if(!*out)return false;for(size_t i=0;i<*n;i++)(*out)[i]=(unsigned char)r[i];return true;}
static const ct_model_adapter_ops_t OPS={CT_MODEL_ADAPTER_ABI_VERSION,sizeof(ct_model_adapter_ops_t),"socket-scripted",op_open,op_close,op_load,tok,detok,gen,NULL,NULL,0};
typedef struct{ct_server_t*s;} server_arg;static int serve(void*p){return ct_server_start(((server_arg*)p)->s)?0:1;}
static int connect_retry(void){for(int k=0;k<100;k++){int fd=(int)socket(AF_INET,SOCK_STREAM,0);struct sockaddr_in a;memset(&a,0,sizeof(a));a.sin_family=AF_INET;a.sin_port=htons(19091);a.sin_addr.s_addr=inet_addr("127.0.0.1");if(connect(fd,(struct sockaddr*)&a,sizeof(a))==0)return fd;closesocket(fd);Sleep(10);}return -1;}
static char*request(const char*head,const char*body,size_t fragment){int fd=connect_retry();if(fd<0)return NULL;size_t hn=strlen(head),bn=strlen(body);for(size_t i=0;i<hn;i+=fragment){size_t n=hn-i<fragment?hn-i:fragment;if(send(fd,head+i,(int)n,0)<=0){closesocket(fd);return NULL;}}for(size_t i=0;i<bn;i+=fragment){size_t n=bn-i<fragment?bn-i:fragment;if(send(fd,body+i,(int)n,0)<=0){closesocket(fd);return NULL;}}char*out=malloc(131072);size_t used=0;if(!out){closesocket(fd);return NULL;}for(;;){int n=recv(fd,out+used,(int)(131071-used),0);if(n<=0)break;used+=(size_t)n;if(used==131071)break;}out[used]=0;closesocket(fd);return out;}
static char*post(const char*body,size_t fragment){char h[256];snprintf(h,sizeof(h),"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n",strlen(body));return request(h,body,fragment);}
int main(void){ct_model_adapter_registry_reset_for_tests();CHECK(ct_model_adapter_register(&OPS),"register socket adapter");int ud=1;ct_engine_options_t eo={0};eo.adapter_name="socket-scripted";eo.adapter_user_data=&ud;eo.adapter_spec.abi_version=CT_MODEL_ADAPTER_ABI_VERSION;eo.adapter_spec.struct_size=sizeof(eo.adapter_spec);ct_engine_t*e=ct_engine_create(&eo);CHECK(e&&ct_engine_load(e),"load mock engine");ct_server_options_t so={19091,"127.0.0.1",4,5000,false};ct_server_t*s=ct_server_create(e,&so);server_arg a={s};thrd_t t;CHECK(s&&thrd_create(&t,serve,&a)==thrd_success,"start localhost server");
 const char*body="{\"messages\":[{\"role\":\"system\",\"content\":\"rules\"},{\"role\":\"assistant\",\"content\":\"quoted \\\"x\\\"\"},{\"role\":\"tool\",\"name\":\"calc\",\"tool_call_id\":\"call_1\",\"content\":\"{\\\"n\\\":42}\"},{\"role\":\"user\",\"content\":\"go\\nnow\"}],\"max_tokens\":4,\"cautreo_context_manager\":true}";char*r=post(body,3);CHECK(r&&strstr(r,"HTTP/1.1 200")&&strstr(r,"\"content\":\"A\xE2\x82\xAC\"")&&strstr(r,"\"finish_reason\":\"stop\"")&&strstr(r,"\"usage\":"),"fragmented typed chat returns decoded OpenAI response");if(r){char*sep=strstr(r,"\r\n\r\n"),*cl=strstr(r,"Content-Length: ");CHECK(sep&&cl&&(size_t)strtoul(cl+16,NULL,10)==strlen(sep+4),"response Content-Length exact");}free(r);
 const char*stream="{\"messages\":[{\"role\":\"user\",\"content\":\"stream\"}],\"max_tokens\":4,\"stream\":true,\"cautreo_context_manager\":true}";r=post(stream,1);CHECK(r&&strstr(r,"text/event-stream")&&strstr(r,"chat.completion.chunk")&&strstr(r,"\"delta\":{\"content\":\"A\"")&&strstr(r,"\xE2\x82\xAC")&&strstr(r,"finish_reason\":\"stop")&&strstr(r,"\"usage\":")&&strstr(r,"data: [DONE]"),"SSE emits OpenAI decoded deltas, usage and terminal marker");free(r);
 r=request("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n","",2);CHECK(r&&strstr(r," 411 "),"POST without Content-Length rejected");free(r);r=request("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 40000\r\n\r\n","",64);CHECK(r&&strstr(r," 413 "),"oversized body rejected before recv");free(r);
 r=request("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n","{}",1);CHECK(r&&strstr(r," 411 "),"duplicate mismatched Content-Length rejected");free(r);
 r=request("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n","{}",2);CHECK(r&&strstr(r,"HTTP/1.1 4"),"ambiguous transfer encoding rejected");free(r);
 const char bad_utf8[]={'{','"','p','r','o','m','p','t','"',':','"',(char)0xc0,(char)0xaf,'"','}',0};r=post(bad_utf8,1);CHECK(r&&strstr(r," 400 "),"invalid UTF-8 request rejected");free(r);
 ct_server_stop(s);thrd_join(t,NULL);ct_server_destroy(s);ct_engine_destroy(e);printf("%s (%d failures)\n",failures?"FAIL":"PASS",failures);return failures?1:0;}
