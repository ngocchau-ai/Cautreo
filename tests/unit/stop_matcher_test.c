#include "agent_profile/stop_matcher.h"
#include <stdio.h>
#include <string.h>
static int f;
#define CHECK(c,n) do{if(c)printf("  PASS %s\n",n);else{printf("  FAIL %s\n",n);f++;}}while(0)
int main(void){ct_agent_profile_t p;ct_agent_profile_default(&p);strcpy(p.stop_strings[0],"<END>");p.stop_count=1;ct_stop_matcher_t m;CHECK(ct_stop_matcher_init(&m,&p),"init");char o[64];size_t n;bool stop;CHECK(ct_stop_matcher_push(&m,"abc<EN",6,o,sizeof(o),&n,&stop)&&!stop,"first split");CHECK(n==2&&!memcmp(o,"ab",2),"safe prefix emitted");CHECK(!ct_stop_matcher_push(&m,"x",SIZE_MAX,o,sizeof(o),&n,&stop),"overflow input rejected");CHECK(ct_stop_matcher_push(&m,"D>tail",6,o,sizeof(o),&n,&stop)&&stop,"cross chunk stop");CHECK(n==1&&o[0]=='c',"content before stop emitted");ct_agent_profile_default(&p);CHECK(ct_stop_matcher_init(&m,&p),"no-stop init");CHECK(ct_stop_matcher_push(&m,"hello",5,o,sizeof(o),&n,&stop)&&n==5,"no stops passthrough");CHECK(ct_stop_matcher_flush(&m,o,sizeof(o),&n)&&n==0,"flush");return f?1:0;}
