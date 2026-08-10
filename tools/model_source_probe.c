#include "model_source/model_source.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char**argv){if(argc!=2){fprintf(stderr,"usage: model_source_probe FILE.gguf\n");return 2;}ct_model_source_t*s=NULL;ct_source_status_t st=ct_model_source_open_gguf(argv[1],NULL,&s);if(st!=CT_SOURCE_OK){fprintf(stderr,"metadata probe failed: %d\n",st);return 1;}const ct_model_source_info_t*i=ct_model_source_info(s);printf("architecture=%s tokenizer=%d vocab=%zu merges=%zu tensors=%llu metadata_only=%s inference_supported=%s\n",i->architecture,(int)i->tokenizer,i->vocab_size,i->merge_count,(unsigned long long)i->tensor_count,i->metadata_only?"true":"false",i->inference_supported?"true":"false");bool gemma=strstr(i->architecture,"gemma")!=NULL;ct_model_source_close(s);return gemma?0:3;}
