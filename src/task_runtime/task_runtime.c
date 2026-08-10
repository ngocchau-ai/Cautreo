#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "task_runtime/task_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#endif
#define MAGIC "CTTASK01"
#define HEADER_SIZE 24u
#define PAYLOAD_SIZE (CT_TASK_ID_MAX+CT_TASK_KEY_MAX+4u+4u+4u+8u+8u+1u+1u+CT_TASK_KEY_MAX+8u)
static bool cp(char*d,size_t c,const char*s){size_t n;if(!d||!c||!s)return false;n=strlen(s);if(!n||n>=c)return false;memcpy(d,s,n+1);return true;}
static bool bs(const char*s,size_t c){const char*e=(const char*)memchr(s,0,c);return e&&e!=s;}
static uint64_t sum64(const void*d,size_t n){const uint8_t*p=(const uint8_t*)d;uint64_t h=UINT64_C(1469598103934665603);for(size_t i=0;i<n;i++){h^=p[i];h*=UINT64_C(1099511628211);}return h;}
static void p32(uint8_t**p,uint32_t v){for(unsigned i=0;i<4;i++)*(*p)++=(uint8_t)(v>>(i*8));}
static void p64(uint8_t**p,uint64_t v){for(unsigned i=0;i<8;i++)*(*p)++=(uint8_t)(v>>(i*8));}
static uint32_t g32(const uint8_t**p){uint32_t v=0;for(unsigned i=0;i<4;i++)v|=(uint32_t)*(*p)++<<(i*8);return v;}
static uint64_t g64(const uint8_t**p){uint64_t v=0;for(unsigned i=0;i<8;i++)v|=(uint64_t)*(*p)++<<(i*8);return v;}
static bool vs(ct_task_state_t s){return(int)s>=0&&(int)s<=(int)CT_TASK_CANCELLED;}
static bool invariant(const ct_task_t*t){if(!t||!bs(t->task_id,sizeof(t->task_id))||!bs(t->idempotency_key,sizeof(t->idempotency_key))||!vs(t->state)||!t->generation||t->retry_count>t->max_retries)return false;if(t->cancel_requested!=(t->state==CT_TASK_CANCELLED))return false;if(t->has_tool_result&&!bs(t->tool_result_key,sizeof(t->tool_result_key)))return false;if(!t->has_tool_result&&t->tool_result_key[0])return false;if(t->state==CT_TASK_WAITING_TOOL&&t->has_tool_result)return false;return true;}
static bool bump(ct_task_t*t){if(t->generation==UINT64_MAX)return false;t->generation++;return true;}
static bool safe_path(const char*p){if(!p||!*p)return false;size_t n=strlen(p);if(!n||p[n-1]=='/'||p[n-1]=='\\')return false;const char*s=p;while(*s){if((unsigned char)*s<0x20)return false;const char*b=s;while(*s&&*s!='/'&&*s!='\\')s++;if(s-b==2&&b[0]=='.'&&b[1]=='.')return false;if(*s)s++;}return true;}
/* False only when the OS positively reports absence; permission and other
 * metadata failures must not authorize replacing an unreadable checkpoint. */
static bool path_may_exist(const char*p){
#ifdef _WIN32
 DWORD a=GetFileAttributesA(p);if(a!=INVALID_FILE_ATTRIBUTES)return true;
 DWORD e=GetLastError();return e!=ERROR_FILE_NOT_FOUND&&e!=ERROR_PATH_NOT_FOUND;
#else
 struct stat st;if(stat(p,&st)==0)return true;return errno!=ENOENT&&errno!=ENOTDIR;
#endif
}
typedef struct {
#ifdef _WIN32
 HANDLE h;
#else
 int fd;
#endif
 char *path;
} cp_lock;
static bool lock_acquire(const char*path,cp_lock*l){size_t n=strlen(path);memset(l,0,sizeof(*l));l->path=(char*)malloc(n+6);if(!l->path)return false;snprintf(l->path,n+6,"%s.lock",path);
#ifdef _WIN32
 l->h=CreateFileA(l->path,GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,NULL,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);if(l->h==INVALID_HANDLE_VALUE){free(l->path);l->path=NULL;return false;}OVERLAPPED o;memset(&o,0,sizeof(o));if(!LockFileEx(l->h,LOCKFILE_EXCLUSIVE_LOCK,0,1,0,&o)){CloseHandle(l->h);free(l->path);l->path=NULL;return false;}
#else
 l->fd=open(l->path,O_RDWR|O_CREAT,0600);if(l->fd<0||flock(l->fd,LOCK_EX)!=0){if(l->fd>=0)close(l->fd);free(l->path);l->path=NULL;return false;}
#endif
 return true;}
static void lock_release(cp_lock*l){if(!l||!l->path)return;
#ifdef _WIN32
 OVERLAPPED o;memset(&o,0,sizeof(o));UnlockFileEx(l->h,0,1,0,&o);CloseHandle(l->h);
#else
 flock(l->fd,LOCK_UN);close(l->fd);
#endif
 free(l->path);l->path=NULL;}
bool ct_task_is_terminal(const ct_task_t*t){return t&&(t->state==CT_TASK_SUCCEEDED||t->state==CT_TASK_FAILED||t->state==CT_TASK_CANCELLED);}
static bool allowed(ct_task_state_t f,ct_task_state_t n){
 if(f==CT_TASK_CREATED)return n==CT_TASK_RUNNING||n==CT_TASK_CANCELLED;
 if(f==CT_TASK_RUNNING)return n==CT_TASK_WAITING_TOOL||n==CT_TASK_RETRY_WAIT||n==CT_TASK_SUCCEEDED||n==CT_TASK_FAILED||n==CT_TASK_CANCELLED;
 if(f==CT_TASK_WAITING_TOOL)return n==CT_TASK_RUNNING||n==CT_TASK_RETRY_WAIT||n==CT_TASK_FAILED||n==CT_TASK_CANCELLED;
 if(f==CT_TASK_RETRY_WAIT)return n==CT_TASK_RUNNING||n==CT_TASK_FAILED||n==CT_TASK_CANCELLED;
 return false;}
static bool expired(const ct_task_t*t,uint64_t now){return t->deadline_ms&&now>=t->deadline_ms;}
ct_task_status_t ct_task_init(ct_task_t*t,const char*id,const char*k,uint32_t mr,uint64_t dl){if(!t)return CT_TASK_INVALID;memset(t,0,sizeof(*t));if(!cp(t->task_id,sizeof(t->task_id),id)||!cp(t->idempotency_key,sizeof(t->idempotency_key),k)){memset(t,0,sizeof(*t));return CT_TASK_INVALID;}t->state=CT_TASK_CREATED;t->max_retries=mr;t->deadline_ms=dl;t->generation=1;return CT_TASK_OK;}
ct_task_status_t ct_task_transition(ct_task_t*t,ct_task_state_t n,uint64_t now){if(!t||!invariant(t)||!vs(n))return CT_TASK_INVALID;if(n==t->state)return CT_TASK_DUPLICATE;if(ct_task_is_terminal(t)||!allowed(t->state,n))return CT_TASK_INVALID_TRANSITION;if(n!=CT_TASK_CANCELLED&&expired(t,now))return CT_TASK_DEADLINE_EXCEEDED;if(t->cancel_requested&&n!=CT_TASK_CANCELLED)return CT_TASK_INVALID_TRANSITION;if(t->generation==UINT64_MAX)return CT_TASK_INVALID;t->state=n;if(n==CT_TASK_CANCELLED)t->cancel_requested=true;bump(t);return CT_TASK_OK;}
ct_task_status_t ct_task_schedule_retry(ct_task_t*t,uint64_t now){ct_task_status_t s;if(!t||(t->state!=CT_TASK_RUNNING&&t->state!=CT_TASK_WAITING_TOOL))return CT_TASK_INVALID_TRANSITION;if(expired(t,now))return CT_TASK_DEADLINE_EXCEEDED;if(t->retry_count>=t->max_retries)return CT_TASK_RETRY_EXHAUSTED;s=ct_task_transition(t,CT_TASK_RETRY_WAIT,now);if(s==CT_TASK_OK)t->retry_count++;return s;}
ct_task_status_t ct_task_request_cancel(ct_task_t*t,uint64_t now){(void)now;if(!t||!invariant(t))return CT_TASK_INVALID;if(t->state==CT_TASK_CANCELLED||t->cancel_requested)return CT_TASK_DUPLICATE;if(ct_task_is_terminal(t))return CT_TASK_INVALID_TRANSITION;if(t->generation==UINT64_MAX)return CT_TASK_INVALID;t->cancel_requested=true;t->state=CT_TASK_CANCELLED;bump(t);return CT_TASK_OK;}
ct_task_status_t ct_task_apply_tool_result(ct_task_t*t,const char*k,const void*p,size_t n,uint64_t now){uint64_t s;if(!t||!invariant(t)||!k||(!p&&n))return CT_TASK_INVALID;s=sum64(p,n);if(t->has_tool_result&&!strcmp(t->tool_result_key,k))return t->tool_result_checksum==s?CT_TASK_DUPLICATE:CT_TASK_IDEMPOTENCY_CONFLICT;if(t->state!=CT_TASK_WAITING_TOOL)return CT_TASK_INVALID_TRANSITION;if(expired(t,now))return CT_TASK_DEADLINE_EXCEEDED;if(t->generation==UINT64_MAX||!cp(t->tool_result_key,sizeof(t->tool_result_key),k))return CT_TASK_INVALID;t->tool_result_checksum=s;t->has_tool_result=true;t->state=CT_TASK_RUNNING;bump(t);return CT_TASK_OK;}
static void enc(const ct_task_t*t,uint8_t b[PAYLOAD_SIZE]){uint8_t*p=b;memcpy(p,t->task_id,CT_TASK_ID_MAX);p+=CT_TASK_ID_MAX;memcpy(p,t->idempotency_key,CT_TASK_KEY_MAX);p+=CT_TASK_KEY_MAX;p32(&p,(uint32_t)t->state);p32(&p,t->retry_count);p32(&p,t->max_retries);p64(&p,t->deadline_ms);p64(&p,t->generation);*p++=t->cancel_requested;*p++=t->has_tool_result;memcpy(p,t->tool_result_key,CT_TASK_KEY_MAX);p+=CT_TASK_KEY_MAX;p64(&p,t->tool_result_checksum);}
static bool dec(ct_task_t*t,const uint8_t b[PAYLOAD_SIZE]){const uint8_t*p=b;uint32_t st;memset(t,0,sizeof(*t));memcpy(t->task_id,p,CT_TASK_ID_MAX);p+=CT_TASK_ID_MAX;memcpy(t->idempotency_key,p,CT_TASK_KEY_MAX);p+=CT_TASK_KEY_MAX;st=g32(&p);t->retry_count=g32(&p);t->max_retries=g32(&p);t->deadline_ms=g64(&p);t->generation=g64(&p);t->cancel_requested=*p++!=0;t->has_tool_result=*p++!=0;memcpy(t->tool_result_key,p,CT_TASK_KEY_MAX);p+=CT_TASK_KEY_MAX;t->tool_result_checksum=g64(&p);t->state=(ct_task_state_t)st;return invariant(t);}
static bool flushf(FILE*f){if(fflush(f))return false;
#ifdef _WIN32
 return _commit(_fileno(f))==0;
#else
 return fsync(fileno(f))==0;
#endif
}
ct_task_status_t ct_task_checkpoint_save(const ct_task_t*t,const char*path){uint8_t b[PAYLOAD_SIZE],h[HEADER_SIZE],oldb[PAYLOAD_SIZE],*q=h;char*tmp;size_t n;FILE*f=NULL;bool ok;int fd=-1;unsigned long pid;cp_lock lk;ct_task_t old;ct_task_status_t prior;if(!invariant(t)||!safe_path(path))return CT_TASK_INVALID;n=strlen(path);if(n>SIZE_MAX-80)return CT_TASK_INVALID;if(!lock_acquire(path,&lk))return CT_TASK_IO_ERROR;prior=ct_task_checkpoint_load(&old,path);if(prior==CT_TASK_OK){if(strcmp(old.task_id,t->task_id)||strcmp(old.idempotency_key,t->idempotency_key)){lock_release(&lk);return CT_TASK_IDEMPOTENCY_CONFLICT;}if(old.generation>t->generation){lock_release(&lk);return CT_TASK_STALE_GENERATION;}if(old.generation==t->generation){enc(&old,oldb);enc(t,b);lock_release(&lk);return memcmp(oldb,b,sizeof(b))==0?CT_TASK_DUPLICATE:CT_TASK_IDEMPOTENCY_CONFLICT;}}else if(prior==CT_TASK_UNSUPPORTED_VERSION){lock_release(&lk);return prior;}else if(prior==CT_TASK_IO_ERROR&&path_may_exist(path)){lock_release(&lk);return CT_TASK_IO_ERROR;}
#ifdef _WIN32
 pid=(unsigned long)GetCurrentProcessId();
#else
 pid=(unsigned long)getpid();
#endif
tmp=(char*)malloc(n+80);if(!tmp){lock_release(&lk);return CT_TASK_IO_ERROR;}snprintf(tmp,n+80,"%s.tmp.%lu.%llu.%p",path,pid,(unsigned long long)t->generation,(const void*)t);enc(t,b);memcpy(q,MAGIC,8);q+=8;p32(&q,CT_TASK_CHECKPOINT_VERSION);p32(&q,PAYLOAD_SIZE);p64(&q,sum64(b,sizeof(b)));
#ifdef _WIN32
fd=_open(tmp,_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY,_S_IREAD|_S_IWRITE);if(fd>=0)f=_fdopen(fd,"wb");
#else
fd=open(tmp,O_WRONLY|O_CREAT|O_EXCL
#ifdef O_NOFOLLOW
|O_NOFOLLOW
#endif
,0600);if(fd>=0)f=fdopen(fd,"wb");
#endif
if(!f){if(fd>=0){
#ifdef _WIN32
_close(fd);
#else
close(fd);
#endif
}free(tmp);lock_release(&lk);return CT_TASK_IO_ERROR;}ok=fwrite(h,1,sizeof(h),f)==sizeof(h)&&fwrite(b,1,sizeof(b),f)==sizeof(b)&&flushf(f);if(fclose(f))ok=false;if(ok){
#ifdef _WIN32
 ok=MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;
#else
 ok=rename(tmp,path)==0;
#endif
}if(!ok)remove(tmp);free(tmp);lock_release(&lk);return ok?CT_TASK_OK:CT_TASK_IO_ERROR;}
ct_task_status_t ct_task_checkpoint_load(ct_task_t*t,const char*path){uint8_t h[HEADER_SIZE],b[PAYLOAD_SIZE];const uint8_t*p;uint32_t v,n;uint64_t s;FILE*f;int x,close_rc;ct_task_t z;if(!t||!safe_path(path))return CT_TASK_INVALID;f=fopen(path,"rb");if(!f)return CT_TASK_IO_ERROR;if(fread(h,1,sizeof(h),f)!=sizeof(h)||memcmp(h,MAGIC,8)){fclose(f);return CT_TASK_CORRUPT_CHECKPOINT;}p=h+8;v=g32(&p);n=g32(&p);s=g64(&p);if(v!=CT_TASK_CHECKPOINT_VERSION){fclose(f);return CT_TASK_UNSUPPORTED_VERSION;}if(n!=PAYLOAD_SIZE||fread(b,1,sizeof(b),f)!=sizeof(b)){fclose(f);return CT_TASK_CORRUPT_CHECKPOINT;}x=fgetc(f);close_rc=fclose(f);if(close_rc||x!=EOF||sum64(b,sizeof(b))!=s||!dec(&z,b))return CT_TASK_CORRUPT_CHECKPOINT;*t=z;return CT_TASK_OK;}
