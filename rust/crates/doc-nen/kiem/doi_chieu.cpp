// Reference side of the cross-check: runs the published C++ headers (Qwen4-nen source, unpacked in
// the include path) and writes raw f32 results. See kiem/README.md.
//   doi_chieu ben   <file> <offset> <size> <n> <rows> <cols> <seed> <out>
//   doi_chieu table <file> <offset> <size> <stride> <out>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include "tra2.h"
#include "tra_cb.h"
#include "bang.h"
#include "ztab.h"
static uint64_t S; static float rnd(){ S=S*6364136223846793005ull+1442695040888963407ull; return (float)(S>>40)/(float)(1<<23)-1.f; }
int main(int c,char**v){
  std::string m=v[1]; int fd=open(v[2],O_RDONLY); off_t end=lseek(fd,0,SEEK_END); const uint8_t*p=(const uint8_t*)mmap(0,end,PROT_READ,MAP_SHARED,fd,0)+atoll(v[3]); size_t size=atoll(v[4]);
  if(m=="ben"){ int n=atoi(v[5]),R=atoi(v[6]),C=atoi(v[7]); S=atoll(v[8]); FILE*o=fopen(v[9],"wb"); const uint32_t*H=(const uint32_t*)p,*tab=H+16; int P=H[2],nb=C/256;
    std::vector<uint8_t> LB(9000*nb+64); uint8_t*L=(uint8_t*)(((uintptr_t)LB.data()+63)&~63ull); std::vector<float> x(C),y(R);
    for(int e=0;e<n;e++){ for(auto&q:x)q=rnd(); for(auto&q:y)q=0;
      if(C==512) for(int z=0;z<2;z++){ uint32_t t=tab[e*P+z]; int d=BEN_D(t),ss=BEN_SS(t); if(!d)continue; ben_mklut(&x[z*256],d,ss,TRA_CB[d],L); for(int g=0;g<R/32;g++) ben_g32(p+BEN_POS(t)+g*ben_blk(ss),ss,L,&y[g*32]); }
      else for(int g=0;g<R/32;g++){ uint32_t t=tab[e*P+g]; int d=BEN_D(t); if(!d)continue; int ss=BEN_SB[d]; for(int z=0;z<nb;z++){ ben_mklut(&x[z*256],d,ss,TRA_CB[d],L); ben_g32(p+BEN_POS(t)+z*ben_blk(ss),ss,L,&y[g*32]); } }
      fwrite(y.data(),4,R,o); }
    fclose(o); return 0; }
  uint64_t stride=atoll(v[5]); FILE*o=fopen(v[6],"wb"); float y[128];
  if(!memcmp(p,"BANG",4)){ bg_t b; if(!bg_mo(&b,p))return 1; for(uint64_t r=0;r<b.N;r+=stride){ bg_hang_ra(&b,r,y); fwrite(y,4,128,o); } }
  else { static ZTable z; if(const char*e=z.open(p,size)){puts(e);return 1;} for(uint64_t r=0;r<z.H.rows;r+=stride){ z.row(r,y); for(unsigned j=0;j<z.width;j++){uint32_t u;memcpy(&u,&y[j],4);u+=0x7fff+((u>>16)&1);u&=0xffff0000u;memcpy(&y[j],&u,4);} fwrite(y,4,z.width,o); } }
  fclose(o); return 0; }
