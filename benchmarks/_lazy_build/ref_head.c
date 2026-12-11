#include <stdint.h>
#include <string.h>
#define K 8
#define H 32
#define V 96
#define S (16777216LL)
#define G 4096LL
#define U (S*G)
static uint64_t next(uint64_t *s){uint64_t z=(*s+=UINT64_C(0x9e3779b97f4a7c15));z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);return z^(z>>31);}
static uint64_t below(uint64_t *s,uint64_t n){uint64_t t=(uint64_t)(-n)%n,r;do{r=next(s);}while(r<t);return r%n;}
static int64_t clip(int64_t x,int64_t lo,int64_t hi){return x<lo?lo:x>hi?hi:x;}
static uint64_t weight(int64_t z,const int64_t*lut){ // floor division for negatives
 int64_t v=z*32+U/2, q=v/U; if(v<0&&v%U)q--; return lut[clip(q+128,0,256)];
}
static uint64_t token(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,const int64_t*lut,int j,int64_t *reads){int64_t z=0;for(int k=0;k<K;k++)if(g[k]){int64_t v=b[k*V+j];for(int d=0;d<H;d++)v+=h[k*H+d]*w[(k*V+j)*H+d];z+=clip(v,-4*S,4*S)*g[k];(*reads)++;}return weight(z,lut);}
static int locate(const uint64_t *cum,uint64_t u){int l=0,r=V;while(l<r){int m=(l+r)/2;if(cum[m]<=u)l=m+1;else r=m;}return l;}
static int full(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,const int64_t*lut,uint64_t*seed,int64_t*reads){uint64_t cum[V],s=0;for(int j=0;j<V;j++)cum[j]=(s+=token(h,g,w,b,lut,j,reads));return locate(cum,below(seed,s));}

int64_t ref_token(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,const int64_t*lut,int j){
 int64_t reads=0; return (int64_t)token(h,g,w,b,lut,j,&reads);}
