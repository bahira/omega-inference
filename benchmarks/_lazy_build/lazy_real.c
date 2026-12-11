// Exact bounded-expert argmax kernel for the learned head (K=8 experts, V=96
// tokens, H=32 hidden). Same integer score as learned_head.c:
//   z[j] = sum_k clip(b[k][j] + <h[k], w[k][j]>, -4S, 4S) * g[k]
// The output weight() is a monotone LUT of z, so the argmax of z is a max-weight
// token. This kernel certifies the exact argmax of z.
//
// For expert k with gate g_k and unread score vector s_k in [lo_k, hi_k]:
//   z[j] = sum_{unread k} g_k*s_k[j] + sum_{read k} g_k*v_k[j]
// so per j the unread part is bounded by sum g_k*(g_k>=0 ? hi : lo)[j], and by
// the L1 ball <c,q>+|q|*R of each expert. a is certified when z[a]-z[j] exceeds
// that slack for every j != a (strict, so a is the unique argmax).
// Bounds must be truthful: unread experts are only assumed to respect them.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define K 1
#define H 896
#define V 151936
#define S (16777216LL)
static int64_t clip(int64_t x,int64_t lo,int64_t hi){return x<lo?lo:x>hi?hi:x;}
// one sparse pass over the unread experts; returns 1 when the winner is certified
static int certify(const int64_t*z,const int64_t*g,const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,const unsigned char*read,int *winner){
 int64_t slack[V]={0};
 for(int k=0;k<K;k++)if(!read[k]){
  const int64_t*c=ctr+k*V; int64_t R=rad[k];
  for(int j=0;j<V;j++){
   int64_t aj=c[j]<0?-c[j]:c[j], b=hi[k*V+j], ball=c[j]+(R-aj);
   if(ball<b)b=ball;
   slack[j]+=g[k]>=0?g[k]*b:g[k]*lo[k*V+j];
  }
 }
 int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
 for(int j=0;j<V;j++)if(j!=a&&z[a]-z[j]<=slack[j])return 0;
 *winner=a;return 1;
}
// adaptive exact argmax of z; reads_out = expert evaluations
int64_t lazy_argmax(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,
                    const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,int64_t *reads_out){
 int64_t *z=calloc(V,sizeof(int64_t)); int64_t threat[K]={0};
 unsigned char read[K]; memset(read,0,sizeof read);
 int64_t reads=0; int winner=0;
 if(!z)return -1;
 for(int k=0;k<K;k++)if(g[k]){
  const int64_t*c=ctr+k*V; int64_t R=rad[k];
  for(int j=0;j<V;j++){
   int64_t aj=c[j]<0?-c[j]:c[j], bb=hi[k*V+j], ball=c[j]+(R-aj);
   if(ball<bb)bb=ball;
   int64_t s=g[k]>=0?g[k]*bb:g[k]*lo[k*V+j];
   if(s>threat[k])threat[k]=s;
  }
 }
 for(;;){
  if(certify(z,g,lo,hi,ctr,rad,read,&winner)) break;
  int pick=-1; int64_t best=0;
  for(int k=0;k<K;k++)if(!read[k]&&g[k])if(pick<0||threat[k]>best){best=threat[k];pick=k;}
  if(pick<0){winner=0;for(int j=1;j<V;j++)if(z[j]>z[winner])winner=j; break;}
  for(int j=0;j<V;j++){
   int64_t v=b[pick*V+j];for(int d=0;d<H;d++)v+=h[pick*H+d]*w[(pick*V+j)*H+d];
   if(v<-4*S||v>4*S)v=clip(v,-4*S,4*S);
   z[j]+=g[pick]*v; reads++;
  }
  read[pick]=1;
 }
 *reads_out=reads; int res=winner; free(z); return res;
}
// dense reference: exact argmax of z, every expert read
int64_t dense_argmax(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,int64_t *reads_out){
 int64_t z[V]={0}; int64_t reads=0;
 for(int k=0;k<K;k++)if(g[k])for(int j=0;j<V;j++){
  int64_t v=b[k*V+j];for(int d=0;d<H;d++)v+=h[k*H+d]*w[(k*V+j)*H+d];
  if(v<-4*S||v>4*S)v=clip(v,-4*S,4*S);
  z[j]+=g[k]*v; reads++;
 }
 int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
 *reads_out=reads; return a;
}
