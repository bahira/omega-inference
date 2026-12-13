// Exact bounded-expert argmax kernel. Same integer score as learned_head.c:
//   z[j] = sum_k clip(b[k][j] + <h[k], w[k][j]>, -4S, 4S) * g[k]
// The output weight() is a monotone LUT of z, so the argmax of z is a max-weight
// token. This kernel certifies the exact argmax of z.
//
// For expert k with gate g_k and unread score vector s_k in [lo_k, hi_k]:
//   z_true[j] = z[j] + sum_{unread k} g_k*s_k[j]
// so with smax[j] = sum unread max(g_k*s_k[j]) and smin[j] = sum unread min(g_k*s_k[j]),
//   z_true[a] - z_true[j] >= z[a] - z[j] + smin[a] - smax[j]
// and a is certified when z[a]-z[j] > smax[j] - smin[a] for every j != a.
// Each score is bounded by the box [lo, hi] and by the ball of radius R around
// its centroid c: x_j <= c_j + R holds for any R at least the largest coordinate
// deviation (L_inf reach, L2 radius or L1 radius all qualify). Bounds must be
// truthful, and relative to the clipped score: each read score is clipped to
// +/-4S before it is accumulated, so lo/hi outside that range must still bound
// the clipped value.
// K, H and V are compile-time sizes; V-sized buffers live on the heap.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifndef K
#define K 8
#endif
#ifndef H
#define H 32
#endif
#ifndef V
#define V 96
#endif
#define S (16777216LL)
static int64_t clip(int64_t x,int64_t lo,int64_t hi){return x<lo?lo:x>hi?hi:x;}
// fills smax/smin (V entries each, caller scratch) from the unread experts
static void fill_bounds(int64_t*smax,int64_t*smin,const int64_t*g,const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,const unsigned char*read){
 memset(smax,0,V*sizeof(int64_t)); memset(smin,0,V*sizeof(int64_t));
 for(int k=0;k<K;k++)if(!read[k]){
  const int64_t*c=ctr+k*V; int64_t R=rad[k];
  for(int j=0;j<V;j++){
   int64_t ub=hi[k*V+j], ball=c[j]+R;  /* x_j <= c_j + R for any R >= max |x-c| */
   if(ball<ub)ub=ball;
   if(g[k]>=0){smax[j]+=g[k]*ub; smin[j]+=g[k]*lo[k*V+j];}
   else{smax[j]+=g[k]*lo[k*V+j]; smin[j]+=g[k]*ub;}
  }
 }
}
// returns 1 when a is the exact argmax (strict margin makes it unique)
static int certify(const int64_t*z,int64_t*smax,int64_t*smin,const int64_t*g,const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,const unsigned char*read,int *winner){
 fill_bounds(smax,smin,g,lo,hi,ctr,rad,read);
 int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
 for(int j=0;j<V;j++)if(j!=a&&z[a]-z[j]<=smax[j]-smin[a])return 0;
 *winner=a;return 1;
}
// adaptive exact argmax of z; reads_out = expert evaluations
int64_t lazy_argmax(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,
                    const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,int64_t *reads_out){
 int64_t *z=calloc(V,sizeof(int64_t)), *smax=calloc(V,sizeof(int64_t)), *smin=calloc(V,sizeof(int64_t)), threat[K]={0};
 unsigned char read[K]; memset(read,0,sizeof read);
 int64_t reads=0; int winner=0;
 if(!z||!smax||!smin){free(z);free(smax);free(smin);return -1;}
 fill_bounds(smax,smin,g,lo,hi,ctr,rad,read);
 for(int k=0;k<K;k++)if(g[k]){
  int64_t t=0;
  for(int j=0;j<V;j++){
   const int64_t*c=ctr+k*V; int64_t bb=hi[k*V+j], ball=c[j]+rad[k];
   if(ball<bb)bb=ball;
   int64_t s=g[k]>=0?g[k]*bb:g[k]*lo[k*V+j];
   if(s>t)t=s;
  }
  threat[k]=t;
 }
 for(;;){
  if(certify(z,smax,smin,g,lo,hi,ctr,rad,read,&winner)) break;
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
 *reads_out=reads; int res=winner; free(z); free(smax); free(smin); return res;
}
// dense reference: exact argmax of z, every expert read
int64_t dense_argmax(const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,int64_t *reads_out){
 int64_t *z=calloc(V,sizeof(int64_t)); int64_t reads=0;
 if(!z)return -1;
 for(int k=0;k<K;k++)if(g[k])for(int j=0;j<V;j++){
  int64_t v=b[k*V+j];for(int d=0;d<H;d++)v+=h[k*H+d]*w[(k*V+j)*H+d];
  if(v<-4*S||v>4*S)v=clip(v,-4*S,4*S);
  z[j]+=g[k]*v; reads++;
 }
 int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
 *reads_out=reads; int res=a; free(z); return res;
}
