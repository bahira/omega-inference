// Batched exact bounded-expert argmax kernel for the learned head
// (K experts, V tokens, H hidden), same integer score as learned_head.c:
//   z[b][j] = sum_k clip(b[k][j] + <h[b][k], w[k][j]>, -4S, 4S) * g[b][k]
// The output LUT is monotone, so the max-weight token is the argmax of z.
//
// For unread expert k with score s_k in [lo_k, hi_k]:
//   z_true[a] - z_true[j] >= z[a] - z[j] + smin[a] - smax[j]
// where smax/smin sum the max/min contribution of the unread experts. a is
// certified when z[a]-z[j] > smax[j]-smin[a] for every j != a. The two arrays
// are kept incrementally: reading expert k subtracts its bound once, so each
// step is O(V). Scores are bounded by the box [lo, hi] and by the L1 ball around
// the centroid. Bounds must be truthful.
#include <stdint.h>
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
static void add_bounds(int64_t*smax,int64_t*smin,const int64_t*g,const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,int k,int sign){
 const int64_t*c=ctr+k*V; int64_t R=rad[k];
 for(int j=0;j<V;j++){
  int64_t aj=c[j]<0?-c[j]:c[j], ub=hi[k*V+j], ball=c[j]+(R-aj);
  if(ball<ub)ub=ball;
  if(g[k]>=0){smax[j]+=sign*g[k]*ub; smin[j]+=sign*g[k]*lo[k*V+j];}
  else{smax[j]+=sign*g[k]*lo[k*V+j]; smin[j]+=sign*g[k]*ub;}
 }
}
static int certify(const int64_t*z,const int64_t*smax,const int64_t*smin,int *winner){
 int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
 for(int j=0;j<V;j++)if(j!=a&&z[a]-z[j]<=smax[j]-smin[a])return 0;
 *winner=a;return 1;
}
// h: n*K*H, g: n*K, out: n winners, evals: n expert counts
void lazy_argmax_batch(int n,const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,
                       const int64_t*lo,const int64_t*hi,const int64_t*ctr,const int64_t*rad,
                       int32_t*out,int32_t*evals){
 int64_t threat[K];
 for(int k=0;k<K;k++){
  const int64_t*c=ctr+k*V; int64_t R=rad[k], t=0;
  for(int j=0;j<V;j++){
   int64_t aj=c[j]<0?-c[j]:c[j], bb=hi[k*V+j], ball=c[j]+(R-aj);
   if(ball<bb)bb=ball;
   int64_t s=g[k]>=0?g[k]*bb:g[k]*lo[k*V+j];
   if(s>t)t=s;
  }
  threat[k]=t;
 }
 for(int i=0;i<n;i++){
  const int64_t*hh=h+(int64_t)i*K*H, *gg=g+(int64_t)i*K;
  int64_t z[V]; int64_t smax[V], smin[V];  memset(z,0,sizeof z); memset(smax,0,sizeof smax); memset(smin,0,sizeof smin);
  unsigned char read[K]; memset(read,0,sizeof read);
  for(int k=0;k<K;k++)if(gg[k])add_bounds(smax,smin,gg,lo,hi,ctr,rad,k,1);
  int winner=0, reads=0;
  for(;;){
   if(certify(z,smax,smin,&winner)) break;
   int pick=-1; int64_t best=0;
   for(int k=0;k<K;k++)if(!read[k]&&gg[k])if(pick<0||threat[k]>best){best=threat[k];pick=k;}
   if(pick<0)break;
   add_bounds(smax,smin,gg,lo,hi,ctr,rad,pick,-1);
   for(int j=0;j<V;j++){
    int64_t v=b[pick*V+j];for(int d=0;d<H;d++)v+=hh[pick*H+d]*w[(pick*V+j)*H+d];
    if(v<-4*S||v>4*S)v=clip(v,-4*S,4*S);
    z[j]+=gg[pick]*v;
   }
   read[pick]=1; reads++;
  }
  if(!certify(z,smax,smin,&winner)){winner=0;for(int j=1;j<V;j++)if(z[j]>z[winner])winner=j;}
  out[i]=winner; evals[i]=reads;
 }
}
// dense reference, batched
void dense_argmax_batch(int n,const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,int32_t*out,int32_t*evals){
 for(int i=0;i<n;i++){
  const int64_t*hh=h+(int64_t)i*K*H, *gg=g+(int64_t)i*K;
  int64_t z[V]; memset(z,0,sizeof z); int reads=0;
  for(int k=0;k<K;k++)if(gg[k])for(int j=0;j<V;j++){
   int64_t v=b[k*V+j];for(int d=0;d<H;d++)v+=hh[k*H+d]*w[(k*V+j)*H+d];
   if(v<-4*S||v>4*S)v=clip(v,-4*S,4*S);
   z[j]+=gg[k]*v; reads++;
  }
  int a=0;for(int j=1;j<V;j++)if(z[j]>z[a])a=j;
  out[i]=a; evals[i]=reads;
 }
}
