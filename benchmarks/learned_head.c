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
// mode 0 dense direct; mode 1 adaptive; mode 2 dense reference with the same rejection tape.
void run(int n,const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,const int64_t*lut,const int64_t*lo,const int64_t*hi,int mode,uint64_t seed,int64_t*out,int64_t*stats){uint64_t env[V],s=0;for(int j=0;j<V;j++)env[j]=(s+=hi[j]);int64_t reads=0,tries=0,fall=0;
 for(int i=0;i<n;i++){const int64_t*hh=h+i*K*H,*gg=g+i*K; if(!mode){out[i]=full(hh,gg,w,b,lut,&seed,&reads);continue;} uint64_t vals[V]={0}; if(mode==2)for(int j=0;j<V;j++)vals[j]=token(hh,gg,w,b,lut,j,&reads);int j=-1;
 for(int t=0;t<128;t++){int k=locate(env,below(&seed,s));uint64_t u=below(&seed,hi[k]);tries++;if(mode==1&&u<(uint64_t)lo[k]){j=k;break;}if(!vals[k])vals[k]=token(hh,gg,w,b,lut,k,&reads);if(u<vals[k]){j=k;break;}}
 if(j<0){fall++;uint64_t cum[V],s2=0;for(int k=0;k<V;k++){if(!vals[k])vals[k]=token(hh,gg,w,b,lut,k,&reads);cum[k]=(s2+=vals[k]);}j=locate(cum,below(&seed,s2));}out[i]=j;}
 stats[0]=reads;stats[1]=tries;stats[2]=fall;}
void dense_weights(int n,const int64_t*h,const int64_t*g,const int64_t*w,const int64_t*b,const int64_t*lut,int64_t*out){int64_t reads=0;for(int i=0;i<n;i++)for(int j=0;j<V;j++)out[i*V+j]=token(h+i*K*H,g+i*K,w,b,lut,j,&reads);}
