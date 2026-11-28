#include <stdint.h>
// 1 <= n <= 131072; 0 <= l <= h <= 2^20; 1 <= M <= 2^24.
// Selected tokens encoded in mask (0/1). Fixed token index order.
int cdf_cert(const uint32_t*l,const uint32_t*h,const uint8_t*mask,int n,int j,uint32_t u,uint32_t M){if(n<1||n>131072||j<0||j>=n||!mask[j]||!M||M>(1u<<24)||u>=M)return 0;uint64_t lp=0, hp=0,la=0,ha=0,lj=l[j];for(int i=0;i<n;i++){if(l[i]>h[i]||h[i]>(1u<<20)||mask[i]>1)return 0;if(!mask[i])continue;if(i<j){lp+=l[i];hp+=h[i];}if(i>j){la+=l[i];ha+=h[i];}}return (uint64_t)u*(lj+la)>=(uint64_t)(M-u)*hp&&(uint64_t)(M-u)*(lp+lj)>(uint64_t)u*ha;}
