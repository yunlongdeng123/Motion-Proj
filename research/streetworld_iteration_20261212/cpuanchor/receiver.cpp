// Single-threaded CPU shadow factors. Candidate rejection uses the light-normal plane.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void factors_cpu(int n,int m,const float* xyz,const float* u,const float* v,
  const int32_t* order,const float* axis,const float* ctr,const float* rot,
  const float* half,const float* strength,float softness,float *out) {
 std::fill(out,out+n,1.f);
 for(int j=0;j<m;++j){
  const float a=strength[j]; if(a<=0.f) continue;
  const float *p=ctr+j*3,*R=rot+j*9,*h=half+j*3;
  float center[2],bound[2],d[3];
  for(int z=0;z<3;z++){
   const float *t=axis+z*3;
   float b=20.f*softness+.001f;
   for(int k=0;k<3;k++) {
    float dot=t[0]*R[k]+t[1]*R[3+k]+t[2]*R[6+k];
    if(z<2)b+=std::abs(dot)*h[k];else d[k]=dot;
   }
   if(z<2){center[z]=p[0]*t[0]+p[1]*t[1]+p[2]*t[2];bound[z]=b;}
  }
  int first=std::lower_bound(u,u+n,center[0]-bound[0])-u;
  int end=std::upper_bound(u,u+n,center[0]+bound[0])-u;
  for(int i=first;i<end;i++) {
   if(std::abs(v[i]-center[1])>bound[1])continue;
   const float *x=xyz+3*i;
   float lo=0.f,hi=1.e6f;
   for(int k=0;k<3;k++){
    float q=(x[0]-p[0])*R[k]+(x[1]-p[1])*R[3+k]+(x[2]-p[2])*R[6+k];
    if(std::abs(d[k])<1.e-6f) {if(std::abs(q)>h[k]){hi=-1.e6f;break;}continue;}
    float t0=(-h[k]-q)/d[k],t1=(h[k]-q)/d[k];
    lo=std::max(lo,std::min(t0,t1));hi=std::min(hi,std::max(t0,t1));
   }
   if((lo-hi)<20.f*softness)out[order[i]]*=1.f-a/(1.f+std::exp((lo-hi)/softness));
  }
 }
 for(int i=0;i<n;i++)out[i]=.2f+.8f*out[i];
}
