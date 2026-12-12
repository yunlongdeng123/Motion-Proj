// Input and output cameras share intrinsics. Map each foreground surface through its actor transform.
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
extern "C" void project(const uint8_t *image, const float *depth, const uint8_t *owner,
    const double *transforms, const double *K, int w, int h, uint8_t *rgb, float *weight){
  std::vector<float> zbuf(w*h, 1e6f), sum(w*h*3, 0.f);
  const double fx=K[0], fy=K[4], cx=K[2], cy=K[5];
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
    int i=y*w+x;
    double z=depth[i], a=(x-cx)*z/fx, b=(y-cy)*z/fy;
    auto T=transforms+16*owner[i];
    float d=T[8]*a+T[9]*b+T[10]*z+T[11];
    if(d<=.2f) continue;
    double u=(T[0]*a+T[1]*b+T[2]*z+T[3])*fx/d+cx;
    double v=(T[4]*a+T[5]*b+T[6]*z+T[7])*fy/d+cy;
    int iu=std::floor(u), iv=std::floor(v);
    for(int k=0;k<4;k++){
      int l=iu+(k&1), t=iv+(k>>1);
      if(l<0 || t<0 || l>=w || t>=h) continue;
      int j=t*w+l;
      float wt=(1.-std::abs(u-l))*(1.-std::abs(v-t));
      if(wt<.004f || d>zbuf[j]+.025f*d) continue;
      if(d<zbuf[j]-.025f*d){
        weight[j]=0;
        for(int c=0;c<3;c++) sum[3*j+c]=0;
      }
      zbuf[j]=std::min(zbuf[j],d);
      weight[j]+=wt;
      for(int c=0;c<3;c++) sum[3*j+c]+=wt*image[3*i+c];
    }
  }
  for(int j=0;j<w*h;j++) if(weight[j]>0)
     for(int c=0;c<3;c++) rgb[3*j+c]=std::lround(sum[3*j+c]/weight[j]);
}
