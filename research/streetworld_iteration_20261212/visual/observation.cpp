// Project each surface in its own reference frame. Compute cubemap sky for optical rotation.
#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void sample(int n,const double* M,const float* z,const unsigned char* t,float* u,float* v,float* d){
 for(int i=0;i<n;i++){
   auto m=M+12*t[i];int x=i%416,y=i/416;
   double sz=z[i];
   auto row=[=](int k){return sz*(m[k]*x+m[k+1]*y+m[k+2])+m[k+3];};
   double Z=row(8),s=1./max(.1,Z);
   u[i]=float(s*row(0));v[i]=float(s*row(4));d[i]=float(Z);
 }
}
static int lookup(float a,float b,float c,float& u,float& v){
 float x=fabsf(a),y=fabsf(b),z=fabsf(c);
 if(x>=y&&x>=z){u=(a>0?-c:c)/x;v=-b/x;return a>0?0:1;}
 if(y>=z){u=a/y;v=(b>0?c:-c)/y;return b>0?2:3;}
 u=(c>0?a:-a)/z;v=-b/z;return c>0?4:5;
}
static int coord(float a){return max(0,min(1023,int((a+1)*512)));}
static int indexOf(int f,int i,int j){
 if(unsigned(i)>=1024||unsigned(j)>=1024){
    if(unsigned(i)>=1024&&unsigned(j)>=1024)return -1;
    float x=(i+.5f)/512-1,y=(j+.5f)/512-1,u,v;
    float a[6]={1,-1,x,x,x,-x};
    float b[6]={-y,-y,1,-1,-y,-y};
    float c[6]={-x,x,y,-y,1,-1};
    f=lookup(a[f],b[f],c[f],u,v);i=coord(u);j=coord(v);
 }
 return 3*((f*1024+j)*1024+i);
}
extern "C" void sky_image(int threads,const float* M,const float* env,float *sky){
 #pragma omp parallel for num_threads(threads)
 for(int i=0;i<320*480;i++){
   int x=i%480,y=i/480;
   auto ray=[=](int j){return x*M[j]+y*M[j+1]+M[j+2];};
   float u,v;
   int f=lookup(ray(0),ray(6),-ray(3),u,v);
   u=(u+1)*512-.5f;v=(v+1)*512-.5f;
   int l=int(floorf(u)),t=int(floorf(v));u-=l;v-=t;
   int p[4]={indexOf(f,l,t),indexOf(f,l+1,t),indexOf(f,l,t+1),indexOf(f,l+1,t+1)};
   for(int k=0;k<3;k++){
      float a[4],sum=0;int j=-1;
      for(int h=0;h<4;h++){if(p[h]<0){j=h;continue;} a[h]=env[p[h]+k];sum+=a[h];}
      if(j>=0)a[j]=sum/3;
      sky[3*i+k]=((1-u)*a[0]+u*a[1])*(1-v)+((1-u)*a[2]+u*a[3])*v;
   }
 }
}
