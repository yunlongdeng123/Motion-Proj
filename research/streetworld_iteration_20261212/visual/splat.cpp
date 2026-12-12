// CPU Gaussian compositor for the frozen S1 checkpoint. All coordinates are metric.
// The negative training FOV matters for footprint derivatives but not for centers.
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <array>
#include <vector>
#include <cstring>
#include <cstdint>
#include <immintrin.h>
using namespace std;
struct Raw {
 float x,y,z,alpha;
 float xx,xy,xz,yy,yz,zz;
 int tag;
};
struct View {
 float mat[16], dir[9], eye[3], dx[3],dy[3];
};
struct Spl {
 float x,y,a,b,c,opacity,z;
 int idx;
};
struct Key {
 float z;
 int p;
 bool operator<(Key o) const {return z<o.z||(z==o.z&&p<o.p);}
};
constexpr int W=480,H=320,U=W/16,V=H/16,NT=U*V;
struct Piece {
 vector<Spl> active;
 vector<int> cells[NT];
};
inline float edge_power(float x,float low,float high,float a,float b,float c){
 float y=min(high,max(low,-b*x/c));
 return x*x*a+y*(2*b*x+y*c);
}
inline bool disjoint(float x,float y,float a,float b,float c,float maxPower){
 float u=x-15,v=y-15;
 if(x>=0&&u<=0&&y>=0&&v<=0)return false;
 return edge_power(x,v,y,a,b,c)>maxPower&&edge_power(u,v,y,a,b,c)>maxPower&&
        edge_power(y,u,x,c,b,a)>maxPower&&edge_power(v,u,x,c,b,a)>maxPower;
}
static void depth_sort(vector<Key>& keys,vector<Key>& buf){
 if(keys.size()<128){sort(keys.begin(),keys.end());return;}
 buf.resize(keys.size());
 int bins[3][1024]={};uint32_t n=keys.size();
 for(auto k:keys){uint32_t i;memcpy(&i,&k.z,4);bins[0][i&1023]++;bins[1][i>>10&1023]++;bins[2][i>>20&1023]++;}
 for(int j=0;j<3;j++){
   int start=0;
   for(int& b:bins[j]){int size=b;b=start;start+=size;}
   for(uint32_t p=0;p<n;p++){uint32_t i;memcpy(&i,&keys[p].z,4);buf[bins[j][(i>>(10*j))&1023]++]=keys[p];}
   keys.swap(buf);
 }
}
inline float dot3(const float *u,float a,float b,float c){return u[0]*a+u[1]*b+u[2]*c;}
inline float quad(const Raw &p,const float *d,const float *e){
 return dot3(e,dot3(d,p.xx,p.xy,p.xz),dot3(d,p.xy,p.yy,p.yz),dot3(d,p.xz,p.yz,p.zz));
}
inline void sh3(const Raw &p,const View& v,const float *co,float shadow,float *out){
 float i=p.x-v.eye[0],j=p.y-v.eye[1],k=p.z-v.eye[2];
 float l=1.f/sqrtf(i*i+j*j+k*k);
 float x=l*dot3(v.dir,i,j,k), y=l*dot3(v.dir+3,i,j,k), z=l*dot3(v.dir+6,i,j,k);
 float xx=x*x,yy=y*y,zz=z*z;
 float d[16]={.2820947918f,-.4886025119f*y,.4886025119f*z,-.4886025119f*x,
  1.092548431f*x*y,-1.092548431f*y*z,.3153915653f*(2*zz-xx-yy),-1.092548431f*x*z,.5462742153f*(xx-yy),
  -.59004359f*y*(3*xx-yy),2.89061144f*x*y*z,-.4570458f*y*(4*zz-xx-yy),
  .37317633f*z*(2*zz-3*xx-3*yy),-.4570458f*x*(4*zz-xx-yy),1.44530572f*z*(xx-yy),-.59004359f*x*(xx-3*yy)};
 float a=0,b=0,c=0;
 #pragma omp simd reduction(+:a,b,c)
 for(int s=0;s<16;s++) {a+=d[s]*co[s*3];b+=d[s]*co[s*3+1];c+=d[s]*co[s*3+2];}
 out[0]=max(0.f,a+.5f)*shadow;out[1]=max(0.f,b+.5f)*shadow;out[2]=max(0.f,c+.5f)*shadow;
}
static inline __m512 v(float a){return _mm512_set1_ps(a);}
// Range reduction and a sixth-order polynomial over [-ln(2)/2,ln(2)/2].
static inline __m512 expneg(__m512 x){
 __m512 n=_mm512_roundscale_ps(x*v(1.442695041f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 __m512 z=x-n*v(.69314718056f);
 __m512 e=v(1)+z*(v(1)+z*(v(.5)+z*(v(1.f/6)+z*(v(1.f/24)+z*(v(1.f/120)+z*v(1.f/720))))));
 return _mm512_scalef_ps(e,n);
}
extern "C" void render(int threads,int n,float nearz,const Raw* raw,const float *coef,const float *shadow,const View* views,const float* K,const float *sky,unsigned char* rgb,float* depth,float* alpha,unsigned char *tag,double *stats){
 double t0=omp_get_wtime();
 vector<Piece> buckets(threads);
 #pragma omp parallel num_threads(threads)
 {
 int tid=omp_get_thread_num();auto& B=buckets[tid];B.active.reserve(n/(threads*3));
 #pragma omp for schedule(static)
 for(int i=0;i<n;i++){
   const Raw &p=raw[i];
   if(p.alpha<1.f/255)continue;
   auto &q=views[p.tag];const float *m=q.mat;
   float z=dot3(m+8,p.x,p.y,p.z)+m[11]; if(z<=nearz)continue;
   float inv=1/z;
   float x=(dot3(m,p.x,p.y,p.z)+m[3])*K[0]*inv+K[2]-.5f;
   float y=(dot3(m+4,p.x,p.y,p.z)+m[7])*K[4]*inv+K[5]-.5f;
   float s=inv*inv;
   float A=quad(p,q.dx,q.dx)*s+.3f,D=quad(p,q.dy,q.dy)*s+.3f,E=quad(p,q.dx,q.dy)*s;
   float det=A*D-E*E; if(det<=0)continue;
   float tr=.5f*(A+D);
   float r=ceilf(3*sqrtf(tr+sqrtf(max(.1f,tr*tr-det))));
   if(x+r<1||x-r>=W||y+r<1||y-r>=H)continue;
   int x0=max(0,int((x-r)/16)),x1=min(U,int((x+r+15)/16));
   int y0=max(0,int((y-r)/16)),y1=min(V,int((y+r+15)/16));
   if(x0>=x1||y0>=y1)continue;
   float a=D/det,b=-E/det,c=A/det;
   float maxPower=2.f*logf(255.f*p.alpha)+.001f;
   int pos=B.active.size();bool found=false;
   for(int iy=y0;iy<y1;iy++)for(int ix=x0;ix<x1;ix++){
     if(disjoint(x-16*ix,y-16*iy,a,b,c,maxPower))continue;
     B.cells[iy*U+ix].push_back(pos);found=true;
   }
   if(found)B.active.push_back({x,y,a,b,c,p.alpha,z,i});
 }
 }
 double t1=omp_get_wtime();long long num=0,tests=0,draws=0;
 for(auto& b:buckets)num+=b.active.size();
 #pragma omp parallel num_threads(threads) reduction(+:tests,draws)
 {
 vector<Key> keys,buf;
 vector<const Spl*> ps;
 const __m512 xp=_mm512_setr_ps(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
 #pragma omp for schedule(dynamic,1)
 for(int tile=0;tile<NT;tile++){
   int x0=(tile%U)*16,y0=(tile/U)*16;
   keys.clear();ps.clear();
   for(auto &B:buckets)for(int j:B.cells[tile]){
     const Spl &p=B.active[j];keys.push_back({p.z,int(ps.size())});ps.push_back(&p);
   }
   tests+=keys.size();depth_sort(keys,buf);
   __m512 trans[16],r[16],g[16],b[16],z[16],weight[32][16];__mmask16 active[16];
   unsigned int has=0;
   for(int y=0;y<16;y++){trans[y]=v(1);weight[0][y]=r[y]=g[y]=b[y]=z[y]=v(0);active[y]=65535;}
   int left=16;
   for(auto key:keys){
     const Spl &p=*ps[key.p];
     float px=p.x-x0,py=p.y-y0;
     float d=p.c-p.b*p.b/p.a;
     float ry=sqrtf(11.1f/max(1e-12f,d));
     int l=max(0,int(ceilf(py-ry))),h=min(15,int(floorf(py+ry)));if(l>h)continue;
     __m512 dx=xp-v(px),q=dx*dx*v(-.5f*p.a);
     int t=raw[p.idx].tag;bool used=false;float co[3];
     for(int y=l;y<=h;y++){
       if(active[y]==0)continue;
       float dy=y-py;
       __m512 power=q-dx*v(p.b*dy)-v(.5f*p.c*dy*dy);
       __mmask16 ok=active[y]&_mm512_cmp_ps_mask(power,v(-5.55f),_CMP_GE_OQ);
       if(!ok)continue;
       __m512 a=_mm512_min_ps(v(.99f),v(p.opacity)*expneg(_mm512_max_ps(v(-80),power)));
       ok&=_mm512_cmp_ps_mask(a,v(1.f/255),_CMP_GE_OQ);if(!ok)continue;
       __m512 u=trans[y]*(v(1)-a);
       __mmask16 live=_mm512_cmp_ps_mask(u,v(.0001f),_CMP_GE_OQ);
       active[y]&=~(ok&~live);if(!active[y])left--;
       ok&=live;if(!ok)continue;
       if(!used){sh3(raw[p.idx],views[t],coef+48*p.idx,shadow[p.idx],co);used=true;draws++;}
       if(t&&!(has&(1u<<t))){has|=(1u<<t);for(int k=0;k<16;k++)weight[t][k]=v(0);}
       __m512 w=_mm512_maskz_mul_ps(ok,a,trans[y]);trans[y]=_mm512_mask_mov_ps(trans[y],ok,u);
       r[y]+=w*v(co[0]);g[y]+=w*v(co[1]);b[y]+=w*v(co[2]);z[y]+=w*v(p.z);
       weight[t][y]+=w;
     }
     if(!left)break;
   }
   for(int y=0;y<16;y++){
     int j=(y+y0)*W+x0; __m512 best=weight[0][y]; __m512i label=_mm512_setzero_si512();
     for(unsigned a=has;a;a&=a-1){int t=__builtin_ctz(a);__mmask16 o=_mm512_cmp_ps_mask(weight[t][y],best,_CMP_GT_OQ);
       best=_mm512_max_ps(best,weight[t][y]);label=_mm512_mask_set1_epi32(label,o,t);}
     _mm512_mask_cvtepi32_storeu_epi8(tag+j,65535,label);
     __m512 strength=v(1)-trans[y];_mm512_storeu_ps(alpha+j,strength);
     _mm512_storeu_ps(depth+j,z[y]/_mm512_max_ps(v(1.e-6f),strength));
     for(int x=0;x<16;x++){
       int a=(j+x)*3;float f=trans[y][x];
       rgb[a]=min(255,max(0,int((b[y][x]+f*sky[a+2])*255+.5f)));
       rgb[a+1]=min(255,max(0,int((g[y][x]+f*sky[a+1])*255+.5f)));
       rgb[a+2]=min(255,max(0,int((r[y][x]+f*sky[a])*255+.5f)));
     }
   }
 }
 }
 stats[0]=t1-t0;stats[1]=omp_get_wtime()-t1;stats[2]=num;stats[3]=tests;stats[4]=draws;
}
