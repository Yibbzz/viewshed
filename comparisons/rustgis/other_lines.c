#include <math.h>
// both=0: RustGIS bilinear (major-axis steps only). both=1: also the crossings of the other grid lines (R3).
static double at(const float*z,int n,double c,double r){double c0=floor(c),r0=floor(r),tx=c-c0,ty=r-r0;int a=c0,b=r0;double s=0;
 if((1-tx)*(1-ty)!=0)s+=(1-tx)*(1-ty)*z[b*n+a]; if(tx*(1-ty)!=0)s+=tx*(1-ty)*z[b*n+a+1]; if((1-tx)*ty!=0)s+=(1-tx)*ty*z[(b+1)*n+a]; if(tx*ty!=0)s+=tx*ty*z[(b+1)*n+a+1]; return s;}
void run(const float*z,int n,int oc,int or_,double h,double cx,int both,unsigned char*o){
 double K=1/(2*6371000.0*7/6),z0=z[or_*n+oc]+h;
 for(int r=0;r<n;r++)for(int c=0;c<n;c++){int dc=c-oc,dr=r-or_;double D=hypot(dc*cx,dr*cx);int v=1;
  if(D>0){double T=(z[r*n+c]-D*D*K-z0)/D;int ad=dc<0?-dc:dc,ar=dr<0?-dr:dr,mx=ad>ar?ad:ar,mn=ad>ar?ar:ad;
   for(int f=0;f<=both&&v;f++){int m=f?mn:mx;for(int s=1;s<m;s++){double t=(double)s/m,d=D*t;
     double zi=at(z,n,oc+(double)((long)dc*s)/m,or_+(double)((long)dr*s)/m);
     if((zi-d*d*K-z0)/d>T){v=0;break;}}}}
  o[r*n+c]=v;}}
