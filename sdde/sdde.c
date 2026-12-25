/* Euler-Maruyama kernel for the stochastic electromechanical SDDE model (M):
     dX = Y dt
     dY = [-b Y - k1 X + k3 X^3 - k5 X^5 - kap V - th I + c1 X(t-tau1) + c2 Y(t-tau2) + A sin(w t)] dt + sig dB
     dV = (d1 Y - mu1 V) dt,   dI = (d2 Y - mu2 I) dt
   Sign convention follows P05 (k3=4.5 gives the double well).
   History: arrays hx,hy of length M+1 with M=max(m1,m2) (value at t=-M h ... 0), or NULL for constant (x0,y0).
   Noise: if dBext != NULL it must hold nsteps increments sig*sqrt(h)*N(0,1) (already scaled); else xoshiro256+.
   Outputs (sub-sampled every `sub` steps incl. t=0): X,Y,V,I (length nsteps/sub+1) and dW (length nsteps/sub,
   the sum of sig*dB over each sampling interval). */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
static uint64_t s[4];
static inline uint64_t rotl(const uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(void){const uint64_t r=s[0]+s[3],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static void seed(uint64_t z){for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t x=z;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;s[i]=x^(x>>31);}}
static int have=0; static double spare;
static inline double gauss(void){ if(have){have=0;return spare;}
  double u1,u2; do{u1=(nxt()>>11)*0x1.0p-53;}while(u1<=0); u2=(nxt()>>11)*0x1.0p-53;
  double r=sqrt(-2*log(u1)); spare=r*sin(2*M_PI*u2); have=1; return r*cos(2*M_PI*u2);}
/* p: beta,k1,k3,k5,kap,th,d1,mu1,d2,mu2,c1,c2,tau1,tau2,sig,A,w,x0,y0,v0,i0 */
typedef struct{double b,k1,k3,k5,kap,th,d1,mu1,d2,mu2,c1,c2,t1,t2,sig,A,w,x0,y0,v0,i0;} P;

int sdde_path(const double*par,double h,long nsteps,int sub,uint64_t sd,const double*dBext,
              const double*hx,const double*hy,double*oX,double*oY,double*oV,double*oI,double*odW){
  P q; memcpy(&q,par,sizeof(P)); seed(sd); have=0;
  long m1=lround(q.t1/h), m2=lround(q.t2/h); long M=(m1>m2?m1:m2); long L=M+2;
  double *bx=malloc(L*sizeof(double)),*by=malloc(L*sizeof(double));
  for(long i=0;i<L;i++){bx[i]=q.x0;by[i]=q.y0;}
  if(hx&&hy){ for(long i=0;i<=M;i++){bx[i]=hx[i];by[i]=hy[i];} }
  long pos=M; double X=bx[pos],Y=by[pos],V=q.v0,I=q.i0; double sh=sqrt(h); long k=0; double acc=0;
  oX[0]=X;oY[0]=Y;oV[0]=V;oI[0]=I;
  for(long n=0;n<nsteps;n++){
    double Xd1=bx[((pos-m1)%L+L)%L], Yd2=by[((pos-m2)%L+L)%L];
    double t=n*h; double X2=X*X;
    double drift=-q.b*Y-q.k1*X+q.k3*X2*X-q.k5*X2*X2*X-q.kap*V-q.th*I+q.c1*Xd1+q.c2*Yd2+q.A*sin(q.w*t);
    double dB = dBext ? dBext[n] : q.sig*sh*gauss(); acc+=dB;
    double Xn=X+h*Y, Yn=Y+h*drift+dB, Vn=V+h*(q.d1*Y-q.mu1*V), In=I+h*(q.d2*Y-q.mu2*I);
    X=Xn;Y=Yn;V=Vn;I=In; pos=(pos+1)%L; bx[pos]=X; by[pos]=Y;
    if((n+1)%sub==0){k++; oX[k]=X;oY[k]=Y;oV[k]=V;oI[k]=I;odW[k-1]=acc;acc=0;}
    if(!isfinite(X)){free(bx);free(by);return -1;}
  }
  free(bx);free(by); return 0;}

/* gram(): sum over samples (every `sub` steps after burn-in) of z z^T with
   z=[Y,X,X^2,X^3,X^4,X^5,V,I,X(t-tau1),Y(t-tau2),Y(t-tau1),1,(Y_{k+1}-Y_k)/Delta] (13 columns), constant history.
   Used for Fisher information via time averages. */
int sdde_gram(const double*par,double h,long nsteps,long burn,int sub,uint64_t sd,double*G){
  P q; memcpy(&q,par,sizeof(P)); seed(sd); have=0;
  long m1=lround(q.t1/h), m2=lround(q.t2/h); long L=(m1>m2?m1:m2)+2;
  double *bx=malloc(L*sizeof(double)),*by=malloc(L*sizeof(double));
  for(long i=0;i<L;i++){bx[i]=q.x0;by[i]=q.y0;}
  double X=q.x0,Y=q.y0,V=q.v0,I=q.i0; long pos=0; double sh=sqrt(h);
  double z[13]; int pend=0; double Yprev=0; double Del=sub*h;
  memset(G,0,169*sizeof(double));
  for(long n=0;n<nsteps;n++){
    double Xd1=bx[((pos-m1)%L+L)%L], Yd2=by[((pos-m2)%L+L)%L], Yd1=by[((pos-m1)%L+L)%L];
    if(n>=burn && (n-burn)%sub==0){
      if(pend){ z[12]=(Y-Yprev)/Del; for(int a=0;a<13;a++) for(int c=a;c<13;c++) G[a*13+c]+=z[a]*z[c]; }
      double X2=X*X; z[0]=Y;z[1]=X;z[2]=X2;z[3]=X2*X;z[4]=X2*X2;z[5]=X2*X2*X;z[6]=V;z[7]=I;
      z[8]=Xd1;z[9]=Yd2;z[10]=Yd1;z[11]=1.0; Yprev=Y; pend=1; }
    double t=n*h; double X2=X*X;
    double drift=-q.b*Y-q.k1*X+q.k3*X2*X-q.k5*X2*X2*X-q.kap*V-q.th*I+q.c1*Xd1+q.c2*Yd2+q.A*sin(q.w*t);
    double dB=q.sig*sh*gauss();
    double Xn=X+h*Y, Yn=Y+h*drift+dB, Vn=V+h*(q.d1*Y-q.mu1*V), In=I+h*(q.d2*Y-q.mu2*I);
    X=Xn;Y=Yn;V=Vn;I=In; pos=(pos+1)%L; bx[pos]=X; by[pos]=Y;
    if(!isfinite(X)){free(bx);free(by);return -1;}
  }
  for(int a=0;a<13;a++) for(int c=0;c<a;c++) G[a*13+c]=G[c*13+a];
  free(bx);free(by); return 0;}
