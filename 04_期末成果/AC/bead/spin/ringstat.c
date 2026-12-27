/* All N tuning samples and both populations are advanced explicitly.
   A constant + cosine kernel needs just three sums, even with rectification.
   No reconstruction of state from projections. */
#include <math.h>
#define MAXN 512
static const double G=3.0344818955335735;
static inline void rhs(int n,const double *d,const double *u,const double *e,const double *i,double *a,double *b,double cap,double *diag){
    double r0=0,rx=0,ry=0;
    for(int j=0;j<n;j++){
        double r=e[j]-1.05*i[j];
        r0+=r;rx+=r*d[2*j];ry+=r*d[2*j+1];
    }
    for(int j=0;j<n;j++){
        double r=8./n*(r0+.8*(rx*d[2*j]+ry*d[2*j+1]));
        double p=r+u[j], q=r+.25*u[j];
        if(p>diag[0])diag[0]=p; if(q>diag[0])diag[0]=q;
        if(p>cap || q>cap) diag[1]+=(p>cap)+(q>cap);
        if(p<0)p=0;if(q<0)q=0;if(p>cap)p=cap;if(q>cap)q=cap;
        a[j]=p-e[j];b[j]=q-i[j];
    }
}
void ring(int n,int frames,double tau,double cap,const double *d,const double *u,double *out,double *diag){
    double e[MAXN]={0},i[MAXN]={0},em[MAXN],im[MAXN],a[MAXN],b[MAXN];
    double h=.05/20/tau;
    for(int f=0;f<frames;f++){
        for(int l=0;l<20;l++){
            rhs(n,d,u+f*n,e,i,a,b,cap,diag+f*2);
            for(int j=0;j<n;j++){em[j]=e[j]+.5*h*a[j];im[j]=i[j]+.5*h*b[j];}
            rhs(n,d,u+f*n,em,im,a,b,cap,diag+f*2);
            for(int j=0;j<n;j++){e[j]+=h*a[j];i[j]+=h*b[j];}
        }
        double x=0,y=0;
        for(int j=0;j<n;j++){x+=e[j]*d[2*j];y+=e[j]*d[2*j+1];}
        out[2*f]=x*(4./n/G);out[2*f+1]=y*(4./n/G);
    }
}
void four(int frames,double tau,const double *u,double *out){
    double e[2]={0},i[2]={0},h=.05/20/tau;
    for(int f=0;f<frames;f++){
        for(int j=0;j<2;j++){
            double x=u[2*f+j],a=e[j],b=i[j];
            for(int l=0;l<20;l++){
                double ae=a+.5*h*(2.2*a-3.36*b+x);
                double bi=b+.5*h*(3.2*a-4.36*b+.25*x);
                a+=h*(2.2*ae-3.36*bi+x);
                b+=h*(3.2*ae-4.36*bi+.25*x);
            }
            e[j]=a;i[j]=b;out[2*f+j]=a/G;
        }
    }
}
