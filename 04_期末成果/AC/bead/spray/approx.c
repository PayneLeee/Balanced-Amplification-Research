#include <math.h>
/* Rapid development grid for surface RMSE. Radius and azimuth use uniform midpoint quadrature.
   Lookup table for exp(-x), checked against the exact final direct integration. */
#define R 7
#define A 48
#define SPEED 1024
#define L (24*SPEED)
void loss(int n,int nt,double *xy,double sig,double Q,double *out){
    double vx[A],vy[A],w[R],sum=0,sd=0.5/(sig*sig),mul=Q*sd/(M_PI*nt);
    double tab[L+1];
    for(int i=0;i<=L;i++)tab[i]=exp(-1.*i/SPEED);
    for(int a=0;a<A;a++){vx[a]=cos(2*M_PI*(a+.5)/A);vy[a]=sin(2*M_PI*(a+.5)/A);}
    for(int j=0;j<R;j++){w[j]=33.+16.*(j+.5)/R;sum+=w[j];}
    for(int k=0;k<n;k++){
        double H[A][R]={{0}};
        for(int t=0;t<nt;t++){
            double x=xy[0],y=xy[1],d=x*x+y*y;
            xy+=2;
            for(int a=0;a<A;a++){
                double z=2.*(vx[a]*x+vy[a]*y);
                if(d+41*(41-z)>64.*sig*sig)continue;
                for(int j=0;j<R;j++){
                    double ix=(d+w[j]*(w[j]-z))*sd*SPEED;
                    int s=(int)ix;
                    if(s<0||s>=L)continue;
                    H[a][j]+=tab[s]+(ix-s)*(tab[s+1]-tab[s]);
                }
            }
        }
        double t=0;
        for(int a=0;a<A;a++)for(int j=0;j<R;j++){double u=H[a][j]*mul-1.;t+=u*u*w[j];}
        out[k]=t/(A*sum);
    }
}
