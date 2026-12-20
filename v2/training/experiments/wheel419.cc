// Sample tire kinematics at the end of a 20 ms policy interval.
// In Euler MuJoCo, position-dependent fields and cvel describe the
// instant *before* the last 1 ms integration. This function is read-only.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
namespace {
inline double dot(const double* u,const double* v){
    return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
}
inline void column(double*y,const double*A){
    y[0]=A[2];y[1]=A[5];y[2]=A[8];
}
inline void tires(const mjModel*m,const mjData*d,const int* ids,float* y) {
    const int floor=ids[0];
    double N[3];
    column(N,d->geom_xmat+9*floor);
    for(int k=0;k<4;k++){
        const int g=ids[1+k],type=m->geom_type[g];
        double axis[3],arm[3],vel[6];
        column(axis,d->geom_xmat+9*g);
        const double nz=dot(axis,N);
        const double scale=std::sqrt(std::max(1.e-12,1.-nz*nz));
        const double r=m->geom_size[g*3],half=m->geom_size[g*3+1];
        const double rad=(type==mjGEOM_CYLINDER)?r*scale+half*std::abs(nz):
                         (type==mjGEOM_CAPSULE)?r+half*std::abs(nz):r;
        const double* center=d->geom_xpos+3*g;
        const double z=dot(center,N)-dot(d->geom_xpos+3*floor,N);
        y[k]=float(z-rad);
        for(int j=0;j<3;j++)axis[j]=(axis[j]-N[j]*nz)/scale;
        mj_objectVelocity(m,d,mjOBJ_GEOM,g,vel,0);
        double normal=0.,slide=0.,square=0.;
        for(int i=0;i<d->ncon;i++){
            const mjContact& c=d->contact[i];
            if(!((c.geom[0]==floor && c.geom[1]==g)||(c.geom[1]==floor && c.geom[0]==g)))continue;
            double force[6],w[3];
            mj_contactForce(m,d,i,force);
            for(int j=0;j<3;j++)arm[j]=c.pos[j]-center[j];
            mju_cross(w,vel,arm);
            const double slip=dot(w,axis)+dot(vel+3,axis);
            normal+=force[0];slide+=force[0]*std::abs(slip);square+=force[0]*slip*slip;
        }
        y[k+4]=float(normal);
        y[k+8]=float(slide);
        y[k+12]=float(square);
    }
}
}
extern "C" void inspect_419(int n,const intptr_t*ms,const intptr_t*ds,
                            const int*ids,float*out){
    for(int j=0;j<n;j++)
        tires(reinterpret_cast<const mjModel*>(ms[j]),reinterpret_cast<const mjData*>(ds[j]),ids+5*j,out+16*j);
}
