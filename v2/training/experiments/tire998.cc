// Instrument the existing SDK-scale MuJoCo step only in the training runner.
// Measure slip at the contact point with the pre-integration velocity. This
// matches truth418, including the force weighting and timing of the Jacobian.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
thread_local double* totals;
inline void measured_step(const mjModel* m,mjData* d) {
    // The S10 has one floating base and sixteen actuated joints.
    double v[22],J[3*22],normal[4]{};
    std::copy_n(d->qvel,22,v);
    mj_step(m,d);
    for(int j=0;j<d->ncon;++j) {
        const auto& c=d->contact[j];
        if(c.geom[0]<0||c.geom[1]<0)continue;
        int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
        if(a && b)continue;
        int body=a+b, k=0;
        for(;k<4;++k)if(body==m->jnt_bodyid[4+4*k])break;
        if(k==4){totals[12]+=1.;continue;}
        double wrench[6],u[3];
        mj_contactForce(m,d,j,wrench);
        mj_jac(m,d,J,nullptr,c.pos,body);
        mju_mulMatVec(u,J,v,3,22);
        const int g=c.geom[a?0:1];
        const double* R=d->geom_xmat+9*g;
        const double vx=mju_dot3(u,c.frame+3),vy=mju_dot3(u,c.frame+6);
        const double cross=(u[0]*R[2]+u[1]*R[5])/std::max(.001,std::sqrt(std::max(0.,1.-R[8]*R[8])));
        const double f=wrench[0];
        normal[k]+=f;
        totals[0]+=f;
        totals[1]+=f*(vx*vx+vy*vy);
        totals[2]+=f*cross*cross;
        totals[3]+=f*std::abs(cross);
        totals[4+k]+=f*std::hypot(vx,vy);
        totals[13+k]+=f;
        if(f<0.)totals[12]+=1.;
    }
    double sum=0.;
    for(double f:normal){sum+=f;totals[8]=std::max(totals[8],f);}
    totals[9]+=sum*sum;
    totals[10]+=d->qpos[2];
    totals[11]+=d->qpos[2]*d->qpos[2];
    for(int j=0;j<16;++j)if(j%4!=3){
        double dv=d->qvel[6+j]-v[6+j];
        totals[17]+=dv*dv/12.;
    }
}
}
#define mj_step measured_step
#include "../s10/physics.cc"
#undef mj_step
extern "C" int tire_step(const mjModel* m,mjData* d,const float *act,float* obs,
                        float* stats,const float* cfg,double* result){
    if(m->nv!=22 || m->nq!=23 || m->nu!=16 || m->opt.timestep!=.001)return -1;
    totals=result;
    std::fill_n(result,18,0.);
    run(m,d,act,obs,stats,cfg,20);
    totals=nullptr;
    return (result[12]!=0.||stats[46]!=0.)?-2:0;
}
