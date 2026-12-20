// Batched evaluation of one policy period in the official MuJoCo XML.
// The Python owner keeps each model and state alive for the whole call.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstdint>

namespace {
constexpr int kOrder[16] = {0,1,2,12,3,4,5,13,6,7,8,14,9,10,11,15};
constexpr float kStand[16] = {
    .05f,-.35f,.65f,0, -.05f,-.35f,.65f,0, .05f,.35f,-.65f,0, -.05f,.35f,-.65f,0};
constexpr float kScale[4] = {.125f,.25f,.25f,5.f};
inline double yaw(const double *q) {
    return std::atan2(2*(q[3]*q[6]+q[4]*q[5]),1-2*(q[5]*q[5]+q[6]*q[6]));
}
inline void observe(mjData *d, float *o, const float *act) {
    double rot[9];
    mju_quat2Mat(rot,d->sensordata);
    for(int j=0;j<3;j++){
        o[j]=.25*d->sensordata[7+j];
        o[j+3]=-rot[6+j];
    }
    for(int j=0;j<16;j++){
        const int k=kOrder[j];
        o[9+k]= j%4==3 ? 0 : d->qpos[7+j]-kStand[j];
        o[25+k]=.05*d->qvel[6+j];
        o[41+k]=act[k];
    }
}
// rows of out have 48 entries, all in SI units.
// 0..2 body velocities, 3 height, 4..5 tilt components, 6..8 gyro,
// 9 rms delta leg speed, 10 torque peak, 11 mean abs mechanical power,
// 12..27 individual mean squared torque, 28..43 individual max torque,
// 44 mean squared leg velocity, 45 rms leg setpoint increment,
// 46 count of solver warnings, 47 vertical speed.
// Aggregate all points on each tire before taking maxima. A peak from
// one contact point alone changes as the collision manifold changes.
template<bool boxes=false>
inline void contact_sample(const mjModel* m,const mjData* d,double* samples,float* record=nullptr) {
    double force[4]={}, values[6];
    for(int k=0;k<d->ncon;k++){
        const mjContact& c=d->contact[k];
        if(c.geom[0]<0 || c.geom[1]<0)continue;
        int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
        if(a && b)continue;
        if constexpr(boxes) {
            // In the obstacle fixtures, the base floor is a plane. Each
            // step or beam is a box attached to the static world body.
            const int world=c.geom[a ? 1 : 0];
            if(m->geom_type[world]!=mjGEOM_BOX)continue;
        }
        int body=a+b;
        for(int j=0;j<4;j++){
            if(body==m->jnt_bodyid[4+4*j]){
                mj_contactForce(m,d,k,values);
                force[j]+=values[0];
                break;
            }
        }
    }
    if constexpr(boxes) {
        for(int j=0;j<4;j++)record[j]=static_cast<float>(force[j]);
        return;
    }
    double total=0.;
    for(int j=0;j<4;j++){
        samples[j]+=force[j];
        samples[4+j]=std::max(samples[4+j],force[j]);
        total+=force[j];
    }
    samples[8]+=total*total;
    samples[9]=std::max(samples[9],total);
}
template<bool record=false,bool boxes=false>
inline void run(const mjModel* m,mjData* d,const float *act,float* o,float* out,
                const float* cfg,int decimation,float* ground=nullptr) {
    const double x0=d->qpos[0],y0=d->qpos[1],z0=d->qpos[2],yaw0=yaw(d->qpos);
    const double dt=m->opt.timestep*decimation;
    double qdes[16],dqdes[16],dq0[16],qold[16],vold[16],kp[16],kd[16];
    double tau2[16]={},peak[16]={},energy=0.,delta=0.;
    double loads[10]={};
    for(int j=0;j<16;j++){
        const int k=kOrder[j];
        const bool wheel=j%4==3;
        const float goal=kStand[j]+kScale[j%4]*act[k];
        const float last=kStand[j]+kScale[j%4]*o[41+k];
        qdes[j]=wheel ? 0 : goal;
        dqdes[j]=wheel ? goal : 0;
        qold[j]=wheel ? 0 : last;
        vold[j]=wheel ? last : 0;
        kp[j]=wheel ? 0 : 80.*cfg[0];
        kd[j]=wheel ? .8*cfg[2] : 2.*cfg[1];
        dq0[j]=d->qvel[6+j];
        if(!wheel)delta+=(qdes[j]-qold[j])*(qdes[j]-qold[j]);
    }
    for(int sub=0;sub<decimation;sub++){
        const double *qcmd=(sub<cfg[3]?qold:qdes);
        const double *vcmd=(sub<cfg[3]?vold:dqdes);
        for(int j=0;j<16;j++)
            d->ctrl[j]=kp[j]*(qcmd[j]-d->qpos[7+j])+kd[j]*(vcmd[j]-d->qvel[6+j]);
        mj_step(m,d);
        if constexpr(record)contact_sample(m,d,loads);
        if constexpr(boxes)contact_sample<true>(m,d,nullptr,ground+4*sub);
        for(int j=0;j<16;j++){
            const double v=d->qfrc_actuator[6+j];
            tau2[j]+=v*v;
            peak[j]=std::max(peak[j],std::abs(v));
            energy+=std::abs(v*d->qvel[6+j]);
        }
    }
    if constexpr(record){
        for(int j=0;j<10;j++)ground[j]=loads[j]/((j<4 || j==8)?decimation:1);
    }
    observe(d,o,act);
    const double yaw1=yaw(d->qpos);
    const double angle=std::remainder(yaw1-yaw0,2*M_PI);
    const double s=std::sin(yaw0+angle*.5),c=std::cos(yaw0+angle*.5);
    out[0]=((d->qpos[0]-x0)*c+(d->qpos[1]-y0)*s)/dt;
    out[1]=((d->qpos[1]-y0)*c-(d->qpos[0]-x0)*s)/dt;
    out[2]=angle/dt;
    out[3]=d->qpos[2];out[4]=-o[4]; out[5]=o[3];
    for(int j=0;j<3;j++) out[6+j]=o[j]*4;
    double dv=0.,maxv=0.,velocity=0.;
    for(int j=0;j<16;j++){
        if(j%4!=3){
            const double v=d->qvel[6+j];
            dv+=(v-dq0[j])*(v-dq0[j]);
            velocity+=v*v;
        }
        maxv=std::max(maxv,peak[j]);
        out[12+j]=tau2[j]/decimation;out[28+j]=peak[j];
    }
    out[9]=std::sqrt(dv/12.);out[10]=maxv;out[11]=energy/decimation;
    out[44]=velocity/12.;out[45]=std::sqrt(delta/12.);
    out[46]=0;
    for(int i=0;i<mjNWARNING;i++)out[46]+=d->warning[i].number;
    out[47]=(d->qpos[2]-z0)/dt;
}
}
extern "C" int version(){return mj_version();}
extern "C" void step_boxes(int n,int threads,const intptr_t* ms,const intptr_t* ds,const float* act,
                         float* obs,float* out,const float* params,int decimation,float* boxes){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++)
        run<false,true>(reinterpret_cast<const mjModel*>(ms[i]),reinterpret_cast<mjData*>(ds[i]),
            act+16*i,obs+57*i,out+48*i,params+4*i,decimation,boxes+4*decimation*i);
}
extern "C" void step_contact(int n,int threads,const intptr_t* ms,const intptr_t* ds,const float* act,
                         float* obs,float* out,const float* params,int decimation,float* ground){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++)
        run<true>(reinterpret_cast<const mjModel*>(ms[i]),reinterpret_cast<mjData*>(ds[i]),
            act+16*i,obs+57*i,out+48*i,params+4*i,decimation,ground+10*i);
}
extern "C" void step_all(int n,int threads,const intptr_t* ms,const intptr_t* ds,const float* act,
                         float* obs,float* out,const float* params,int decimation){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++)
        run(reinterpret_cast<const mjModel*>(ms[i]),reinterpret_cast<mjData*>(ds[i]),
            act+16*i,obs+57*i,out+48*i,params+4*i,decimation);
}
