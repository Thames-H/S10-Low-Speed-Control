// Exercise the unmodified upstream stand-up and policy classes in memory.
// Inputs are simulated state packets. There is no DDS or hardware transport.
#include <array>
#include <stdexcept>
#include <memory>
#include <algorithm>
#include "s10_policy_runner.hpp"
#include "standup_state.hpp"

namespace {
thread_local std::string last_error;

struct Replay {
    std::shared_ptr<ControllerData> io=std::make_shared<ControllerData>();
    qw::StandUpState stand{RobotName::S10,"offline",io};
    S10PolicyRunner policy;
    RobotBasicState robot;
    bool started=false,inference=false;
    static constexpr int direction[16]={1,1,-1,1,1,-1,1,-1,-1,1,-1,1,-1,-1,1,-1};
    static constexpr int degrees[16]={-35,-145,156,0,35,-145,156,0,-35,145,-156,0,35,145,-156,0};
    explicit Replay(const char* path):policy("offline",path) {
        if(policy.decimation_!=4)throw std::runtime_error("Unexpected decimation");
    }
    void tick(const float* input,int mode,double seconds,float* out) {
        for(int i=0;i<16;i++){
            robot.joint_pos(i)=input[i]*direction[i]+degrees[i]/180.*M_PI;
            robot.joint_vel(i)=input[i+16]*direction[i];
        }
        io->q=robot.joint_pos;
        io->v=robot.joint_vel;
        io->timestamp=seconds;
        for(int i=0;i<3;i++){
            robot.base_rpy(i)=Deg2Rad(input[32+i]);
            robot.base_omega(i)=input[35+i];
        }
        robot.base_rot_mat=RpyToRm(robot.base_rpy);
        auto& command=io->user;
        command.forward_vel_scale=input[38];
        command.side_vel_scale=input[39];
        command.turnning_vel_scale=input[40];
        if(!mode){
            if(inference)throw std::runtime_error("Unexpected reverse state transition");
            command.target_mode=uint8_t(RobotMotionState::StandingUp);
            if(!started){stand.OnEnter();started=true;}
            stand.Run();
        } else {
            command.target_mode=uint8_t(RobotMotionState::RLControlMode);
            if(!inference){if(started)stand.OnExit();policy.OnEnter();inference=true;}
            io->motor=policy.getRobotAction(robot,command).ConvertToMat();
        }
        if(!io->motor.allFinite())throw std::runtime_error("Nonfinite command");
        for(int i=0;i<16;i++){
            // Mirror S10Interface::SetJointCommand, then return to the
            // simulator, which performs the direction and offset conversion.
            out[i]=i%4==3 ? 0.f : io->motor(i,0);
            out[16+i]=(io->motor(i,1)-Deg2Rad(degrees[i]))*direction[i];
            out[32+i]=io->motor(i,2);
            out[48+i]=io->motor(i,3)*direction[i];
            out[64+i]=io->motor(i,4)*direction[i];
        }
    }
};
}
extern "C" {
const char* replay_error(){return last_error.c_str();}
Replay* replay_start(const char* path){
    try {return new Replay(path);}
    catch(const std::exception& e){last_error=e.what();return nullptr;}
}
int replay_tick(Replay* p,const float* input,int mode,double t,float* out){
    try {p->tick(input,mode,t,out);return 0;}
    catch(const std::exception& e){last_error=e.what();return 1;}
}
void replay_close(Replay* p){delete p;}
}
