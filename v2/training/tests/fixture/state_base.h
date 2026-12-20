// Offline stand-up test fixture. No hardware or middleware headers.
// Only the methods consumed by the pinned StandUpState are provided.
#pragma once
#include "control_parameters.h"
#include "basic_function.hpp"

struct ControllerData {
    VecXf q=VecXf::Zero(16);
    VecXf v=VecXf::Zero(16);
    double timestamp=0.;
    MatXf motor=MatXf::Zero(16,5);
    UserCommand user{};
    RobotMotionState motion=RobotMotionState::WaitingForStand;
    VecXf GetJointPosition() const {return q;}
    VecXf GetJointVelocity() const {return v;}
    double GetInterfaceTimeStamp() const {return timestamp;}
    void SetJointCommand(const MatXf& values){motor=values;}
    UserCommand* GetUserCommand(){return &user;}
    void UpdateCurrentState(RobotMotionState status){motion=status;}
};
class StateBase {
protected:
    std::shared_ptr<ControllerData> ri_ptr_,uc_ptr_;
    std::shared_ptr<ControlParameters> cp_ptr_;
    ControllerData& msfb_;
public:
    StateBase(RobotName name,const std::string&,std::shared_ptr<ControllerData> data):
         ri_ptr_(data),uc_ptr_(data),cp_ptr_(std::make_shared<ControlParameters>(name)),msfb_(*data){}
    virtual ~StateBase()=default;
};
