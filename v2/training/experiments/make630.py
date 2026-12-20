"""Build the optional training-only simulator with a replaceable actor.

Only an in-memory inference callback changes. Retain the upstream stand,
user packet, observation conversion, recurrent state and motor commands.
Do not use this callback for the final independent SDK comparison.
"""
from pathlib import Path
import subprocess
def main():
    build=Path('build/learn630');build.mkdir(parents=True,exist_ok=True)
    src=Path('sources/s10_policy_runner.hpp').read_text()
    hook='    VecXf Onnx_infer(VecXf current_observation){'
    assert src.count(hook)==1
    src=src.replace('class S10PolicyRunner : public PolicyRunnerBase {','''
using Train630Actor = int(*)(const float*,float*);
static thread_local Train630Actor actor630=nullptr;
extern "C" void offline_actor630(Train630Actor f){actor630=f;}
class S10PolicyRunner : public PolicyRunnerBase {''')
    src=src.replace(hook,hook+'''
        if(actor630){
            VecXf action(action_dim);
            if(actor630(current_observation.data(),action.data()))
                throw std::runtime_error("training actor failure");
            return action;
        }''')
    file=build/'s10_policy_runner.hpp';file.write_text(src)
    args=['g++','-std=c++17','-fPIC','-shared','-O3','-Wall','-Wextra','-Werror',
          '-isystem',str(build),'-isystem','/usr/include/eigen3','-isystem','sources/sdk-ort/include',
          '-isystem','sources','-isystem','sources/sdk-runner','-Itests/fixture',
          'tests/sdk_runner.cc','sources/sdk-runner/s10_control_parameters.cpp',
          '-Lsources/sdk-ort/lib','-Wl,-rpath,$ORIGIN','-l:libonnxruntime.so.1.22.0',
          '-o','build/learn630-new.so']
    subprocess.run(args,check=True)
    Path('build/learn630-new.so').replace('build/learn630.so')
if __name__=='__main__':main()
