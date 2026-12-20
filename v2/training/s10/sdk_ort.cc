// Offline compatibility probe for the x86 ONNX Runtime bundled in S10 SDK.
// Input and output buffers are owned by the caller. No ROS or robot I/O.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
Ort::Env& environment(){
    static Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"S10_offline");
    return env;
}
struct Runner {
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    explicit Runner(const char* file) {
        options.SetIntraOpNumThreads(4);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        session=std::make_unique<Ort::Session>(environment(),file,options);
        Ort::AllocatorWithDefaultOptions allocator;
        if (session->GetInputCount()!=1 || session->GetOutputCount()!=1 ||
            std::string(session->GetInputNameAllocated(0,allocator).get())!="obs" ||
            std::string(session->GetOutputNameAllocated(0,allocator).get())!="actions")
            throw std::invalid_argument("Invalid ONNX interface");
        auto in=session->GetInputTypeInfo(0);
        auto out=session->GetOutputTypeInfo(0);
        auto is=in.GetTensorTypeAndShapeInfo();
        auto os=out.GetTensorTypeAndShapeInfo();
        if(is.GetShape()!=std::vector<int64_t>{1,57} || os.GetShape()!=std::vector<int64_t>{1,16} ||
           is.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
           os.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::invalid_argument("Expected 57 input and 16 output floats");
    }
    void eval(float* x,float* y) {
        const std::array<int64_t,2> shape={1,57};
        const char* inputs[]={"obs"};
        const char* outputs[]={"actions"};
        Ort::Value tensor=Ort::Value::CreateTensor<float>(mem,x,57,shape.data(),shape.size());
        auto z=session->Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
        std::copy_n(z[0].GetTensorData<float>(),16,y);
    }
};
}
extern "C" {
const char* s10_error(){return error.c_str();}
const char* s10_version(){return OrtGetApiBase()->GetVersionString();}
Runner* s10_load(const char* file){
    try {return new Runner(file);}
    catch(const std::exception& e) {error=e.what();return nullptr;}
}
int s10_infer(Runner* handle,float* x,float* y){
    try {handle->eval(x,y);return 0;}
    catch(const std::exception& e) {error=e.what();return 1;}
}
void s10_free(Runner* handle){delete handle;}
}
