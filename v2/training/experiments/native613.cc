// Training-only driver for scalar610. Exactly one owner per Python process.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <exception>

namespace {
thread_local std::string message;
struct Region {
  Ort::Session session;
  std::vector<Ort::Value> x, y;
  std::vector<const char *> in, out;
  std::vector<Ort::AllocatedStringPtr> names;
  static Ort::SessionOptions config(){
    Ort::SessionOptions opt;
    opt.SetIntraOpNumThreads(1);
    opt.SetInterOpNumThreads(1);
    opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    opt.SetLogSeverityLevel(3);
    opt.DisableCpuMemArena();
    return opt;
  }
  Region(const Ort::Env& env,const char* file,float* arena,const int64_t* pos,size_t nx,size_t ny)
      :session(env,file,config()){
    if(nx!=session.GetInputCount() || ny!=session.GetOutputCount())
      throw std::runtime_error("arity");
    Ort::AllocatorWithDefaultOptions alloc;
    auto cpu=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    for(size_t j=0;j<nx+ny;++j){
      auto info=j<nx?session.GetInputTypeInfo(j):session.GetOutputTypeInfo(j-nx);
      auto type=info.GetTensorTypeAndShapeInfo();
      if(type.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("float input required");
      size_t len=type.GetElementCount();
      if(len!=static_cast<size_t>(pos[2*j+1])) throw std::runtime_error("shape");
      auto dims=type.GetShape();
      auto array=Ort::Value::CreateTensor<float>(cpu,arena+pos[2*j],len,dims.data(),dims.size());
      if(j<nx){
        names.emplace_back(session.GetInputNameAllocated(j,alloc));
        x.emplace_back(std::move(array));
        in.push_back(names.back().get());
      } else {
        names.emplace_back(session.GetOutputNameAllocated(j-nx,alloc));
        y.emplace_back(std::move(array));
        out.push_back(names.back().get());
      }
    }
  }
  void operator()(){
    session.Run(Ort::RunOptions{nullptr},in.data(),x.data(),x.size(),out.data(),y.data(),y.size());
  }
};
struct Context {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"s10-training"};
  using Callback=int(*)(int);
  using Compute=int(*)(float*,Callback);
  float* buf;
  Compute dispatch;
  std::vector<std::unique_ptr<Region>> code;
  Context(float* arena,Compute d):buf(arena),dispatch(d){}
};
thread_local Context* active=nullptr;
int region(int k){
  try { (*active->code.at(k))();return 0;}
  catch(const std::exception& e){message=e.what();return 1;}
}
}
extern "C" const char* last_err(){return message.c_str();}
extern "C" Context* acquire(const char* lib,const char* version,float* arena,Context::Compute fn){
  try{
    auto ptr=dlopen(lib,RTLD_NOW|RTLD_LOCAL);
    if(!ptr) throw std::runtime_error(dlerror());
    auto get=reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(ptr,"OrtGetApiBase"));
    if(!get||std::string(get()->GetVersionString())!=version)
      throw std::runtime_error("incompatible ORT");
    const OrtApi* api=get()->GetApi(ORT_API_VERSION);
    if(!api)throw std::runtime_error("API mismatch");
    Ort::InitApi(api);
    return new Context(arena,fn);
  }catch(const std::exception& e){message=e.what();return nullptr;}
}
extern "C" int append(Context* c,const char* path,const int64_t* pos,size_t nx,size_t ny){
  try{
    c->code.emplace_back(std::make_unique<Region>(c->env,path,c->buf,pos,nx,ny));
    return 0;
  }catch(const std::exception& e){message=e.what();return 1;}
}
extern "C" int evaluate(Context* c){
  active=c;
  int rc=c->dispatch(c->buf,region);
  active=nullptr;
  return rc;
}
extern "C" void dispose(Context* c){delete c;}
