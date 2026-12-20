"""Local Python handle for the optional S10 CPU actor built by build935.

Use a trusted local build directory. Never load code from an untrusted
shared library. Command scaling and robot transports are outside this API.
"""
from pathlib import Path
import ctypes as ct
import json,weakref,hashlib
import numpy as np

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
class Engine:
    def __init__(self,library,policy):
        path=Path(library).resolve()
        rec=json.loads((path.parent/'manifest.json').read_bytes())
        code=sha(Path(policy))
        if code!=rec['policy']or sha(path)!=rec['native']or sha(path.parent/'libonnxruntime.so.1')!=rec['sdk']:
            raise ValueError('policy, evaluator or SDK hash changed')
        lib=self.lib=ct.CDLL(str(path))
        lib.s10fast_policy.restype=lib.s10fast_error.restype=ct.c_char_p
        lib.s10fast_open.argtypes=[ct.c_char_p];lib.s10fast_open.restype=ct.c_void_p
        lib.s10fast_run.argtypes=[ct.c_void_p]*3;lib.s10fast_run.restype=ct.c_int
        lib.s10fast_close.argtypes=[ct.c_void_p];lib.s10fast_close.restype=None
        if lib.s10fast_policy().decode()!=code:raise ValueError('wrong compiled policy')
        self.ptr=lib.s10fast_open(code.encode())
        if not self.ptr:raise RuntimeError(lib.s10fast_error().decode())
        self.close=weakref.finalize(self,lib.s10fast_close,self.ptr)
    def run(self,outputs,inputs):
        if not self.close.alive or outputs not in (None,['actions']) or list(inputs)!=['obs']:
            raise ValueError('need active 57-to-16 SDK session')
        x=np.ascontiguousarray(inputs['obs'],dtype='f')
        if x.shape!=(1,57):raise ValueError(x.shape)
        y=np.empty((1,16),'f')
        if self.lib.s10fast_run(self.ptr,x.ctypes.data,y.ctypes.data):
            raise RuntimeError(self.lib.s10fast_error().decode())
        return [y]
