"""Python interface to the offline S10 SDK ONNX compatibility probe."""
import ctypes as ct
from pathlib import Path
import os
import weakref
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
lib=ct.CDLL(str(ROOT/'build/sdk_ort.so'))
lib.s10_error.restype=lib.s10_version.restype=ct.c_char_p
lib.s10_load.argtypes=[ct.c_char_p]
lib.s10_load.restype=ct.c_void_p
lib.s10_infer.argtypes=[ct.c_void_p]*3
lib.s10_infer.restype=ct.c_int
lib.s10_free.argtypes=[ct.c_void_p]
lib.s10_free.restype=None
VERSION=lib.s10_version().decode()
if VERSION!='1.22.0':
    raise RuntimeError('Unexpected bundled ONNX Runtime '+VERSION)

class Session:
    def __init__(self,path):
        self._handle=lib.s10_load(os.fsencode(path))
        if not self._handle:
            raise RuntimeError(lib.s10_error().decode())
        self.close=weakref.finalize(self,lib.s10_free,self._handle)
    def run(self,outputs,inputs):
        if not self.close.alive or outputs not in (None,['actions']) or list(inputs)!=['obs']:
            raise ValueError('Need active session with obs -> actions')
        x=np.ascontiguousarray(inputs['obs'],dtype='f')
        if x.shape!=(1,57):raise ValueError(x.shape)
        y=np.empty((1,16),'f')
        if lib.s10_infer(self._handle,x.ctypes.data,y.ctypes.data):
            raise RuntimeError(lib.s10_error().decode())
        return [y]
