"""Use unchanged ORT kernels for nonlinear reductions and the learned heads."""
from . import scalar610 as ref
import numpy as np
from pathlib import Path
import ctypes as ct
import json
import onnxruntime as ort
import weakref

class Engine:
    def __init__(self,folder):
        spec=self.spec=json.loads((folder/'spec.json').read_bytes())
        if ort.__version__!=spec['version']:raise ValueError('ORT version')
        mem=np.zeros(spec['volume']+16,'f')
        off=(-mem.ctypes.data%64)//4
        self.buf=mem[off:off+spec['volume']]
        self.views={k:self.buf[i:i+int(np.prod(d))].reshape(d)for k,(i,d)in spec['slots'].items()}
        self.obs=self.views['obs'];self.par=self.views['par'];self.out=self.views[spec['output']]
        self.code=ct.CDLL(str((folder/'model.so').absolute()))
        lib=self.lib=ct.CDLL(str(Path('build/native613.so').absolute()))
        root=Path(ort.__file__).resolve().parent/'capi'
        ortpath=root/('libonnxruntime.so.'+ort.__version__)
        assert ortpath.is_file()
        u=ct.c_void_p;b=ct.c_char_p;l=ct.c_size_t
        lib.last_err.restype=b
        lib.acquire.argtypes=[b,b,u,u]
        lib.acquire.restype=u
        lib.dispose.argtypes=[u];lib.dispose.restype=None
        lib.append.argtypes=[u,b,u,l,l];lib.append.restype=ct.c_int
        lib.evaluate.argtypes=[u];lib.evaluate.restype=ct.c_int
        self.ptr=lib.acquire(bytes(ortpath),ort.__version__.encode(),self.buf.ctypes.data,self.code.execute)
        if not self.ptr:raise RuntimeError(lib.last_err())
        self.close=weakref.finalize(self,lib.dispose,self.ptr)
        for op in spec['modules']:
            file=folder/op['path']
            assert ref.digest(file.read_bytes())==op['sha']
            inputs=op['ins'];outputs=op['outs']
            pos=np.asarray([[spec['slots'][k][0],self.views[k].size] for k in inputs+outputs],np.int64)
            if lib.append(self.ptr,bytes(file),pos.ctypes.data,len(inputs),len(outputs)):
                raise RuntimeError(file,lib.last_err())
        self.evaluate=lib.evaluate
    def run(self,unused,feed):
        self.obs[:]=feed['obs'];self.par[:]=feed['par']
        rc=self.evaluate(self.ptr)
        if rc:raise RuntimeError(rc,self.lib.last_err())
        return [self.out.copy()]

if __name__=='__main__':
    import sys
    ref.Engine=Engine
    ref.check(ref.C/sys.argv[1],5,93)
