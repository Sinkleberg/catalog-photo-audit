"""Minimal OpenCL 1.2 bindings. One pinned Windows NVIDIA GPU, no CPU fallback.
The application uses only its own OpenCL C source, contiguous arrays and a single profiling queue.
"""
import ctypes as C,hashlib,json,os,sys,time,math
from pathlib import Path
import numpy as np
from ctypes import c_uint as U,c_int as I,c_uint64 as L,c_size_t as Z,c_void_p as H,c_char_p as S,byref as ref,POINTER as P

def valid(n,tag):
    if n!=0:raise RuntimeError(f'{tag}: OpenCL error {n}')
def report(s):
    return hashlib.sha256(s).hexdigest()

class Device:
    def __init__(self):
        self.info={}
        self.ctx=self.q=None
        self.objects=[]
        self.total=0
        self.peak=0
        self.launches=0
        self.duration=0.0
        self.longest=0.0
        self.kernels={}
        root = Path(os.environ["CATALOG_GPU_ROOT"])
        self.audit = Path(os.environ["CATALOG_GPU_AUDIT"])
        if (root != Path.cwd() or self.audit.parent.parent != root / "runs"
                or self.audit.name != "opencl.json" or not self.audit.parent.is_dir() or self.audit.exists()):
            raise RuntimeError("A bounded local GPU supervisor is required")
        self.lib=C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "OpenCL.dll"))
        def bind(restype,name,*arg):
            fn=getattr(self.lib,'cl'+name)
            fn.argtypes=arg;fn.restype=restype
            setattr(self,name,fn)
        bind(I,'GetPlatformIDs',U,P(H),P(U))
        bind(I,'GetPlatformInfo',H,U,Z,H,P(Z))
        bind(I,'GetDeviceIDs',H,L,U,P(H),P(U))
        bind(I,'GetDeviceInfo',H,U,Z,H,P(Z))
        bind(H,'CreateContext',H,U,P(H),H,H,P(I))
        bind(H,'CreateCommandQueue',H,H,L,P(I))
        bind(H,'CreateProgramWithSource',H,U,P(S),P(Z),P(I))
        bind(I,'BuildProgram',H,U,P(H),S,H,H)
        bind(I,'GetProgramBuildInfo',H,H,U,Z,H,P(Z))
        bind(H,'CreateKernel',H,S,P(I))
        bind(H,'CreateBuffer',H,L,Z,H,P(I))
        bind(I,'SetKernelArg',H,U,Z,H)
        for kind in ('Write','Read'):
            bind(I,'Enqueue'+kind+'Buffer',H,H,U,Z,Z,H,U,P(H),P(H))
        bind(I,'EnqueueNDRangeKernel',H,H,U,P(Z),P(Z),P(Z),U,P(H),P(H))
        bind(I,'WaitForEvents',U,P(H))
        bind(I,'GetEventProfilingInfo',H,U,Z,H,P(Z))
        bind(I,'Finish',H)
        for name in ['Context','CommandQueue','Program','Kernel','MemObject','Event']:
            bind(I,'Release'+name,H)
    def _string(self,handle,key,platform=False):
        buf=C.create_string_buffer(2048)
        fn=self.GetPlatformInfo if platform else self.GetDeviceInfo
        valid(fn(handle,key,len(buf),buf,None),'device string')
        return buf.value.decode('utf8').strip()
    def __enter__(self):
        started=time.perf_counter()
        n=U()
        valid(self.GetPlatformIDs(0,None,ref(n)),'platform count')
        if not 1<=n.value<=32:raise RuntimeError('Unexpected platform count')
        platforms=(H*n.value)()
        valid(self.GetPlatformIDs(n,platforms,None),'platforms')
        matches=[]
        for platform in platforms:
            pname=self._string(platform,0x0902,True)
            if self._string(platform,0x0903,True)!='NVIDIA Corporation':continue
            num=U()
            valid(self.GetDeviceIDs(platform,4,0,None,ref(num)),'GPU count')
            if not 1<=num.value<=16:raise RuntimeError('Unexpected device count')
            devices=(H*num.value)()
            valid(self.GetDeviceIDs(platform,4,num,devices,None),'GPUs')
            for device in devices:
                name=self._string(device,0x102B)
                if name!='NVIDIA GeForce RTX 5090':continue
                vendor=self._string(device,0x102C)
                dtype=L()
                valid(self.GetDeviceInfo(device,0x1000,8,ref(dtype),None),'device type')
                if dtype.value!=4 or vendor!='NVIDIA Corporation':raise RuntimeError('GPU identity mismatch')
                matches.append((device,dict(name=name,vendor=vendor,platform=pname,driver=self._string(device,0x102D),
                    version=self._string(device,0x102F),type='OpenCL GPU',profiling=True)))
        if len(matches)!=1:raise RuntimeError('No unique authorized NVIDIA GPU')
        raw,self.info=matches[0]
        self.dev=H(raw)
        error=I()
        self.ctx=self.CreateContext(None,1,ref(self.dev),None,None,ref(error));valid(error.value,'context')
        self.q=self.CreateCommandQueue(self.ctx,self.dev,2,ref(error));valid(error.value,'profiling queue')
        self.info['initialization_ms']=(time.perf_counter()-started)*1e3
        return self
    def _acknowledge_exit(self):
        # Prevent a short-lived GPU context disappearing between driver and Windows samples.
        # An ACK requires a complete safety sample with this still-live process. No delays in timed work.
        import ctypes.wintypes as w
        k=C.WinDLL('kernel32',use_last_error=True)
        op=k.OpenEventW;op.argtypes=[w.DWORD,w.BOOL,w.LPCWSTR];op.restype=w.HANDLE
        wait=k.WaitForSingleObject;wait.argtypes=[w.HANDLE,w.DWORD];wait.restype=w.DWORD
        close=k.CloseHandle;close.argtypes=[w.HANDLE];close.restype=w.BOOL
        h=op(0x00100000,False,os.environ['CATALOG_GPU_EVENT'])
        if not h:raise RuntimeError('Missing supervisor')
        try:
            scratch=self.audit.with_name('closing.part')
            with scratch.open('x')as out:json.dump({'pid':os.getpid()},out)
            scratch.rename(self.audit.with_name('close.json'))
            if wait(h,24000)!=0:raise RuntimeError('Missing safe-close acknowledgement')
        finally:close(h)
    def __exit__(self,typ,exc,tb):
        valid(self.Finish(self.q),'finish')
        for item in reversed(self.objects):item.close()
        self._acknowledge_exit()
        valid(self.ReleaseCommandQueue(self.q),'release queue')
        valid(self.ReleaseContext(self.ctx),'release context')
        self.q=self.ctx=None
        record=dict(**self.info,pid=os.getpid(),kernels=self.launches,device_ms=self.duration,
                    longest_kernel_ms=self.longest,peak_buffer_bytes=self.peak,complete=typ is None,
                    source_hashes=self.kernels)
        with self.audit.open('x',encoding='utf8')as f:json.dump(record,f,indent=2)
    def buffer(self,nbytes):
        n=int(nbytes)
        if not 0<n<=512*1024**2 or self.total+n>1024**3:raise ValueError('Device memory bound')
        b=Buffer(self,n)
        self.objects.append(b)
        self.total+=n
        self.peak=max(self.peak,self.total)
        return b
    def compile(self,src,name):
        if not isinstance(src,str) or len(src)>64000 or '#include' in src or not name.isidentifier():raise ValueError('Unexpected kernel')
        t0=time.perf_counter()
        s=src.encode('ascii')
        self.kernels[name]=report(s)
        csrc=S(s)
        error=I()
        program=self.CreateProgramWithSource(self.ctx,1,ref(csrc),None,ref(error))
        valid(error.value,'source')
        try:
            err=self.BuildProgram(program,1,ref(self.dev),b'-cl-std=CL1.2',None,None)
            if err:
                buf=C.create_string_buffer(32768)
                self.GetProgramBuildInfo(program,self.dev,0x1183,len(buf),buf,None)
                raise RuntimeError(f'OpenCL build failed {err} '+buf.value.decode('utf8',errors='replace')[:1500])
            fn=self.CreateKernel(program,name.encode('ascii'),ref(error));valid(error.value,'kernel')
        finally:
            valid(self.ReleaseProgram(program),'release program')
        fn=Kernel(self,fn)
        self.objects.append(fn)
        self.info.setdefault('compile_ms',{})[name]=(time.perf_counter()-t0)*1000
        return fn

class Buffer:
    def __init__(self,dev,n):
        self.d=dev
        self.n=n
        err=I()
        self.handle=self.d.CreateBuffer(self.d.ctx,1,n,None,ref(err))
        valid(err.value,'allocate')
    def transfer(self,arr,write):
        if not isinstance(arr,np.ndarray) or not arr.flags.c_contiguous or arr.dtype.hasobject or not self.handle:
            raise ValueError('Expected a live buffer and C array')
        if not 0<arr.nbytes<=self.n or not (write or arr.flags.writeable):raise ValueError('Invalid array extent')
        f=self.d.EnqueueWriteBuffer if write else self.d.EnqueueReadBuffer
        valid(f(self.d.q,self.handle,1,0,arr.nbytes,arr.ctypes.data,0,None,None),'blocking transfer')
    def write(self,arr):self.transfer(arr,True)
    def read(self,arr):self.transfer(arr,False)
    def close(self):
        if self.handle:
            valid(self.d.ReleaseMemObject(self.handle),'release buffer')
            self.d.total-=self.n;self.handle=None

class Kernel:
    def __init__(self,d,h):self.d=d;self.handle=h
    def close(self):
        if self.handle:
            valid(self.d.ReleaseKernel(self.handle),'release kernel')
            self.handle=None
    def __call__(self,shape,local,*args):
        if not self.handle or len(shape) not in (1,2,3) or any(int(n)<1 for n in shape) or math.prod(map(int,shape))>2**29:
            raise ValueError('Unsupported work shape')
        dim=len(shape)
        if local is not None and (len(local)!=dim or any(int(n)<1 or int(s)%int(n) for s,n in zip(shape,local))):
            raise ValueError('Local size must divide global size')
        global_size=(Z*dim)(*map(int,shape))
        local_size=None if local is None else (Z*dim)(*map(int,local))
        ev=H()
        d=self.d
        for i,arg in enumerate(args):
            if isinstance(arg,Buffer) and arg.d is d and arg.handle: v=H(arg.handle)
            elif isinstance(arg,np.int32):v=I(int(arg))
            elif isinstance(arg,np.uint32):v=U(int(arg))
            elif isinstance(arg,np.float32):v=C.c_float(float(arg))
            else:raise TypeError(f'Unsupported kernel argument {i}')
            valid(d.SetKernelArg(self.handle,i,C.sizeof(v),ref(v)),'argument')
        valid(d.EnqueueNDRangeKernel(d.q,self.handle,dim,None,global_size,local_size,0,None,ref(ev)),'dispatch')
        try:
            valid(d.WaitForEvents(1,ref(ev)),'device wait')
            begin=L();end=L()
            valid(d.GetEventProfilingInfo(ev,0x1282,8,ref(begin),None),'profiling start')
            valid(d.GetEventProfilingInfo(ev,0x1283,8,ref(end),None),'profiling finish')
            if not end.value>begin.value>0:raise RuntimeError('Missing profiling evidence')
            ms=(end.value-begin.value)*1e-6
            d.launches+=1;d.duration+=ms;d.longest=max(d.longest,ms)
            if ms>200:raise RuntimeError('Work unit too long, reduce batch')
            return ms
        finally:valid(d.ReleaseEvent(ev),'release event')
