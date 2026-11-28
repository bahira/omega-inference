"""Compare exact integer trained output heads; no encoder and no GPU."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch,time,ctypes as ct,subprocess,json,platform,sys
from pathlib import Path
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else P/'data'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
torch.set_num_threads(1)
subprocess.run(['gcc','-O3','-march=native','-shared','-fPIC',str(P/'learned_head.c'),'-o',str(P/'learned_head.so')],check=True)
lib=ct.CDLL(str(P/'learned_head.so')); ptr=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');lib.run.argtypes=[ct.c_int]+[ptr]*7+[ct.c_int,ct.c_uint64,ptr,ptr];lib.run.restype=None;lib.dense_weights.argtypes=[ct.c_int]+[ptr]*6;lib.dense_weights.restype=None
S=256**3;G=4096;U=S*G;lut=np.maximum(1,np.rint(2**20*np.exp(np.arange(257)/32-8))).astype(np.int64)
def weight(z):return lut[np.clip((z*32+U//2)//U+128,0,256)]
def timing(fn):
 fn(); ts=[]
 for _ in range(11):
  t=time.perf_counter_ns();fn();ts.append((time.perf_counter_ns()-t)/1e6)
 return float(np.median(ts))
rows=[]
for f in sorted(D.glob('char*.npz')):
 a=np.load(f);x,g,w1,b1,w,b=[np.ascontiguousarray(a[k],dtype=np.int64) for k in ('x','g','w1','b1','w2','b2')]; h=np.ascontiguousarray(np.clip(np.einsum('nd,khd->nkh',x,w1)+b1,0,2*256**2));n=len(x);assert h.shape==(n,8,32) and w.shape==(8,96,32);assert np.all(g>=0) and np.all(g.sum(1)==G)
 assert np.max(np.abs(w).sum(-1)*2*256**2+abs(b))<2**53
 setup=time.perf_counter_ns();hi=weight(np.clip(np.maximum(w,0).sum(-1)*2*256**2+b,-4*S,4*S).max(0)*G);lo=weight(np.clip(np.minimum(w,0).sum(-1)*2*256**2+b,-4*S,4*S).min(0)*G);setup_ms=(time.perf_counter_ns()-setup)/1e6
 out=np.empty(n,np.int64);stats=np.empty(3,np.int64);cw=np.empty((n,96),np.int64)
 def native(mode,seed=71):lib.run(n,h,g,w,b,lut,lo,hi,mode,seed,out,stats);return out.copy()
 lib.dense_weights(n,h,g,w,b,lut,cw)
 def np_int():return weight((np.clip(np.einsum('nkh,kch->nkc',h,w)+b,-4*S,4*S)*g[:,:,None]).sum(1))
 hf=h.transpose(1,0,2).astype(np.float64);wf=w.transpose(0,2,1).astype(np.float64);bf=b[:,None,:].astype(np.float64);gf=g.T[:,:,None].astype(np.float64)
 def np_blas():return weight((np.clip(hf@wf+bf,-4*S,4*S)*gf).sum(0).astype(np.int64))
 ht,wt,bt,gt=map(torch.from_numpy,(hf,wf,bf,gf))
 def torch_blas():return weight(((torch.bmm(ht,wt)+bt).clamp(-4*S,4*S)*gt).sum(0).numpy().astype(np.int64))
 for fn in (np_int,np_blas,torch_blas):assert np.array_equal(fn(),cw)
 assert np.all(cw>=lo) and np.all(cw<=hi)
 for seed in range(20):assert np.array_equal(native(1,seed),native(2,seed))
 native(0);dense_reads=int(stats[0]);native(1);lazy_reads,tries,fall=map(int,stats)
 rg=np.random.default_rng(70)
 def sample(fn):
  ws=fn();c=ws.cumsum(1);return (c>rg.integers(0,c[:,-1])[:,None]).argmax(1)
 t={name:timing(fn) for name,fn in [('C dense',lambda:native(0)),('C lazy',lambda:native(1)),('NumPy int',lambda:sample(np_int)),('NumPy BLAS',lambda:sample(np_blas)),('Torch BLAS',lambda:sample(torch_blas))]}
 row=dict(model=f.stem,rows=n,setup_ms=setup_ms,times_ms=t,dense_reads=dense_reads,lazy_reads=lazy_reads,proposals=tries,fallback=fall,paired_draw_checks=n*20,integer_weight_checks=n*96*3,speed_vs_c=t['C dense']/t['C lazy'],speed_vs_best_blas=min(t['NumPy BLAS'],t['Torch BLAS'])/t['C lazy']);rows.append(row);print(row,flush=True)
(P/'learned_head.json').write_text(json.dumps(dict(platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],rows=rows),indent=2))
