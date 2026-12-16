from dataclasses import dataclass
from itertools import accumulate
from bisect import bisect_right
from math import isqrt
from operator import index
from secrets import randbelow

try:  # optional accelerator: same exact results, pure-Python fallback
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only where numpy is absent
    _np = None

def ints(xs): return tuple(map(index, xs))

def _sum_sq(q):
    """Exact sum of squares of an int64 array, split in 15-bit halves so no
    int64 intermediate can overflow (valid for |q| < 2^30, len(q) < 2^31)."""
    B=1<<15
    hi=q>>15; lo=q&(B-1)
    return int((hi*hi).sum())*B*B+2*int((hi*lo).sum())*B+int((lo*lo).sum())

def _py(x):
    """A numpy array as a plain Python list of ints (fast path for the exact code)."""
    return x.tolist() if _np is not None and isinstance(x, _np.ndarray) else x

def bounds(lo, hi):
    lo, hi = ints(lo), ints(hi)
    if not lo or len(lo) != len(hi) or any(a>b for a,b in zip(lo,hi)):
        raise ValueError('invalid bounds')
    return lo,hi

def _winner(T):
    """First a with T[a][j] >= j<a for all j (fixed tie rule: lowest index)."""
    for a,row in enumerate(T):
        if all(m>=int(j<a) for j,m in enumerate(row)): return a
    return None

@dataclass(frozen=True)
class Certificate:
    winner: int
    observations: tuple[tuple[int,int], ...]

@dataclass(frozen=True)
class AffineModel:
    weights: tuple
    bias: tuple
    lower: tuple
    upper: tuple
    def __post_init__(self):
        l,u=bounds(self.lower,self.upper); w=tuple(ints(r) for r in self.weights); b=ints(self.bias)
        if not w or len(w)!=len(b) or any(len(r)!=len(l) for r in w): raise ValueError('shape')
        for k,v in [('weights',w),('bias',b),('lower',l),('upper',u)]: object.__setattr__(self,k,v)
    def _observations(self, obs):
        obs={index(i):index(x) for i,x in obs.items()}
        if any(i<0 or i>=len(self.lower) or not self.lower[i]<=x<=self.upper[i] for i,x in obs.items()): raise ValueError('observation outside domain')
        return obs
    def _cols(self):
        cols=getattr(self,'_cached_cols',None)
        if cols is None:
            cols=tuple(zip(*self.weights))
            object.__setattr__(self,'_cached_cols',cols)
        return cols
    def _np_state(self,obs):
        """int64 arrays for the margin table, or None when numpy is absent or a
        value could overflow int64 (then the exact Python path is used)."""
        if _np is None: return None
        d=len(self.lower)
        obs={i:x for i,x in obs.items() if 0<=i<d}  # the pure loop ignores out-of-range keys too
        wmax=getattr(self,'_cached_wmax',None)
        if wmax is None:
            wmax=max(abs(v) for row in self.weights for v in row)
            bmax=max(abs(v) for v in self.bias)
            rmax=max(max(abs(a),abs(b)) for a,b in zip(self.lower,self.upper))
            object.__setattr__(self,'_cached_wmax',(wmax,bmax,rmax))
        else: wmax,bmax,rmax=wmax
        xmax=max([rmax]+[abs(x) for x in obs.values()])
        # every entry of T and every intermediate product fits: |T| <= 2*bmax + d*2*wmax*xmax
        if 2*bmax+d*2*wmax*xmax >= 2**62: return None
        arrs=getattr(self,'_cached_np',None)
        if arrs is None:
            arrs=(_np.array(self.weights,dtype=_np.int64),_np.array(self.bias,dtype=_np.int64),
                  _np.array(self.lower,dtype=_np.int64),_np.array(self.upper,dtype=_np.int64))
            object.__setattr__(self,'_cached_np',arrs)
        W,b,lo,hi=arrs
        T=b[:,None]-b[None,:]
        known=_np.zeros(d,dtype=bool); X=_np.zeros(d,dtype=_np.int64)
        for i,x in obs.items(): known[i]=True; X[i]=x
        le=_np.where(known,X,lo); he=_np.where(known,X,hi)
        for i in range(d):
            D=W[:,i][:,None]-W[:,i][None,:]
            T+=_np.where(D>=0,D*le[i],D*he[i])
        return T.tolist()
    def _table(self,obs):
        fast=self._np_state(obs)
        if fast is not None: return fast
        C=len(self.bias); b=self.bias; lo,hi=self.lower,self.upper
        T=[[b[a]-b[j] for j in range(C)] for a in range(C)]
        get=obs.get
        for i,col in enumerate(self._cols()):
            x=get(i)
            los=x if x is not None else lo[i]; his=x if x is not None else hi[i]
            for a in range(C):
                va=col[a]; Ta=T[a]
                for j in range(C):
                    d=va-col[j]
                    Ta[j]+=d*los if d>=0 else d*his
        return T
    def margins(self,a,obs):
        a=index(a); obs=self._observations(obs)
        if not 0<=a<len(self.bias): raise ValueError('winner')
        return tuple(self._table(obs)[a])
    def certify(self,obs):
        obs=self._observations(obs)
        a=_winner(self._table(obs))
        return None if a is None else Certificate(a,tuple(sorted(obs.items())))
    def verify(self,cert):
        if len(dict(cert.observations))!=len(cert.observations): return False
        try: return self.certify(dict(cert.observations))==cert
        except (ValueError,TypeError): return False

def _swing(model,i):
    """Worst-case impact of feature i on any pairwise margin."""
    w=model.weights
    if len(w)<2: return 0
    return (model.upper[i]-model.lower[i])*max(abs(w[a][i]-w[j][i]) for a in range(len(w)) for j in range(a+1,len(w)))

def acquire(model,read,order=None,retained=None,invalidated=(),strategy='fixed'):
    """Read only through callback. Caller guarantees a consistent snapshot and complete invalidations.
    strategy (used when order is None): 'fixed' = identity order, 'impact' = static
    worst-case swing order, 'greedy' = choose each next read to shrink the tightest margin."""
    obs=model._observations(retained or {}); d=len(model.lower)
    for i in invalidated:
        i=index(i)
        if not 0<=i<d: raise ValueError('invalidation index')
        obs.pop(i,None)
    if order is not None:
        order=ints(order)
        if len(order)!=d or set(order)!=set(range(d)): raise ValueError('order must be permutation')
    elif strategy not in ('fixed','impact','greedy'): raise ValueError('strategy')
    T=model._table(obs); W=model.weights; lo,hi=model.lower,model.upper
    C=len(T); rows=range(C)
    floor={}
    colW=model._cols()
    def tighten(i,value):
        # one read updates every pairwise margin in O(C^2) instead of recomputing O(C^2*d)
        fl=floor[i]; col=colW[i]
        for a in rows:
            wa=col[a]
            T[a]=[t+(wa-cj)*value-f for t,cj,f in zip(T[a],col,fl[a])]
    reads=0
    pending=[i for i in range(d) if i not in obs]
    if order is not None: pending=[i for i in order if i not in obs]
    elif strategy=='impact': pending.sort(key=lambda i:-_swing(model,i))
    greedy=strategy=='greedy' and order is None
    while pending and _winner(T) is None:
        if greedy:
            best=None
            for a in rows:
                Ta=T[a]; m=None; mj=None
                for j in rows:
                    if j==a: continue
                    k=Ta[j]-int(j<a)
                    if m is None or k<m: m=k; mj=j
                if best is None or m>best[0]: best=(m,a,mj)
            _,a,j=best
            i=max(pending,key=lambda i:abs(W[a][i]-W[j][i])*(hi[i]-lo[i]))
            pending.remove(i)
        else: i=pending.pop(0)
        obs[i]=index(read(i)); reads+=1
        if i not in floor:
            col=colW[i]
            floor[i]=[[(col[a]-col[j])*lo[i] if col[a]>=col[j] else (col[a]-col[j])*hi[i] for j in rows] for a in rows]
        tighten(i,obs[i])
    a=_winner(T)
    if a is None: raise RuntimeError('inconsistent model')
    return Certificate(a,tuple(sorted(obs.items()))),reads

def erasure_resistant(model,cert,t):
    t=index(t)
    if t<0 or not model.verify(cert): return False
    a=cert.winner; obs=dict(cert.observations)
    for j,m in enumerate(model.margins(a,obs)):
        gains=[]
        for i,x in obs.items():
            w=model.weights[a][i]-model.weights[j][i]; gains.append(w*x-min(w*model.lower[i],w*model.upper[i]))
        if m-sum(sorted(gains,reverse=True)[:t])<int(j<a): return False
    return True

def expert_argmax(gates, experts, radius, offsets, boxes=None, centers=None):
    """Exact winner of sum(g_i*expert_i)+offsets. Nonnegative integer gates,
    integer offsets (e.g. externally quantized common noise). Uncalled experts
    MUST satisfy their declared bound: the shared radius (L_inf ball), or the
    per-expert (lo, hi) box when boxes is given. Checked only for evaluated experts.

    Skipping combines two sound integer upper bounds per remaining expert:
    the box bound hi[j]-lo[a], and, when centers is given (integer point of
    each expert's range), the ball bound <v,c_j-c_a>+g*floor(sqrt(2)*R2) with
    R2 the max Euclidean reach of the box from the center. The minimum of
    both is used, and the most threatening expert is evaluated first
    (XPv4-style bound-driven order)."""
    g=ints(gates); p=list(ints(_py(offsets))); r=index(radius); fs=tuple(experts)
    if not p or r<0 or any(x<0 for x in g) or len(g)!=len(fs): raise ValueError('invalid experts')
    n=len(p); K=len(g)
    # magnitude of every input, for the overflow guard below; an int64 array is
    # scanned by numpy (a per-element Python scan over a real head costs seconds)
    big=max([abs(x) for x in p]+[abs(x) for x in g]+[r])
    def _mag(x):
        nonlocal big
        if _np is not None and isinstance(x,_np.ndarray) and x.dtype.kind in 'iu':
            if x.size: big=max(big,int(_np.abs(x).max()))
            return x.tolist()  # ints by dtype: no per-element index() needed
        big=max(big,max((abs(v) for v in x),default=0))
        return x
    if boxes is None: bx=[None]*K
    else:
        bx=[]
        for lo,hi in boxes:
            lo,hi=bounds(_mag(lo),_mag(hi))
            if len(lo)!=n: raise ValueError('box width')
            bx.append((lo,hi))
    if centers is not None:
        cs=[ints(_mag(c)) for c in centers]
        if len(cs)!=K or any(len(c)!=n for c in cs): raise ValueError('center width')
    else: cs=[None]*K
    # per-expert bounds are materialized only when the expert is first used (lazy)
    plo=[None]*K; phi=[None]*K; cg=[None]*K; csum=[None]*K; rad=[None]*K
    # The bookkeeping is the hot part (M23: ~99% of the time on a real head), so
    # when numpy is present and no intermediate can wrap int64 the per-expert
    # bounds, the slack and the current scores are kept as int64 arrays all the
    # way through; otherwise the exact Python path runs unchanged.
    # Overflow guard: every stored value is a sum of at most K bounds, and one
    # bound is at most 2*g*big (box term, which the min can only lower), while
    # the ball term's intermediate is at most g*2*big*(1+sqrt(2n)) wider. So the
    # magnitude is linear in big, not quadratic.
    span=2*big*(1+isqrt(2*n))
    use_np=_np is not None and max(abs(x) for x in p)+sum(g)*span<2**62
    # the magnitudes are known, so the boxes can be stored as int64 arrays up
    # front: one O(V) copy instead of an O(V) tuple conversion on every call
    bxn=[(_np.array(bx[i][0],dtype=_np.int64),_np.array(bx[i][1],dtype=_np.int64)) if bx[i] is not None
         else None for i in range(K)] if use_np else None
    def ensure(i):
        if plo[i] is not None: return
        lo,hi=bx[i] if bx[i] is not None else ((-r,)*n,(r,)*n)
        gi=g[i]
        if use_np:
            if bxn[i] is not None: plo[i]=bxn[i][0]*gi; phi[i]=bxn[i][1]*gi
            else: plo[i]=_np.full(n,-r*gi,dtype=_np.int64); phi[i]=_np.full(n,r*gi,dtype=_np.int64)
            if cs[i] is not None:
                c=_np.array(cs[i],dtype=_np.int64)
                cg[i]=c*gi; csum[i]=int(cg[i].sum())
                # exact sum of squares (no int64 overflow), then floor(sqrt(2*S))
                q=_np.maximum(c-_np.array(lo,dtype=_np.int64),_np.array(hi,dtype=_np.int64)-c)
                if int(q.max(initial=0))<2**30 and n<2**31: rad[i]=isqrt(2*_sum_sq(q))
                else: rad[i]=isqrt(2*sum(max(cs[i][t]-int(lo[t]),int(hi[t])-cs[i][t])**2 for t in range(n)))
            return
        plo[i]=[gi*lo[k] for k in range(n)]; phi[i]=[gi*hi[k] for k in range(n)]
        if cs[i] is not None:
            cg[i]=[gi*cs[i][k] for k in range(n)]; csum[i]=sum(cg[i])
            # reach of the box from the center, then rad = floor(sqrt(2)*R2):
            # |<e_j-e_a, x-c>| <= sqrt(2)*R2 for every x in the box
            rad[i]=isqrt(2*sum(max(cs[i][k]-lo[k],hi[k]-cs[i][k])**2 for k in range(n)))
    def bound(i,j,a):
        ensure(i)
        b=phi[i][j]-plo[i][a]
        if cg[i] is not None:
            ball=cg[i][j]-cg[i][a]+g[i]*rad[i]
            if ball<b: b=ball
        return b
    def vec_bound(i,a):
        # bound(i, j, a) for every j, as an int64 array (same integer values).
        # Plain whole-array ops (no fancy indexing): slices are what make this fast.
        ensure(i)
        b=phi[i]-plo[i][a]
        if cg[i] is not None: b=_np.minimum(b,cg[i]-cg[i][a]+g[i]*rad[i])
        return b
    slack=[0]*n; sl=_np.zeros(n,dtype=_np.int64) if use_np else None
    lead=None; done=[False]*K; count=0; pn=_np.array(p,dtype=_np.int64) if use_np else None
    tie=_np.arange(n) if use_np else None
    def lead_change(a):
        nonlocal lead,slack,sl
        lead=a
        if use_np:
            sl[:]=0
            for i in range(K):
                if done[i] or not g[i]: continue
                sl+=vec_bound(i,a)
            sl[a]=0
        else:
            slack=[0]*n
            for i in range(K):
                if done[i] or not g[i]: continue
                for j in range(n):
                    if j!=a: slack[j]+=bound(i,j,a)
    def check():
        if use_np:
            a=int(pn.argmax())
            if a!=lead: lead_change(a)
            if n>1:
                # slack[j] bounds score[j]-score[a]: j can beat a iff
                # p[j]+slack[j]+(j<a) > p[a] (same condition as the Python loop)
                if ((pn+sl+(tie<a))>pn[a])[tie!=a].any(): return None
            return a
        a=max(range(n),key=p.__getitem__)
        if a!=lead: lead_change(a)
        for j in range(n):
            if j!=a and p[a]-p[j]<slack[j]+int(j<a): return None
        return a
    while True:
        a=check()
        if a is not None: return a,count
        cand=[i for i in range(K) if not done[i] and g[i]]
        if not cand: return (int(pn.argmax()) if use_np else max(range(n),key=p.__getitem__)),count
        if use_np:
            def threat(i):
                b=vec_bound(i,lead); b[lead]=-(2**62)
                return g[i]*int(b.max())
            i=max(cand,key=threat)
        else:
            i=max(cand,key=lambda i:g[i]*max(bound(i,j,lead) for j in range(n) if j!=lead))
        raw=fs[i]()
        lo,hi=bx[i] if bx[i] is not None else ((-r,)*n,(r,)*n)
        if use_np:
            va=_np.asarray(raw)
            if va.dtype.kind not in 'iu':
                # not an integer array: the exact validator decides (raises on bad values)
                va=_np.asarray(ints(raw),dtype=_np.int64)
            else: va=va.astype(_np.int64,copy=False)
            loa,hia=bxn[i] if bxn[i] is not None else (_np.full(n,-r,dtype=_np.int64),_np.full(n,r,dtype=_np.int64))
            if va.shape!=(n,) or ((va<loa)|(va>hia)).any(): raise ValueError('expert violates bound')
            pn+=g[i]*va
            sl-=vec_bound(i,lead)
            sl[lead]=0
            done[i]=True; count+=1
            continue
        v=ints(raw)
        if len(v)!=n or any(not lo[k]<=v[k]<=hi[k] for k in range(n)): raise ValueError('expert violates bound')
        p=[x+g[i]*y for x,y in zip(p,v)]; done[i]=True; count+=1
        # the used expert is now exact: remove its bound term from the slack of the current leader
        for j in range(n):
            if j!=lead: slack[j]-=bound(i,j,lead)

def _topk_mask(low,up,k):
    """The k-th best lower bound (ties by lowest index) and the excluded mask."""
    if k==1:
        # argmax returns the first occurrence on ties: the same rival as the
        # stable argsort below, in O(n) instead of O(n log n)
        i=int(low.argmax()); v=low[i]
    else:
        order=_np.argsort(-low,kind='stable')
        v,i=low[order[k-1]],int(order[k-1])
    return v,i,(v>up)|((v==up)&(i<_np.arange(len(low))))


def _topk_pass(low, up, k):
    """The k-th best lower bound (ties by lowest index) and the excluded set.

    A token j is out once k tokens are proven above it: k rivals t with
    low[t] > up[j], or low[t] == up[j] and t < j. The k-th best decides for every
    j at once: O(n log n), not O(n^2)."""
    if _np is not None and isinstance(low, _np.ndarray):
        v,i,mask=_topk_mask(low,up,k)
        return v,i,set(_np.flatnonzero(mask).tolist())
    order=sorted(range(len(low)),key=lambda t:(-low[t],t))
    v,i=low[order[k-1]],order[k-1]
    out=set(j for j in range(len(low)) if v>up[j] or (v==up[j] and i<j))
    return v,i,out


def certified_topk(gates, experts, radius, offsets, k, boxes=None, centers=None):
    """A set of k tokens that contains the true top-k: returns (support, count).

    support is a tuple of k distinct indices; the true top-k of
    sum(g_i*expert_i)+offsets, under the first-index tie rule, is a subset of it
    (it is exactly the top-k once every useful expert is called). count is the
    number of expert evaluations. Bounds are the ones of expert_argmax: the box
    hi[t]-lo[j] per uncalled expert, tightened by the center ball bound when
    centers are given.

    A token j is excluded once k tokens are proven above it: k rivals t with
    lo[t] > hi[j], or lo[t] == hi[j] and t < j (the tie rule)."""
    g=ints(gates); r=index(radius); fs=tuple(experts); k=index(k)
    n=len(offsets)
    if not n or r<0 or any(x<0 for x in g) or len(g)!=len(fs) or not 1<=k<=n:
        raise ValueError('invalid experts')
    K=len(g)
    # numpy bookkeeping only when every bound is an exact box (no center ball) and
    # the sum of magnitudes is proven to fit int64 - otherwise the pure path runs.
    use_np=_np is not None and boxes is not None and centers is None
    # the loop body keeps p as an int64 array on the numpy path: the list<->array
    # conversions of a real head (V = 151936) were most of the certified time.
    # p (the Python list) is built only when the pure path actually runs, and an
    # integer array of offsets is never converted through Python ints.
    p=None
    fast_off=(use_np and isinstance(offsets,_np.ndarray) and offsets.dtype.kind in 'iu'
              and not (offsets.dtype.kind=='u' and offsets.size and int(offsets.max())>2**63-1))
    if fast_off:
        pn=offsets.astype(_np.int64,copy=True)  # a copy: the loop updates pn in place
    else:
        p=list(ints(offsets))
        # Offsets beyond int64 simply keep the exact Python path.
        try: pn=_np.asarray(p,dtype=_np.int64) if use_np else None
        except OverflowError: use_np=False; pn=None
    if boxes is None: bx=[None]*K
    else:
        bx=[]
        for lo,hi in boxes:
            if use_np and isinstance(lo,_np.ndarray) and isinstance(hi,_np.ndarray):
                # same validation as bounds(), without the O(n) int() conversion
                if len(lo)!=n or len(hi)!=n: raise ValueError('box width')
                if bool((lo>hi).any()): raise ValueError('invalid bounds')
                bx.append((lo,hi))
            else:
                lo,hi=bounds(lo,hi)
                if len(lo)!=n: raise ValueError('box width')
                bx.append((lo,hi))
    if centers is not None:
        cs=[ints(c) for c in centers]
        if len(cs)!=K or any(len(c)!=n for c in cs): raise ValueError('center width')
    else: cs=[None]*K
    plo=[None]*K; phi=[None]*K; cg=[None]*K; rad=[None]*K
    def ensure(i):
        if plo[i] is not None: return
        lo,hi=bx[i] if bx[i] is not None else ((-r,)*n,(r,)*n)
        gi=g[i]
        plo[i]=[gi*lo[t] for t in range(n)]; phi[i]=[gi*hi[t] for t in range(n)]
        if cs[i] is not None:
            cg[i]=[gi*cs[i][t] for t in range(n)]
            rad[i]=isqrt(2*sum(max(cs[i][t]-lo[t],hi[t]-cs[i][t])**2 for t in range(n)))
    done=[False]*K; count=0
    np_ok=True
    pend_lo=pend_hi=None; pend_mag=0  # the live-shard sum, maintained incrementally
    np_lo={}; np_hi={}; np_mag={}
    def ensure_np(i):
        if i not in np_mag:
            lo,hi=bx[i] if bx[i] is not None else ((-r,)*n,(r,)*n)
            gi=g[i]
            if isinstance(lo,_np.ndarray) and isinstance(hi,_np.ndarray):
                raw=max([0,int(_np.abs(lo).max()),int(_np.abs(hi).max())])
                np_mag[i]=gi*raw
                if gi*raw<2**63:
                    np_lo[i]=gi*lo; np_hi[i]=gi*hi
            else:
                ensure(i)
                mag=max([0,max(map(abs,plo[i])),max(map(abs,phi[i]))])
                np_mag[i]=mag
                if mag<2**63:
                    np_lo[i]=_np.asarray(plo[i],dtype=_np.int64); np_hi[i]=_np.asarray(phi[i],dtype=_np.int64)
    def lo_t(i,t):
        ensure(i); return plo[i][t]
    def hi_t(i,t):
        ensure(i)
        b=phi[i][t]
        if cg[i] is not None:
            ball=cg[i][t]+g[i]*rad[i]  # worst case over the center's box
            if ball<b: b=ball
        return b
    def violates(v,lo,hi):
        if use_np and isinstance(v,_np.ndarray):
            return len(v)!=n or bool(((v<_np.asarray(lo))|(v>_np.asarray(hi))).any())
        return len(v)!=n or any(not lo[t]<=v[t]<=hi[t] for t in range(n))
    def split():
        nonlocal np_ok, p, pend_lo, pend_hi, pend_mag
        if use_np:
            live=[i for i in range(K) if not done[i] and g[i]]
            if pend_lo is None:
                for i in live: ensure_np(i)
                if all(i in np_lo for i in live):
                    # the pending sum over the live shards, maintained
                    # incrementally: a shard is evaluated once, then leaves it
                    pend_lo=_np.zeros(n,dtype=_np.int64)
                    pend_hi=_np.zeros(n,dtype=_np.int64)
                    for i in live:
                        pend_lo+=np_lo[i]; pend_hi+=np_hi[i]
                    pend_mag=sum(np_mag[i] for i in live)
            if pend_lo is not None:
                pmax=int(_np.abs(pn).max())
                if pmax<2**63 and pmax+pend_mag<=2**63-1:
                    np_ok=True
                    return pn+pend_lo, pn+pend_hi
            # the guard refused: the exact Python path takes over, and p is synced
            # from pn once (it was not updated while the numpy path was running)
            np_ok=False
            p=list(ints(pn))
        low=[p[t]+sum(lo_t(i,t) for i in range(K) if not done[i] and g[i]) for t in range(n)]
        up=[p[t]+sum(hi_t(i,t) for i in range(K) if not done[i] and g[i]) for t in range(n)]
        return low,up
    while True:
        if all(done[i] or not g[i] for i in range(K)):
            # every useful expert is exact: the support is the true top-k.
            # Checked before the mask: the last split after the last evaluation
            # would sort n bounds for a set the return never reads.
            if use_np and int(_np.abs(pn).max())<2**63:
                # the stable order of -pn is (value desc, index asc) and only the
                # support is kept: a partition plus the tie rule is enough
                if k<n:
                    thr=_np.partition(pn,n-k)[n-k]
                    above=_np.flatnonzero(pn>thr)
                    eq=_np.flatnonzero(pn==thr)[:k-len(above)]
                    return tuple(sorted(above.tolist()+eq.tolist())),count
                order=_np.argsort(-pn,kind='stable').tolist()
            else:
                order=sorted(range(n),key=lambda t:(-p[t],t))
            return tuple(sorted(order[:k])),count
        low,up=split()
        if use_np:
            v,i,mask=_topk_mask(low,up,k)
            n_alive=n-int(mask.sum())
        else:
            v,i,out=_topk_pass(low,up,k)
            alive=[t for t in range(n) if t not in out]
            n_alive=len(alive)
        if n_alive<=k:
            # an excluded token has k rivals proven above it, so it is not in the
            # top-k: the alive set always contains it, and len(alive) <= k means
            # alive is exactly the top-k
            if use_np: return tuple(sorted(_np.flatnonzero(~mask).tolist())),count
            return tuple(sorted(alive)),count
        cand=[i for i in range(K) if not done[i] and g[i]]
        if use_np and all(i in np_lo for i in cand):
            i=max(cand,key=lambda i:g[i]*int((np_hi[i]-np_lo[i]).max()))
        else:
            i=max(cand,key=lambda i:g[i]*max(hi_t(i,t)-lo_t(i,t) for t in range(n)))
        v=fs[i]()
        lo,hi=bx[i] if bx[i] is not None else ((-r,)*n,(r,)*n)
        if violates(v,lo,hi): raise ValueError('expert violates bound')
        if use_np and np_ok:
            pn+=g[i]*_np.asarray(v,dtype=_np.int64)
            if pend_lo is not None:
                pend_lo-=np_lo[i]; pend_hi-=np_hi[i]; pend_mag-=np_mag[i]
            done[i]=True; count+=1; continue
        if use_np:
            # split() already refused the guard and synced p
            use_np=False
        v=ints(v)
        p=[x+g[i]*y for x,y in zip(p,v)]; done[i]=True; count+=1
def cdf_cert(lo,hi,j,u,M):
    """Certify inverse-CDF draw u/M for all weights in integer boxes; zero totals excluded."""
    l,h=bounds(lo,hi); j,u,M=map(index,(j,u,M))
    if min(l)<0 or not 0<=j<len(l) or not 0<=u<M: raise ValueError('invalid CDF')
    return u*(sum(l[j:])) >= (M-u)*sum(h[:j]) and (M-u)*sum(l[:j+1])>u*sum(h[j+1:])

class EnvelopeSampler:
    """envelope_sample with the O(V) setup (envelope CDF, weight cache) built once.

    Each draw follows the exact same algorithm and consumes the same RNG stream
    as envelope_sample, so N draws cost one CDF build instead of N - the reason
    a real-scale chi-square (200k draws on 151936 tokens) was infeasible."""

    def __init__(self,lower,upper,evaluate,*,cap=128):
        self.l,self.h=bounds(lower,upper); self.cap=index(cap)
        if min(self.l)<0 or sum(self.h)<=0 or self.cap<0: raise ValueError('invalid envelope')
        self.cum=list(accumulate(self.h)); self.cache={}; self.evaluate=evaluate

    def _w(self,i):
        w=self.cache.get(i)
        if w is None:
            w=index(self.evaluate(i))
            if not self.l[i]<=w<=self.h[i]: raise ValueError('weight violates envelope')
            self.cache[i]=w
        return w

    def draw(self,rng=randbelow):
        l,h,cum,cap=self.l,self.h,self.cum,self.cap
        for _ in range(cap):
            j=bisect_right(cum,rng(cum[-1])); t=rng(h[j])
            if t<l[j]: return j,len(self.cache)
            if t<self._w(j): return j,len(self.cache)
        c=list(accumulate(self._w(i) for i in range(len(l))))
        if c[-1]<=0: raise ValueError('zero target mass')
        return bisect_right(c,rng(c[-1])),len(self.cache)

def envelope_sample(lower,upper,evaluate,*,rng=randbelow,cap=128):
    """Exact categorical law under ideal uniform integer RNG, fixed truthful bounds,
    and a deterministic weight callback. Cap triggers a fresh dense draw.

    One draw; use EnvelopeSampler to share the envelope CDF across many draws."""
    return EnvelopeSampler(lower,upper,evaluate,cap=cap).draw(rng)

def support_cert(lower,upper,support,*,k=None,p=None):
    """Sufficient certificate for top-k or rational top-p support of positive integer weights.
    Tie rule: lower token index first. p=(numerator,denominator)."""
    l,h=bounds(lower,upper); n=len(l); s=set(ints(support))
    if min(l)<=0 or not s or any(i<0 or i>=n for i in s) or (k is None)==(p is None): raise ValueError('invalid support')
    outside=set(range(n))-s
    key=lambda v,i:(n+1)*v+n-i
    if outside and min(key(l[i],i) for i in s)<=max(key(h[i],i) for i in outside):return False
    if k is not None:
        k=index(k)
        if not 1<=k<=n:raise ValueError('k')
        return len(s)==k
    a,b=ints(p)
    if not 0<a<=b:raise ValueError('p')
    return ((b-a)*sum(l[i] for i in s)>=a*sum(h[i] for i in outside) and
            (b-a)*sum(h[i] for i in s)-a*sum(l[i] for i in outside)<min((b-a)*h[i]+a*l[i] for i in s))
