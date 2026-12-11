from dataclasses import dataclass
from itertools import accumulate
from bisect import bisect_right
from operator import index
from secrets import randbelow

def ints(xs): return tuple(index(x) for x in xs)

def bounds(lo, hi):
    lo, hi = ints(lo), ints(hi)
    if not lo or len(lo) != len(hi) or any(a>b for a,b in zip(lo,hi)):
        raise ValueError('invalid bounds')
    return lo,hi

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
    def margins(self,a,obs):
        a=index(a); obs=self._observations(obs)
        if not 0<=a<len(self.bias): raise ValueError('winner')
        return tuple(self.bias[a]-self.bias[j]+sum((w-v)*obs[i] if i in obs else min((w-v)*self.lower[i],(w-v)*self.upper[i]) for i,(w,v) in enumerate(zip(self.weights[a],row))) for j,row in enumerate(self.weights))
    def certify(self,obs):
        obs=self._observations(obs)
        for a in range(len(self.bias)):
            if all(m>=int(j<a) for j,m in enumerate(self.margins(a,obs))): return Certificate(a,tuple(sorted(obs.items())))
        return None
    def verify(self,cert):
        if len(dict(cert.observations))!=len(cert.observations): return False
        try: return self.certify(dict(cert.observations))==cert
        except (ValueError,TypeError): return False

def _swing(model,i):
    """Worst-case impact of feature i on any pairwise margin."""
    w=model.weights
    if len(w)<2: return 0
    return (model.upper[i]-model.lower[i])*max(abs(w[a][i]-w[j][i]) for a in range(len(w)) for j in range(a+1,len(w)))

def _choose_next(model,obs,pending):
    """Feature whose observation shrinks the tightest margin of the best candidate."""
    best=None
    for a in range(len(model.bias)):
        ms=model.margins(a,obs)
        j=min((j for j in range(len(ms)) if j!=a),key=lambda j:(ms[j]-int(j<a),j))
        key=ms[j]-int(j<a)
        if best is None or key>best[0]: best=(key,a,j)
    _,a,j=best
    return max(pending,key=lambda i:abs(model.weights[a][i]-model.weights[j][i])*(model.upper[i]-model.lower[i]))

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
    cert=model.certify(obs); reads=0
    pending=[i for i in range(d) if i not in obs]
    if order is not None: pending=[i for i in order if i not in obs]
    elif strategy=='impact': pending.sort(key=lambda i:-_swing(model,i))
    while cert is None and pending:
        i=_choose_next(model,obs,pending) if strategy=='greedy' and order is None else pending.pop(0)
        if strategy=='greedy' and order is None: pending.remove(i)
        obs[i]=index(read(i)); reads+=1; cert=model.certify(obs)
    if cert is None: raise RuntimeError('inconsistent model')
    return cert,reads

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

def expert_argmax(gates, experts, radius, offsets, boxes=None):
    """Exact winner of sum(g_i*expert_i)+offsets. Nonnegative integer gates,
    integer offsets (e.g. externally quantized common noise). Uncalled experts
    MUST satisfy their declared bound: the shared radius (L_inf ball), or the
    per-expert (lo, hi) box when boxes is given. Checked only for evaluated experts.

    Skipping uses the box interval bound hi[a]-lo[j] per remaining expert and
    evaluates the most threatening expert first (XPv4-style bound-driven order)."""
    g=ints(gates); p=list(ints(offsets)); r=index(radius); fs=tuple(experts)
    if not p or r<0 or any(x<0 for x in g) or len(g)!=len(fs): raise ValueError('invalid experts')
    n=len(p)
    if boxes is None:
        bx=[((-r,)*n,(r,)*n) for _ in g]
    else:
        bx=[]
        for lo,hi in boxes:
            lo,hi=bounds(lo,hi)
            if len(lo)!=n: raise ValueError('box width')
            bx.append((lo,hi))
    done=[False]*len(g); count=0
    def check():
        a=max(range(n),key=p.__getitem__)
        for j in range(n):
            if j==a: continue
            slack=sum(g[i]*(bx[i][1][j]-bx[i][0][a]) for i in range(len(g)) if not done[i])
            if p[a]-p[j]<slack+int(j<a): return None
        return a
    while True:
        a=check()
        if a is not None: return a,count
        cand=[i for i in range(len(g)) if not done[i] and g[i]]
        if not cand: return max(range(n),key=p.__getitem__),count
        lead=max(range(n),key=p.__getitem__)
        i=max(cand,key=lambda i:g[i]*max(bx[i][1][j]-bx[i][0][lead] for j in range(n) if j!=lead))
        v=ints(fs[i]())
        lo,hi=bx[i]
        if len(v)!=n or any(not lo[k]<=v[k]<=hi[k] for k in range(n)): raise ValueError('expert violates bound')
        p=[x+g[i]*y for x,y in zip(p,v)]; done[i]=True; count+=1

def cdf_cert(lo,hi,j,u,M):
    """Certify inverse-CDF draw u/M for all weights in integer boxes; zero totals excluded."""
    l,h=bounds(lo,hi); j,u,M=map(index,(j,u,M))
    if min(l)<0 or not 0<=j<len(l) or not 0<=u<M: raise ValueError('invalid CDF')
    return u*(sum(l[j:])) >= (M-u)*sum(h[:j]) and (M-u)*sum(l[:j+1])>u*sum(h[j+1:])

def envelope_sample(lower,upper,evaluate,*,rng=randbelow,cap=128):
    """Exact categorical law under ideal uniform integer RNG, fixed truthful bounds,
    and a deterministic weight callback. Cap triggers a fresh dense draw."""
    l,h=bounds(lower,upper); cap=index(cap)
    if min(l)<0 or sum(h)<=0 or cap<0: raise ValueError('invalid envelope')
    cum=list(accumulate(h)); cache={}
    def get(i):
        if i not in cache:
            w=index(evaluate(i))
            if not l[i]<=w<=h[i]: raise ValueError('weight violates envelope')
            cache[i]=w
        return cache[i]
    for _ in range(cap):
        j=bisect_right(cum,rng(cum[-1])); t=rng(h[j])
        if t<l[j] or t<get(j): return j,len(cache)
    c=list(accumulate(get(i) for i in range(len(l))))
    if c[-1]<=0: raise ValueError('zero target mass')
    return bisect_right(c,rng(c[-1])),len(cache)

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
