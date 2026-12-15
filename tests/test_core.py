import itertools as it,random,unittest
from omega_inference import *
class Tests(unittest.TestCase):
 def test_affine(self):
  r=random.Random(17)
  for _ in range(100):
   m=AffineModel([[r.randint(-5,5) for i in range(4)] for j in range(3)],[r.randrange(-3,4) for j in range(3)],[0]*4,[2]*4)
   x=[r.randrange(3) for i in range(4)]
   def pred(y):return max(range(3),key=lambda j:sum(a*b for a,b in zip(m.weights[j],y))+m.bias[j])
   for mask in it.product(range(2),repeat=4):
    obs={i:x[i] for i in range(4) if mask[i]}; ys=it.product(*( [obs[i]] if i in obs else range(3) for i in range(4)))
    labels=set(map(pred,ys)); c=m.certify(obs)
    self.assertEqual(c is not None,len(labels)==1)
    if c:self.assertEqual(c.winner,next(iter(labels)))
   c,n=acquire(m,x.__getitem__);self.assertTrue(m.verify(c)); self.assertEqual(c.winner,pred(x))
   for t in range(5):
    obs=dict(c.observations); ok=all(m.certify({i:v for i,v in obs.items() if i not in drop}) is not None for k in range(min(t,len(obs))+1) for drop in it.combinations(obs,k));self.assertEqual(erasure_resistant(m,c,t),ok)
   x[0]=(x[0]+1)%3;c,n=acquire(m,x.__getitem__,retained=dict(c.observations),invalidated=[0]);self.assertEqual(c.winner,pred(x))
 def test_experts(self):
  r=random.Random(18)
  for _ in range(5000):
   e=[[r.randint(-4,4) for j in range(5)] for i in range(7)];g=[r.randrange(5) for i in e];o=[r.randrange(-10,11) for j in range(5)]; a,n=expert_argmax(g,[lambda v=v:v for v in e],4,o);self.assertEqual(a,max(range(5),key=lambda j:o[j]+sum(w*v[j] for w,v in zip(g,e))))
 def test_cdf(self):
  for l in it.product(range(1,3),repeat=3):
   h=tuple(x+2 for x in l)
   for u in range(11):
    for j in range(3):
     if cdf_cert(l,h,j,u,11):
      for w in it.product(*(range(a,b+1) for a,b in zip(l,h))):self.assertTrue(11*sum(w[:j])<=u*sum(w)<11*sum(w[:j+1]))
 def test_distinct_boxes_per_expert(self):
  # regression: the numpy path used the last box for every expert (a late-bound
  # loop variable), which was invisible when all experts shared one box
  from omega_inference import core
  r=random.Random(25)
  for _ in range(300):
   n=r.randrange(3,40); K=r.randrange(2,5)
   bs=[]
   for i in range(K):
    lo=[r.randrange(-50,0) for _ in range(n)]; bs.append((lo,[x+r.randrange(1,50) for x in lo]))
   e=[[r.randrange(l,h+1) for l,h in zip(*bs[i])] for i in range(K)]
   g=[r.randrange(1,4) for _ in range(K)]; o=[r.randrange(-20,21) for _ in range(n)]
   dense=max(range(n),key=lambda j:o[j]+sum(w*v[j] for w,v in zip(g,e)))
   a,_=expert_argmax(g,[lambda v=v:v for v in e],0,o,boxes=bs)
   saved=core._np; core._np=None
   try: b,_=expert_argmax(g,[lambda v=v:v for v in e],0,o,boxes=bs)
   finally: core._np=saved
   self.assertEqual(a,dense); self.assertEqual(b,dense)
 def test_certified_topk(self):
  r=random.Random(23)
  for _ in range(600):
   n=r.randrange(2,7); K=r.randrange(1,4); k=r.randrange(1,n+1)
   lo=[r.randrange(-6,2) for _ in range(n)]; hi=[x+r.randrange(1,7) for x in lo]
   e=[[r.randrange(l,h+1) for l,h in zip(lo,hi)] for _ in range(K)]
   g=[r.randrange(1,4) for _ in range(K)]; o=[r.randrange(-5,6) for _ in range(n)]
   dense=sorted(range(n),key=lambda j:(-(o[j]+sum(gg*v[j] for gg,v in zip(g,e))),j))[:k]
   for centers in (None,[[r.randrange(l,h+1) for l,h in zip(lo,hi)] for _ in range(K)]):
    s,c=certified_topk(g,[lambda v=v:v for v in e],0,o,k,boxes=[(lo,hi)]*K,centers=centers)
    self.assertEqual(len(s),k); self.assertEqual(len(set(s)),k); self.assertTrue(set(dense)<=set(s))
    self.assertLessEqual(c,K)
    saved,core._np=core._np,None
    try: s0,c0=certified_topk(g,[lambda v=v:v for v in e],0,o,k,boxes=[(lo,hi)]*K,centers=centers)
    finally: core._np=saved
    self.assertEqual((s,c),(s0,c0))
  # the numpy bookkeeping must return the pure path's answer exactly, and fall back
  # (guard) when the magnitudes would overflow int64
  for scale in (1,2**61):
   r2=random.Random(7); n,K,k=6,2,3
   lo=[r2.randrange(-6,2)*scale for _ in range(n)]; hi=[x+r2.randrange(1,7)*scale for x in lo]
   e=[[r2.randrange(l,h+1) for l,h in zip(lo,hi)] for _ in range(K)]
   g=[1,2]; o=[r2.randrange(-5,6)*scale for _ in range(n)]
   args=(g,[lambda v=v:v for v in e],0,o,k)
   fast=certified_topk(*args,boxes=[(lo,hi)]*K)
   saved,core._np=core._np,None
   try: pure=certified_topk(*args,boxes=[(lo,hi)]*K)
   finally: core._np=saved
   self.assertEqual(fast,pure)
 def test_support(self):
  for l in it.product(range(1,3),repeat=3):
   h=tuple(x+1 for x in l)
   for mask in it.product(range(2),repeat=3):
    ss={i for i,v in enumerate(mask) if v}
    if not ss:continue
    for w in it.product(*(range(a,b+1) for a,b in zip(l,h))):
     order=sorted(range(3),key=lambda i:(-w[i],i))
     if support_cert(l,h,ss,k=len(ss)):self.assertEqual(ss,set(order[:len(ss)]))
     if support_cert(l,h,ss,p=(2,3)):
      v=0; actual=set()
      for i in order:
       actual.add(i);v+=w[i]
       if 3*v>=2*sum(w):break
      self.assertEqual(ss,actual)
 def test_sampler(self):
  r=random.Random(19); w=[1,3,6]; counts=[0]*3
  for _ in range(30000):
   j,n=envelope_sample([0]*3,[8]*3,w.__getitem__,rng=r.randrange,cap=2);counts[j]+=1
  for c,v in zip(counts,w):self.assertLess(abs(c/30000-v/10),.015)
 def test_envelope_sampler_shared(self):
  # the class must draw exactly what the one-shot function draws from the same
  # RNG stream: sharing the CDF and cache changes the cost, never the law
  w=[1,3,6]
  for seed in range(20):
   r1=random.Random(seed); r2=random.Random(seed)
   s=EnvelopeSampler([0]*3,[8]*3,w.__getitem__,cap=2)
   for _ in range(50):
    a,_=envelope_sample([0]*3,[8]*3,w.__getitem__,rng=r1.randrange,cap=2)
    b,_=s.draw(r2.randrange)
    self.assertEqual(a,b)
 def test_invalid(self):
  with self.assertRaises(ValueError): AffineModel([[1]],[0],[2],[1])
  with self.assertRaises(ValueError): expert_argmax([1],[lambda:[10,0]],1,[0,0])
  with self.assertRaises(ValueError): envelope_sample([0],[1],lambda i:2,cap=0)
 def test_expert_boxes(self):
  r=random.Random(20); budget={"base":0,"box":0}
  for _ in range(2000):
   n=5; e=[[r.randint(-4,4) for j in range(n)] for i in range(7)]; g=[r.randrange(5) for i in e]; o=[r.randrange(-10,11) for j in range(n)]
   dense=max(range(n),key=lambda j:o[j]+sum(w*v[j] for w,v in zip(g,e)))
   a,na=expert_argmax(g,[lambda v=v:v for v in e],4,o); self.assertEqual(a,dense); budget["base"]+=na
   lo=[min(v[j] for v in e) for j in range(n)]; hi=[max(v[j] for v in e) for j in range(n)]
   a,nb=expert_argmax(g,[lambda v=v:v for v in e],4,o,boxes=[(lo,hi)]*len(e)); self.assertEqual(a,dense); budget["box"]+=nb
  self.assertLessEqual(budget["box"],budget["base"])
 def test_centers_and_incremental(self):
  r=random.Random(22); base=new=0
  for _ in range(1000):
   n=6; e=[[r.randint(-4,4) for j in range(n)] for i in range(8)]; g=[r.randrange(5) for i in e]; o=[r.randrange(-10,11) for j in range(n)]
   dense=max(range(n),key=lambda j:o[j]+sum(w*v[j] for w,v in zip(g,e)))
   lo=[min(v[j] for v in e) for j in range(n)]; hi=[max(v[j] for v in e) for j in range(n)]
   c=[(a+b)//2 for a,b in zip(lo,hi)]
   a,n1=expert_argmax(g,[lambda v=v:v for v in e],4,o,boxes=[(lo,hi)]*len(e)); base+=n1
   b,n2=expert_argmax(g,[lambda v=v:v for v in e],4,o,boxes=[(lo,hi)]*len(e),centers=[c]*len(e)); new+=n2
   self.assertEqual(a,dense); self.assertEqual(b,dense)
  self.assertLessEqual(new,base)
  m=AffineModel([[2,-1,3],[-1,1,0]],[1,-2],[0,0,0],[4,4,4]); obs={0:2,2:3}
  raw=[m.bias[a]-m.bias[j]+sum((m.weights[a][i]-m.weights[j][i])*obs[i] if i in obs else min((m.weights[a][i]-m.weights[j][i])*m.lower[i],(m.weights[a][i]-m.weights[j][i])*m.upper[i]) for i in range(3)) for a in range(2) for j in range(2)]
  T=m._table(obs)
  self.assertEqual(raw,[T[a][j] for a in range(2) for j in range(2)])
 def test_center_ball_bound_is_sound(self):
  # regression: the ball bound used to subtract the center twice, making it
  # smaller than the true max (a corner center with negative coordinates)
  lo,hi=[-4,-4,-6,-6],[-1,1,-5,-5]
  a,_=expert_argmax([3],[lambda:[-1,1,-5,-5]],0,[0,0,0,0],boxes=[(lo,hi)],centers=[lo])
  self.assertEqual(a,1)
  r=random.Random(24)
  for _ in range(150):
   n=r.randrange(2,4); K=r.randrange(1,3)
   lo=[r.randrange(-6,2) for _ in range(n)]; hi=[x+r.randrange(1,7) for x in lo]
   e=[[r.randrange(l,h+1) for l,h in zip(lo,hi)] for _ in range(K)]
   g=[r.randrange(1,4) for _ in range(K)]; o=[r.randrange(-5,6) for _ in range(n)]
   dense=max(range(n),key=lambda j:o[j]+sum(gg*v[j] for gg,v in zip(g,e)))
   for centers in ([lo]*K,[hi]*K,[[r.randrange(l,h+1) for l,h in zip(lo,hi)] for _ in range(K)]):
    a,_=expert_argmax(g,[lambda v=v:v for v in e],0,o,boxes=[(lo,hi)]*K,centers=centers)
    self.assertEqual(a,dense)
 def test_acquire_strategies(self):
  r=random.Random(21); tot={"fixed":0,"impact":0,"greedy":0}
  for _ in range(200):
   m=AffineModel([[r.randint(-5,5) for i in range(6)] for j in range(4)],[r.randrange(-3,4) for j in range(4)],[0]*6,[2]*6)
   x=[r.randrange(3) for i in range(6)]
   pred=max(range(4),key=lambda j:sum(a*b for a,b in zip(m.weights[j],x))+m.bias[j])
   for s in tot:
    c,n=acquire(m,x.__getitem__,strategy=s); self.assertTrue(m.verify(c)); self.assertEqual(c.winner,pred); tot[s]+=n
  self.assertLessEqual(tot["impact"],tot["fixed"]); self.assertLessEqual(tot["greedy"],tot["fixed"])
 def test_acquire_api_edges(self):
  m=AffineModel([[2,-1,3],[-1,1,0]],[1,-2],[0,0,0],[4,4,4]); x=[1,2,3]
  for order in ([2,0,1],[0,1,2]):
   c,n=acquire(m,x.__getitem__,order=order); self.assertTrue(m.verify(c))
   self.assertEqual(c.winner,max(range(2),key=lambda j:sum(a*b for a,b in zip(m.weights[j],x))+m.bias[j]))
  for bad in ([0,0,1],[0,1],[0,1,2,3]):
   with self.assertRaises(ValueError): acquire(m,x.__getitem__,order=bad)
  with self.assertRaises(ValueError): acquire(m,x.__getitem__,invalidated=[3])
  with self.assertRaises(ValueError): acquire(m,x.__getitem__,strategy="bogus")
  with self.assertRaises(ValueError): acquire(m,lambda i:0,retained={0:99,1:99,2:99})
 def test_verify_rejects_forged_certificates(self):
  m=AffineModel([[2,-1,3],[-1,1,0]],[1,-2],[0,0,0],[4,4,4])
  c,n=acquire(m,[0,0,0].__getitem__)
  self.assertTrue(m.verify(c))
  self.assertFalse(m.verify(Certificate((c.winner+1)%2,c.observations)))
  self.assertFalse(m.verify(Certificate(c.winner,c.observations+((0,0),))))
  self.assertFalse(m.verify(Certificate(c.winner,tuple((i,99) for i,_ in c.observations))))
  self.assertFalse(m.verify(Certificate(5,c.observations)))
  self.assertFalse(m.verify(Certificate(c.winner,((0,1.5),))))
  self.assertTrue(m.verify(m.certify(dict(c.observations))))
 def test_numpy_accelerator_matches_python(self):
  import omega_inference.core as core
  if core._np is None: self.skipTest("numpy not installed")
  r=random.Random(23)
  cases=[]
  for _ in range(30):
   d=r.randrange(1,8); C=r.randrange(1,6)
   cases.append((d,C,1))
  cases.append((64,8,2**52))  # must overflow the int64 guard and fall back
  for d,C,scale in cases:
   m=AffineModel([[r.randint(-5,5)*scale for i in range(d)] for j in range(C)],[r.randrange(-3,4)*scale for j in range(C)],[0]*d,[2]*d)
   obs={i:r.randrange(3) for i in range(d) if r.random()<.5}
   fast=m._table(obs)
   saved=core._np; core._np=None
   try: slow=m._table(obs)
   finally: core._np=saved
   self.assertEqual(fast,slow)
 def test_huge_integers_stay_exact(self):
  # arbitrary precision: far beyond int64, the numpy path must fall back
  r=random.Random(25)
  for _ in range(30):
   d,C=r.randrange(1,6),r.randrange(1,5)
   big=1<<r.randrange(64,130)
   m=AffineModel([[r.randint(-5,5)*big for i in range(d)] for j in range(C)],[r.randrange(-3,4)*big for j in range(C)],[0]*d,[2]*d)
   obs={i:r.randrange(3) for i in range(d) if r.random()<.6}
   T=m._table(obs)
   want=[[m.bias[a]-m.bias[j]+sum((m.weights[a][i]-m.weights[j][i])*(obs[i] if i in obs else (m.lower[i] if m.weights[a][i]>=m.weights[j][i] else m.upper[i])) for i in range(d)) for j in range(C)] for a in range(C)]
   self.assertEqual(T,want)
   c=m.certify(obs)
   if c is not None: self.assertTrue(m.verify(c))
if __name__=='__main__':unittest.main()
