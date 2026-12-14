import numpy as np,torch,time,copy,json,hashlib,sys
from carry import Carry,THRESHOLD
from mamba3_brick_lm import Mamba3QuinaryBrickLM as LM
from mamba3_lutgtlm_ingest import _line_batches,enc,ITOS
from bench import pairs
torch.set_num_threads(1)

class Spill(Carry):
    transfers=0
    def step(self,signal):
        super().step(signal)
        # One threshold maximum per disjoint pair, only same-sign recipient evidence.
        t=THRESHOLD*self.divisor
        v=self.level
        r=self.rest
        a=np.flatnonzero((np.abs(r)>=t)&(v==-2*np.sign(r))&self.allowed)
        b=a^1
        ok=(np.sign(r[a])==np.sign(r[b]))&(np.abs(r[b])<t)&(v[b]!=v[a])
        a,b=a[ok],b[ok]
        s=np.sign(r[a])
        before=r[a]+r[b]-t*(v[a].astype('int64')+v[b])
        r[a]-=s*t
        v[b]-=s.astype('int8')
        assert np.array_equal(before,r[a]+r[b]-t*(v[a].astype('int64')+v[b]))
        self.transfers+=len(a)

def new(mode):
    m=LM(256,64,5)
    if mode=='spill':
        m.state.__class__=Spill
        m.state.allowed=np.concatenate([np.full(np.prod(shape),len(shape)==2 and shape[-1]%2==0) for shape,_,_ in m.spec.values()])
    return m

def learn(m,q,a):
    b=_line_batches(q+a)[0]
    for _ in range(150):m.learn_batch(b)
def ask(m,q,a):return m.generate(enc(q),ITOS,n=len(a),temp=0)
def digest(m):
    return hashlib.sha256(b''.join(np.asarray(v).tobytes() for v in m.export_state().values())).hexdigest()
if __name__=='__main__':
    mode=sys.argv[1]
    m=new(mode)
    start=time.perf_counter()
    for i,(q,a) in enumerate(pairs):
        learn(m,q,a)
        pred=[ask(m,p,v) for p,v in pairs[:i+1]]
        print(i,ascii(pred),sum(x==y for x,(_,y) in zip(pred,pairs)),getattr(m.state,'transfers',0),digest(m),round(time.perf_counter()-start,2),flush=True)
    np.savez_compressed('results/'+mode+'.npz',**m.export_state())
