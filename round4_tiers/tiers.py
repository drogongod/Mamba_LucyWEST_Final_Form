"""Controlled recurrent-state experiment. No training or live model writes."""
import numpy as np,torch,sys,hashlib,json
from pathlib import Path
from mamba3_quinary_brick import recurrent_step
torch.set_num_threads(1)
# Reuse the exact local oracle's loop after projection and key normalization.
src=Path('qwen35_gdn_oracle.py').read_text(encoding='utf-8-sig')
loop=src[src.index('    for i in range(T):'):src.index('    core = np.transpose(core')]
assert 'kv_mem =' in loop and 'delta =' in loop
exec('def gdn(S,qT,kT,vT,gT,bT):\n    T=1\n    core=np.zeros_like(vT)\n'+loop+'    return S,core[:,:,0]\n')
words=[' Iris.',' Mira.',' Lima.',' jade.',' Oren.',' Nilo.',' blue.',' dawn.']
new=[' Nova.',' Kira.',' Rome.',' gold.',' Ezra.',' Bali.',' pink.',' dusk.']
def encode(words):
    return 2.*np.unpackbits(np.array([list(x.encode()) for x in words],dtype=np.uint8),axis=1)-1.
def decode(v):
    return [bytes(y).decode('ascii') if np.any(x) else None for x,y in zip(v,np.packbits(v>0,axis=1))]
H=8
K=np.zeros((1,H,4));K[:,:,0]=1
def step(engine,state,g,w,value):
    loggain=np.full_like(g,-np.inf)
    np.log(g,out=loggain,where=g>0)
    v=value[None]
    if engine=='gdn':
        out,y=gdn(state[0],K[:,:,None],K[:,:,None],v[:,:,None],loggain[None,:,None],w[None,:,None])
        return [out],y[0]
    f=torch.from_numpy
    z=torch.zeros((H,4),dtype=torch.float64)
    gate=torch.ones((1,H,48),dtype=torch.float64)
    # trap sigmoid saturates at 1 to isolate the current write. Read-only
    # events use dt=0. Explicit replacement uses zero old-state gain.
    y,c=recurrent_step(f(K),f(K),f(v),f(loggain[None]),f(w[None]),
        torch.full((1,H),1000.,dtype=torch.float64),z,z,torch.zeros((1,H,1),dtype=torch.float64),
        torch.zeros(H,dtype=torch.float64),gate,tuple(map(f,state)))
    c=[t.numpy() for t in c]
    for i in (0,2,3):c[i][:,w==0]=state[i][:,w==0]
    return c,(y/torch.nn.functional.silu(gate))[0].numpy()
class Bank:
    def __init__(self,engine,tier):
        self.engine=engine
        self.tier=tier
        self.age=np.zeros(H,dtype=int)
        self.used=np.zeros(H,bool)
        self.state=[np.zeros((1,H,4,48))] if engine=='gdn' else [np.zeros((1,H,n)) for n in [1,48*4,4,48]]
        if engine=='mamba':self.state[1]=self.state[1].reshape(1,H,48,4)
    def read(self):
        _,v=step(self.engine,self.state,np.ones(H),np.zeros(H),np.zeros((H,48)))
        return decode(v),np.abs(v).mean(1)
    def event(self,op):
        t=self.tier
        g=np.ones(H)
        write=np.zeros(H,bool)
        if op=='teach':write=~self.used
        elif op=='overwrite':write=(t<2)&self.used
        elif op=='delete':
            clear=t!=3
            for a in self.state:a[:,clear]=0
            self.used[clear]=False
            return
        elif op=='tick':
            gain=lambda a:np.maximum(8,10-a//15)
            g[t==1]=(gain(self.age+1)/gain(self.age))[t==1]
            self.age+=1
        else:raise ValueError(op)
        g[write]=0
        data=encode(words if op=='teach' else new)
        data[~write]=0
        self.state,_=step(self.engine,self.state,g,write.astype(float),data)
        self.used|=write
        self.age[write]=0
    def save(self,path):
        np.savez_compressed(path,tier=self.tier,age=self.age,used=self.used,engine=self.engine,**{'s'+str(i):x for i,x in enumerate(self.state)})
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            b=cls(str(z['engine']),z['tier'])
            b.age=z['age'];b.used=z['used']
            b.state=[z['s'+str(i)] for i in range(len(b.state))]
            return b
def check(b,stage):
    got,strength=b.read()
    for i,t in enumerate(b.tier):
        expected=words[i] if stage=='teach' or t>=2 else new[i]
        if stage=='delete' and t!=3:expected=None
        amplitude=0 if expected is None else max(8,10-b.age[i]//15)/10 if t==1 else 1.
        assert got[i]==expected and np.isclose(strength[i],amplitude),(stage,i,got,strength)
        if expected is None:assert all(not np.any(x[:,i]) for x in b.state)
    print(json.dumps(dict(engine=b.engine,tiers=b.tier.tolist(),stage=stage,age=b.age.tolist(),values=got,amplitude=strength.round(5).tolist())))
for engine in ['gdn','mamba']:
    for r in range(4):
        path=engine+str(r)+'.npz'
        if sys.argv[1]=='start':
            b=Bank(engine,(np.arange(H)+r)%4)
            b.event('teach');check(b,'teach')
            for _ in range(12):b.event('overwrite')
            check(b,'contradict')
            for i in range(60):
                b.event('tick')
                if i+1 in [14,15,30,60]:check(b,'quiet')
            b.save(path)
        elif sys.argv[1]=='delete':
            b=Bank.load(path);check(b,'restart')
            b.event('delete');check(b,'delete')
            b.save('post-'+path)
        else:
            b=Bank.load('post-'+path);check(b,'delete')
            b.event('overwrite');check(b,'delete')

