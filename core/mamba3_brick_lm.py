"""Native quinary byte brick. Each brick owns its integer state and update budget."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from mamba3_quinary_brick import Mamba3QuinaryBrick
from carry import Carry

ARCH='native5-siso-local-v1'

class Mamba3QuinaryBrickLM:
    def __init__(self,V,D,seed,divisor=32):
        self.V,self.D,self.seed=int(V),int(D),int(seed)
        self.brick=b=Mamba3QuinaryBrick(D)
        # Fixed dyadic scales, represented as integer powers. All learned tensors are digits.
        m=-round(math.log2(D)/2)
        self.spec={
            'emb':((V,D),-2,None),'in_proj':((sum(b.widths),D),m,None),
            'B_norm':((b.n,),-1,2),'C_norm':((b.n,),-1,2),
            'B_bias':((b.h,b.n),-1,2),'C_bias':((b.h,b.n),-1,2),
            'dt_bias':((b.h,),0,-2),'D':((b.h,),-1,2),
            'out_proj':((D,b.inner),m-1,None),
            'head':((V,D),m,None),'bias':((V,),-3,0)}
        gen=np.random.default_rng(seed)
        arrays=[]
        for shape,_,fill in self.spec.values():
            data=gen.integers(-2,3,shape,dtype=np.int8) if fill is None else np.full(shape,fill,np.int8)
            arrays.append(data.ravel())
        self.state=Carry(np.concatenate(arrays),divisor)
        # Fixed local prediction targets, independent of readout weights.
        self.codes=np.random.default_rng(532).choice(np.array([-1,1],np.int8),(V,D))

    @property
    def Win(self):
        return self.state.level.copy()

    def views(self,learning=False):
        out={}
        off=0
        for key,(shape,power,_) in self.spec.items():
            end=off+math.prod(shape)
            t=torch.from_numpy(self.state.level[off:end].reshape(shape)).float()
            out[key]=t.mul_(2.**power).requires_grad_(learning)
            off=end
        return out

    def _forward(self,ids):
        w=self.views()
        h=self.brick.forward(F.embedding(ids,w['emb']),w)
        return F.linear(h,w['head'],w['bias'])

    def learn_batch(self,idxs_batch,lr_scale=1.0):
        ids=torch.as_tensor(idxs_batch,dtype=torch.long,device='cpu')
        if ids.ndim!=2 or ids.shape[1]<2 or ids.shape[0]==0:raise ValueError('empty sequence')
        if not math.isfinite(lr_scale) or lr_scale<0:raise ValueError('learning scale')
        w=self.views(True)
        target=ids[:,1:].reshape(-1)
        x=F.embedding(ids[:,:-1],w['emb'])
        h=self.brick.forward(x,w).reshape(-1,self.D)
        # Isolated learning rules. No gradient from the classifier into the SSM.
        readout=F.linear(h.detach(),w['head'],w['bias'])
        loss=F.cross_entropy(readout,target,reduction='none')
        if lr_scale:
            local=F.cross_entropy(F.linear(h,torch.from_numpy(self.codes).float()/math.sqrt(self.D)),target)
            core=torch.autograd.grad(local,tuple(w.values())[:-2])
            head=torch.autograd.grad(loss.mean(),(w['head'],w['bias']))
            signal=torch.cat([g.flatten() for g in core+head]).mul_(lr_scale)
            self.state.step(signal.numpy())
        return loss.detach().view(ids.shape[0],-1).mean(1).numpy()

    def forward_logits(self,idxs):
        with torch.no_grad():
            return self._forward(torch.tensor([idxs],dtype=torch.long))[0].numpy()

    def generate(self,seed_idx,itos,n=60,temp=.7,rep_pen=1.,seed=0):
        ids=[int(seed_idx)] if np.isscalar(seed_idx) else list(seed_idx)
        size=len(ids)
        rng=torch.Generator(device='cpu').manual_seed(seed)
        for _ in range(n):
            scores=torch.from_numpy(self.forward_logits(ids)[-1])
            if temp>0:token=int(torch.multinomial((scores/temp).softmax(0),1,generator=rng))
            else:token=int(scores.argmax())
            ids.append(token)
        return ''.join(itos[i] for i in ids[size:])

    def export_state(self):
        return dict(self.state.export(),version=np.array(ARCH),dims=np.array([self.V,self.D,self.seed],np.int64))

    def load_state(self,state):
        if str(state.get('version',''))!=ARCH:raise ValueError('incompatible checkpoint')
        v,d,seed=map(int,state['dims'])
        if (v,d)!=(self.V,self.D):raise ValueError('incompatible dimensions')
        self.state=Carry.restore(state,self.state.level.size)
        self.seed=seed
