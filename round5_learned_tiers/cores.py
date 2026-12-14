import numpy as np,torch,math
from torch.nn import functional as F
from mamba3_brick_lm import Mamba3QuinaryBrickLM as LM
from carry import Carry
class GCore:
    def forward(self,x,w):
        B,T,D=x.shape
        v=lambda name:F.linear(x,w[name])
        z=v('in_proj_z').reshape(B,T,4,16)
        beta=v('in_proj_b').sigmoid()
        g=(-w['A_log'].exp()*F.softplus(v('in_proj_a')+w['dt_bias'])).exp()
        m=v('in_proj_qkv')
        # Current point of the causal convolution receives local gradients.
        u=F.pad(m,(0,0,2,0)).unfold(1,3,1)
        u=torch.cat([u[...,:2].detach(),u[...,2:]],-1)
        q,k,val=F.silu((u*w['conv1d'][:,0,:]).sum(-1)).reshape(B,T,3,4,16).unbind(2)
        norm=lambda a:a*torch.rsqrt(a.square().sum(-1,keepdim=True)+1e-6)
        q,k=norm(q)/4,norm(k)
        def step(s,keys,values,gain,write):
            s=s*gain[...,None,None]
            d=(values-(s*keys[...,None]).sum(-2))*write[...,None]
            return s+keys[...,None]*d[...,None,:]
        s=x.new_zeros(B,4,16,16)
        prior=[s]
        with torch.no_grad():
            for i in range(T-1):
                s=step(s,k[:,i],val[:,i],g[:,i],beta[:,i])
                prior.append(s)
        state=step(torch.stack(prior,1),k,val,g,beta)
        h=(state*q[...,None]).sum(-2)
        h=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)*w['norm']*F.silu(z)
        return F.linear(h.reshape(B,T,D),w['out_proj'])

class GDN(LM):
    def __init__(self,seed):
        self.V,self.D,self.seed=256,64,seed
        self.brick=GCore()
        self.spec={'emb':((256,64),-2,None),'in_proj_qkv':((192,64),-3,None),
            'in_proj_z':((64,64),-3,None),'in_proj_b':((4,64),-3,None),
            'in_proj_a':((4,64),-3,None),'A_log':((4,),-1,0),'dt_bias':((4,),0,-2),
            'conv1d':((192,1,3),-1,None),'norm':((16,),-1,2),
            'out_proj':((64,64),-3,None),'head':((256,64),-3,None),'bias':((256,),-3,0)}
        rng=np.random.default_rng(seed)
        arrays=[rng.integers(-2,3,shape,dtype=np.int8).ravel() if fill is None else np.full(shape,fill,np.int8).ravel() for shape,_,fill in self.spec.values()]
        self.state=Carry(np.concatenate(arrays),32)
        self.codes=np.random.default_rng(532).choice(np.array([-1,1],np.int8),(256,64))
    def export_state(self):
        return dict(self.state.export(),version=np.array('gdn-local-v1'),dims=np.array([256,64,self.seed]))
    def load_state(self,state):
        if str(state['version'])!='gdn-local-v1':raise ValueError('wrong model')
        self.state=Carry.restore(state,self.state.level.size)
        self.seed=int(state['dims'][2])

def model(engine):
    return GDN(5) if engine=='gdn' else LM(256,64,5)

if __name__=='__main__':
    from qwen35_gdn_oracle import gdn_forward_numpy
    torch.set_num_threads(1)
    torch.manual_seed(1)
    b=GDN(5)
    x=torch.randn(2,13,64,dtype=torch.float64,requires_grad=True)
    w={k:v.double() for k,v in b.views().items()}
    y=b.brick.forward(x,w)
    ref=gdn_forward_numpy(x.detach().numpy(),{k:v.numpy() for k,v in w.items()},dict(nk=4,nv=4,dk=16,dv=16,K=3,eps=1e-6))
    err=np.max(abs(y.detach().numpy()-ref))
    print('oracle max abs error',err)
    assert err<1e-9
    y[:,-1].sum().backward()
    assert x.grad[:,:-1].count_nonzero()==0 and x.grad[:,-1].count_nonzero()
    print('temporal gradient isolation passed')
