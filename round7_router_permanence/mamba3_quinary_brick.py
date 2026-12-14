"""CPU Mamba-3 SISO. State from prior bytes is context, never a gradient path."""
import math
import torch
from torch.nn import functional as F

def recurrent_step(q, k, v, adt, dt, trap, q_bias, k_bias, angles, skip, gate, state):
    """Shapes B,H,N for q/k, B,H,P for v, B,H for time constants."""
    angle_state, memory, previous_k, previous_v = state
    angle_state = torch.remainder(angle_state + angles.tanh()*math.pi*dt[..., None], 2*math.pi)
    def rotate(value):
        pairs = value.reshape(*value.shape[:-1], -1, 2)
        count = angle_state.shape[-1]
        cosine = F.pad(angle_state.cos(), (0, pairs.shape[-2]-count), value=1)
        sine = F.pad(angle_state.sin(), (0, pairs.shape[-2]-count), value=0)
        a, b = pairs.unbind(-1)
        return torch.stack((a*cosine-b*sine, a*sine+b*cosine), -1).flatten(-2)
    q = rotate(q + q_bias)
    k = rotate(k + k_bias)
    alpha = adt.exp()
    fraction = trap.sigmoid()
    beta = alpha*dt*(1-fraction)
    gamma = dt*fraction
    memory = (memory*alpha[..., None, None]
              + beta[..., None, None]*previous_v[..., :, None]*previous_k[..., None, :]
              + gamma[..., None, None]*v[..., :, None]*k[..., None, :])
    output = torch.einsum('bhpn,bhn->bhp', memory, q) + skip[None, :, None]*v
    output = output*F.silu(gate)
    return output, (angle_state, memory, k, v)

class Mamba3QuinaryBrick:
    def __init__(self, d_model, d_state=32, headdim=16):
        self.inner = 2*d_model
        self.p = headdim
        self.n = d_state
        self.h = self.inner//headdim
        self.r = self.n//4
        if self.inner%self.p or self.n%4: raise ValueError('invalid SISO shape')
        self.widths = (self.inner,self.inner,self.n,self.n,self.h,self.h,self.h,self.r)

    def forward(self, x, w):
        batch,t,_=x.shape
        h,n,p,r=self.h,self.n,self.p,self.r
        z,v,k,q,d,a,trap,angles=F.linear(x,w['in_proj']).split(self.widths,-1)
        def norm(y,key):
            return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-5)*w[key]).unsqueeze(2).expand(-1,-1,h,n)
        dt=F.softplus(d+w['dt_bias'])
        adt=-(F.relu(a)+1/(1-a.clamp_max(0))).clamp_min(1e-4)*dt
        args=(norm(q,'C_norm'),norm(k,'B_norm'),v.reshape(batch,t,h,p),adt,dt,trap,
              angles.unsqueeze(2).expand(-1,-1,h,r),z.reshape(batch,t,h,p))
        def step(u,state):
            return recurrent_step(*u[:6],w['C_bias'],w['B_bias'],u[6],w['D'],u[7],state)
        state=tuple(x.new_zeros(batch,h,*s) for s in [(r,),(p,n),(n,),(p,)])
        # Collect incoming states without retaining a temporal computation graph.
        prior=[]
        with torch.no_grad():
            for i in range(t):
                prior.append(state)
                if i+1<t: _,state=step([u[:,i] for u in args],state)
        previous=tuple(torch.stack(rows,1).flatten(0,1) for rows in zip(*prior))
        y,_=step([u.flatten(0,1) for u in args],previous)
        return F.linear(y.reshape(batch,t,self.inner),w['out_proj'])
