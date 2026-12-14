import ast,math,hashlib
from pathlib import Path
from typing import Optional,Tuple
import torch,numpy as np
from torch.nn import functional as F
from mamba3_quinary_brick import recurrent_step
from mamba3_brick_lm import Mamba3QuinaryBrickLM
from carry import Carry,intake,RADIX
torch.set_num_threads(1)
torch.manual_seed(17)
results={}
source=Path('reference/test_mamba3_siso.py')
tree=ast.parse(source.read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='mamba3_siso_step_ref')
# Load only the CPU mathematical reference; do not import the CUDA package/tests.
namespace={'torch':torch,'F':F,'math':math,'Optional':Optional,'Tuple':Tuple}
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
results['reference_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
b,t,h,n,p,r=2,9,2,8,4,2
q,k=[torch.randn(b,t,h,n) for _ in range(2)]
v,z=[torch.randn(b,t,h,p) for _ in range(2)]
dt=torch.rand(b,h,t)*.05
adt=-torch.rand(b,h,t)*.2
trap=torch.randn(b,h,t)
qb,kb=[torch.randn(h,n) for _ in range(2)]
angles=torch.randn(b,t,h,r)
skip=torch.randn(h)
expected,expected_state=namespace['mamba3_siso_step_ref'](q,k,v,adt,dt,trap,qb,kb,angles,skip,z)
state=(torch.zeros(b,h,r),torch.zeros(b,h,p,n),torch.zeros(b,h,n),torch.zeros(b,h,p))
actual=[]
for i in range(t):
    y,state=recurrent_step(q[:,i],k[:,i],v[:,i],adt[:,:,i],dt[:,:,i],trap[:,:,i],qb,kb,angles[:,i],skip,z[:,i],state)
    actual.append(y)
error=(torch.stack(actual,1)-expected).abs().max().item()
assert error<2e-6,error
for actual_s,expected_s in zip(state,expected_state):
    assert torch.allclose(actual_s,expected_s,atol=2e-6,rtol=2e-6)
results['recurrent_reference_max_error']=error
print(results)
source=Path('reference/native_quinary_charlm.py')
tree=ast.parse(source.read_text(encoding='utf-8-sig'))
methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ('_integer_ema','_adaptive_normalize','_residual_update_level')]
ns=dict(np=np,MOMENTUM_K=8,THRESHOLD=500,NORM_TARGET=500)
exec(compile(ast.Module(methods,[]),str(source),'exec'),ns)
ref=type('Reference',(),{n.name:ns[n.name] for n in methods})()
ref._mom,ref._res,ref._total_in,ref._total_consumed={},{},{},{}
rng=np.random.default_rng(3)
x=rng.integers(-2,3,64,dtype=np.int8)
c=Carry(x,1)
for i in range(1000):
    g=rng.integers(-99999,100000,64,dtype=np.int64)
    x=ref._residual_update_level('x',x,g)
    c.step(g.astype('f')*2.**-29)
    for a,b in zip([x,ref._res['x']]+[ref._mom['x_'+s] for s in ('v','acc','rabs','numres')],[c.level,c.rest,c.velocity,c.ema_rest,c.l1,c.norm_rest]):
        assert np.array_equal(a,b)
print('LucyWEST parity 1000 x 64')
hi=lo=np.zeros(64,np.int64)
rem=[0]*64
for i in range(100):
    a=np.ldexp(rng.uniform(-1,1,64),rng.integers(-149,15,64,dtype=np.int32)).astype('f')
    units,hi,lo=intake(a,hi,lo)
    for j,v in enumerate(a):
        rem[j]+=int(float(v)*2**149)-int(units[j])*RADIX**2
        assert rem[j]==int(hi[j])*RADIX+int(lo[j])
print('float32 intake exact')
for count in [10,100,1000,10000]:
    c=Carry(np.zeros(1,np.int8))
    s=np.ones(1,'f')*.001
    for i in range(count):c.step(s)
    old=c.level.item()
    for i in range(2*count+200):
        c.step(-s)
        if c.level.item()>old:break
    assert c.level.item()>old
    print('constant pushes, level, steps to reverse',count,old,i+1)
m=Mamba3QuinaryBrickLM(256,64,5)
x=torch.randn(1,5,64,requires_grad=True)
grad=torch.autograd.grad(m.brick.forward(x,m.views())[0,-1].sum(),x)[0]
assert grad[:,:-1].count_nonzero()==0 and grad[:,-1].count_nonzero()>0
other=Mamba3QuinaryBrickLM(256,64,5)
cut=-(256*65)
other.state.level[cut:]*=-1
b=[list(b'learning locally')]
for _ in range(40):
    m.learn_batch(b)
    other.learn_batch(b)
for key in Carry.fields:
    assert np.array_equal(getattr(m.state,key)[:cut],getattr(other.state,key)[:cut])
assert not np.array_equal(m.Win[cut:],other.Win[cut:])
clone=Mamba3QuinaryBrickLM(256,64,5)
clone.load_state(m.export_state())
for i in range(12):
    m.learn_batch(b)
    clone.learn_batch(b)
assert all(np.array_equal(v,clone.export_state()[k]) for k,v in m.export_state().items())
assert all(v.dtype.kind in 'iuU' for v in m.export_state().values())
print('local gradients isolated, integer state, resume parity',m.Win.size,'digits',sum(a.nbytes for a in m.state.export().values()),'bytes')

