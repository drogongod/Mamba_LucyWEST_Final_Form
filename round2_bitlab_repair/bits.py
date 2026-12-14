from transfer import *
from pathlib import Path
import ctypes as ct
from carry import K,TARGET,THRESHOLD,LIMIT,intake,div0

def pack(a):
    if a.dtype!=np.int8 or a.ndim!=1 or np.any((a<-2)|(a>2)):raise ValueError('invalid digit')
    z=np.pad(a.astype(np.int32)+2,(0,-len(a)%10)).reshape(-1,10)
    v=z@(5**np.arange(10,dtype=np.int32))
    return v.astype('<i4').view('u1').reshape(-1,4)[:,:3].copy().ravel()

def unpack(data,n):
    if data.dtype!=np.uint8 or data.size!=3*((n+9)//10):raise ValueError('size')
    v=np.pad(data.reshape(-1,3),((0,0),(0,1))).view('<i4').ravel()
    if np.any(v>=5**10) or (n%10 and v[-1]>=5**(n%10)):raise ValueError('bad code')
    return ((v[:,None]//(5**np.arange(10,dtype=np.int32)))%5-2).astype('i1').ravel()[:n]

class Packed(Carry):
    @property
    def level(self):return unpack(self.codes,self.n)
    @level.setter
    def level(self,v):self.n=v.size; self.codes=pack(v)

def mul(a,k):
    a=np.ascontiguousarray(a,dtype=np.int64)
    if not 0<=k<2**63 or a.min()<-(2**63//max(1,k)) or a.max()>(2**63-1)//max(1,k):raise OverflowError
    out=np.empty_like(a)
    kernel(a.ctypes.data,out.ctypes.data,a.size,k)
    return out

class Egyptian(Carry):
    def step(self, signal):
        # No mutation until every update has passed range and balance checks.
        g, hi, lo = intake(signal, self.frac_hi, self.frac_lo)
        acc = self.ema_rest + (g - self.velocity)
        delta = div0(acc, K)
        velocity = self.velocity + delta
        ema_rest = acc - mul(delta,K)
        l1 = self.l1 + div0(np.abs(velocity)-self.l1, K)
        num = self.norm_rest + mul(velocity,TARGET)
        scaled, norm_rest = np.divmod(num, l1+1)
        total = self.rest + scaled
        if np.max(np.abs(total)) >= LIMIT:
            raise OverflowError('carry limit reached; checkpoint before widening')
        # Divisor slows level changes without truncating the normalized signal.
        threshold = THRESHOLD*self.divisor
        new = np.clip(self.level.astype(np.int64)-div0(total,threshold),-2,2).astype(np.int8)
        spent = mul(self.level.astype(np.int64)-new,threshold)
        rest = total - spent
        if not (np.array_equal(acc,mul(delta,K)+ema_rest)
                and np.array_equal(num,scaled*(l1+1)+norm_rest)
                and np.array_equal(self.rest+scaled,spent+rest)):
            raise ArithmeticError('carry mismatch')
        self.level, self.frac_hi, self.frac_lo = new, hi, lo
        self.velocity, self.ema_rest = velocity, ema_rest
        self.l1, self.norm_rest, self.rest = l1, norm_rest, rest
        self.steps += 1



if __name__=='__main__':
    kernel=ct.CDLL(str(Path(__file__).with_name('rhind.dll'))).rhind
    kernel.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_uint64]
    kernel.restype=None
    rng=np.random.default_rng(2)
    for n in list(range(1,32))+[64336]:
        x=rng.integers(-2,3,n,dtype=np.int8)
        assert np.array_equal(x,unpack(pack(x),n))
    for k in [0,1,8,500,16000,32768000]:
        a=rng.integers(-2**36,2**36,10000,dtype=np.int64)
        assert np.array_equal(mul(a,k),a*k)
    print('pack round trips and 60000 ASM products passed')
    control=Path('results/base.log').read_text().splitlines()
    for cls in [Packed,Egyptian]:
        m=new('base')
        m.state=cls(m.Win.copy())
        t=time.perf_counter()
        for i,(q,a) in enumerate(pairs):
            learn(m,q,a)
            d=digest(m)
            print(cls.__name__,i,d,d in control[i],round(time.perf_counter()-t,3),flush=True)
            assert d in control[i]
        if cls==Packed:
            z=m.export_state()
            del z['level']
            np.savez_compressed('results/packed.npz',**z,codes=m.state.codes,n=m.state.n)
            with np.load('results/packed.npz',allow_pickle=False) as f:
                state=dict(f)
            state['level']=unpack(state.pop('codes'),int(state.pop('n')))
            clone=new('base')
            clone.load_state(state)
            assert digest(clone)==d
            print('packed bytes',m.state.codes.size,'reload verified')

