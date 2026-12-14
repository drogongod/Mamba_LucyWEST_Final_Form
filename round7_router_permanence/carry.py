"""Integer Base 5 state. Mirrors LucyWEST integer EMA, L1 and variable level step."""
import numpy as np

K, TARGET, THRESHOLD = 8, 500, 500
RADIX = 1 << 60
LIMIT = 1 << 60


def div0(n, d):
    return np.sign(n) * (np.abs(n) // d)


def intake(signal, high, low):
    """Exact float32 -> signed fixed-point gradient + two carried 60-bit limbs.
    One whole unit is 2^-29. One low unit is 2^-149. No float history.
    """
    if signal.dtype != np.float32 or not np.isfinite(signal).all():
        raise ValueError('expected finite CPU float32 signal')
    if np.max(np.abs(signal)) > 32768:
        raise OverflowError('outside checked gradient range')
    x = signal.astype(np.float64) * (1 << 29)
    whole = x.astype(np.int64)
    y = (x - whole) * RADIX
    top = y.astype(np.int64)
    bottom = ((y - top) * RADIX).astype(np.int64) + low
    c = div0(bottom, RADIX)
    bottom -= c * RADIX
    top += high + c
    c = div0(top, RADIX)
    return whole + c, top - c * RADIX, bottom


class Carry:
    fields = ('level', 'frac_hi', 'frac_lo', 'velocity', 'ema_rest',
              'l1', 'norm_rest', 'rest')

    def __init__(self, initial, divisor=32):
        if initial.dtype != np.int8 or np.max(initial)>2 or np.min(initial)<-2:
            raise ValueError('bad digits')
        self.level = initial.copy()
        self.divisor = int(divisor)
        if not 1 <= self.divisor <= 65536:
            raise ValueError('bad threshold divisor')
        self.steps = 0
        for name in self.fields[1:]:
            setattr(self, name, np.zeros(initial.shape, np.int64))

    def step(self, signal):
        # No mutation until every update has passed range and balance checks.
        g, hi, lo = intake(signal, self.frac_hi, self.frac_lo)
        acc = self.ema_rest + (g - self.velocity)
        delta = div0(acc, K)
        velocity = self.velocity + delta
        ema_rest = acc - delta*K
        l1 = self.l1 + div0(np.abs(velocity)-self.l1, K)
        num = self.norm_rest + velocity*TARGET
        scaled, norm_rest = np.divmod(num, l1+1)
        total = self.rest + scaled
        if np.max(np.abs(total)) >= LIMIT:
            raise OverflowError('carry limit reached; checkpoint before widening')
        # Divisor slows level changes without truncating the normalized signal.
        threshold = THRESHOLD*self.divisor
        new = np.clip(self.level.astype(np.int64)-div0(total,threshold),-2,2).astype(np.int8)
        spent = (self.level.astype(np.int64)-new)*threshold
        rest = total - spent
        if not (np.array_equal(acc,delta*K+ema_rest)
                and np.array_equal(num,scaled*(l1+1)+norm_rest)
                and np.array_equal(self.rest+scaled,spent+rest)):
            raise ArithmeticError('carry mismatch')
        self.level, self.frac_hi, self.frac_lo = new, hi, lo
        self.velocity, self.ema_rest = velocity, ema_rest
        self.l1, self.norm_rest, self.rest = l1, norm_rest, rest
        self.steps += 1

    def export(self):
        out = {k:getattr(self,k).copy() for k in self.fields}
        out.update(divisor=np.int64(self.divisor), steps=np.int64(self.steps))
        return out

    @classmethod
    def restore(cls, state, size):
        c=cls(state['level'],int(state['divisor']))
        for k in cls.fields:
            a=state[k]
            if a.shape!=(size,) or a.dtype!=getattr(c,k).dtype:
                raise ValueError('bad integer field '+k)
            setattr(c,k,a.copy())
        c.steps=int(state['steps'])
        for name,bound in [('frac_hi',RADIX),('frac_lo',RADIX),('ema_rest',K),
                           ('velocity',2**45),('l1',2**45),('rest',LIMIT)]:
            v=getattr(c,name)
            if (v<=-bound).any() or (v>=bound).any():raise ValueError(name)
        if (c.l1<0).any() or (c.norm_rest<0).any() or (c.norm_rest>c.l1).any() or c.steps<0:
            raise ValueError('corrupt checkpoint')
        return c
