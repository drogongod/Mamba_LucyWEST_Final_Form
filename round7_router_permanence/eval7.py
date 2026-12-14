from curriculum import forms,reserved,tests
from train import *
from probe import features,classifier
from functools import lru_cache
def router(n):
    w=np.zeros((5,2048),np.int8)
    for epoch in range(30):
        errors=0
        for i,f in enumerate(facts):
            for q in (f[0],*forms[i][:n]):
                x=features(q)
                s=w@x
                s[i//2]-=4
                j=int(s.argmax())
                if j!=i//2:
                    w[i//2]=np.clip(w[i//2]+x,-2,2)
                    w[j]=np.clip(w[j]-x,-2,2)
                    errors+=1
        if not errors:break
    return w
def choose(w,q):
    s=w@features(q)
    return int(s.argmax()) if s.max()>0 else 4
@lru_cache(None)
def gram(q):
    x=features(q)
    return x/np.linalg.norm(x)
# One vote per wording family and brick, only on a clear match.
@lru_cache(None)
def crossings(q):
    result=np.zeros(5)
    for col in range(6):
        sims=np.array([gram(q)@gram((f[0],*forms[i])[col]) for i,f in enumerate(facts)]).reshape(4,2).max(1)
        j=sims.argmax()
        if sims[j]>=0.25 and sims[j]-sorted(sims)[-2]>=0.05:
            result[j]+=1
    return result
def main(e):
    ws=[router(n) for n in (0,2,5)]
    assert np.array_equal(ws[0],classifier(set()))
    if sys.argv[2]=='restart':
        with np.load(e+'-routes.npz') as z:
            assert np.array_equal(ws,z['weights'])
            ws=z['weights']
    else:np.savez(e+'-routes.npz',weights=ws)
    cache={}
    for stage,wi in [('initial',0),('mixedGuard',1),('expanded',2),('expandedGuard',2)]:
        bs=[load(e,p,stage) for p in range(4)]
        codes=[hashlib.sha256(b.Win.tobytes()).digest() for b in bs]
        def answer(p,q):
            if p==4:return None
            k=codes[p],q
            if k not in cache:cache[k]=say(bs[p],q)
            return cache[k]
        for kind,prompts in dict(original=tests['original'],**reserved).items():
            for i,q in enumerate(prompts):
                p=i//2
                j=choose(ws[wi],q)
                fixed=choose(ws[0],q)
                v=ws[wi]@features(q)+4*crossings(q) if wi==2 else ws[wi]@features(q)
                k=int(v.argmax()) if v.max()>0 else 4
                print(json.dumps(dict(engine=e,stage=stage,kind=kind,i=i,q=q,target=facts[i][1],assigned=p,pick=j,association=k,
                    out=answer(j,q),forced=answer(p,q),fixed=answer(fixed,q),assoc=answer(k,q))),flush=True)
if __name__=='__main__':main(sys.argv[1])

