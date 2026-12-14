from related import *
import numpy as np
# No veto. Keep all lessons in a round robin even when an earlier one fails.
b=LM(256,64,5)
for k in range(1,9):
    for step in range(150):
        q,a=facts[(k-1+step)%k][:2]
        b.learn_batch([enc(q+a)])
    out=[say(b,p) for p,*_ in facts[:k]]
    print(json.dumps(dict(k=k,outputs=out,correct=[i for i,y in enumerate(out) if y==facts[i][1]])),flush=True)
np.savez_compressed('results/joint.npz',**b.export_state())
clone=LM(256,64,5)
with np.load('results/joint.npz',allow_pickle=False) as f:clone.load_state(f)
assert out==[say(clone,p) for p,*_ in facts]
for tag,index in [('near',2),('question',3)]:
    out=[say(clone,f[index]) for f in facts]
    print(json.dumps(dict(kind=tag,outputs=out,correct=[i for i,y in enumerate(out) if y==facts[i][1]])))
