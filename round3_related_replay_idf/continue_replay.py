from related import *
import numpy as np
def read(path):
    b=LM(256,64,5)
    with np.load(path,allow_pickle=False) as f:b.load_state(f)
    return b
b=read('results/joint.npz')
best=-1
for stage in range(6):
    if stage:
        for i in range(160):
            q,a=facts[i%8][:2]
            b.learn_batch([enc(q+a)])
    outputs=[say(b,p) for p,*_ in facts]
    score=sum(x==f[1] for x,f in zip(outputs,facts))
    print(json.dumps(dict(steps=b.state.steps,outputs=outputs,score=score)),flush=True)
    if score>best:
        np.savez_compressed('results/best.npz',**b.export_state())
        best=score
        saved=outputs
b=read('results/best.npz')
assert saved==[say(b,p) for p,*_ in facts]
for j in [0,2,3]:
    out=[say(b,f[j]) for f in facts]
    print(json.dumps(dict(reloaded=b.state.steps,field=j,outputs=out,correct=[k for k,y in enumerate(out) if y==facts[k][1]])))
