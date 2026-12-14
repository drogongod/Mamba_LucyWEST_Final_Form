from train import *
from curriculum import forms
e=sys.argv[1]
for p in range(4):
    b=load(e,p,'initial')
    best=(-1,-1)
    for step in range(241):
        if step:
            i=2*p+(step-1)%2
            q=(facts[i][0],*forms[i])[(step-1)//2%6]
            b.learn_batch([enc(q+facts[i][1])])
        if step%60==0:
            target=range(p*2,p*2+2)
            score=(sum(say(b,facts[i][0])==facts[i][1] for i in target),
                   sum(say(b,q)==facts[i][1] for i in target for q in forms[i]))
            print(json.dumps(dict(engine=e,pair=p,step=step,score=score)),flush=True)
            if score>best:
                save(b,e,p,'expandedGuard')
                best=score
    save(b,e,p,'expanded')

