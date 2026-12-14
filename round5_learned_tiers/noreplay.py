from train import *
for e in ['gdn','mamba']:
    for p in range(4):
        a=2*p
        b=load(e,p,'initial')
        n=load(e,p,'edit').state.steps-b.state.steps
        assert n>=50
        for _ in range(n):b.learn_batch([enc(facts[a][0]+alts[a])])
        for j in [0,2,3]:
            out=[say(b,facts[i][j]) for i in (a,a+1)]
            print(json.dumps(dict(engine=e,pair=p,field=j,steps=n,outputs=out,edit=out[0]==alts[a],neighbor=out[1]==facts[a+1][1])),flush=True)

