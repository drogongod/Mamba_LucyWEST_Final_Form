from branch import *
from train import load,say
from pathlib import Path
for e in ['gdn','mamba']:
    rows=[json.loads(x) for x in Path(e+'-first.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    for stage in ['initial','mixedGuard','expanded','expandedGuard']:
        original=[r for r in rows if r['stage']==stage and r['kind']=='original']
        a=[r for r in rows if r['stage']==stage and r['kind']!='original']
        assert len(a)==24 and len(original)==8
        print(e,stage,'original',sum(r['out']==r['target'] for r in original),'unseen/fixed/forced/votes',*[sum(r[k]==r['target'] for r in a) for k in ['out','fixed','forced','assoc']],'route',sum(r['pick']==r['assigned'] for r in a),'facts',len({r['i'] for r in a if r['out']==r['target']}))
        if stage!='expandedGuard':continue
        b=build()
        w=router(5)
        bricks=[load(e,i,stage) for i in range(4)]
        right=exact=orig=0
        with open(e+'-branch.jsonl','w') as f:
            for r in a+original:
                q=r['q']; j=pick(w@features(q)+4*b.vote(q))
                y=None if j==4 else say(bricks[j],q)
                if r['kind']=='original':orig+=y==r['target']
                else:
                    right+=j==r['assigned']
                    exact+=y==r['target']
                print(json.dumps(dict(q=q,picked=j,out=y,target=r['target'])),file=f)
        print('branch original, routes, answers',orig,right,exact)

