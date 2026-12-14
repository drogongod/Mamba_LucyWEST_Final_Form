from train import facts,alts,load,say,path,np,sys,Path,json,hashlib
import functools
# Nonsemantic features. No nearest-prompt lookup or rewriting.
def features(q):
    x=np.zeros(2048,np.int32)
    s='  '+q.lower()+'  '
    for i in range(len(s)-2):
        j=int.from_bytes(hashlib.sha256(s[i:i+3].encode()).digest()[:2],'little')%len(x)
        x[j]=1
    return x
def classifier(removed):
    w=np.zeros((5,2048),np.int8)
    for epoch in range(30):
        errors=0
        for i,(q,*_) in enumerate(facts):
            label=4 if i in removed else i//2
            x=features(q)
            scores=w@x
            scores[label]-=4
            wrong=int(scores.argmax())
            if wrong!=label:
                w[label]=np.clip(w[label]+x,-2,2)
                w[wrong]=np.clip(w[wrong]-x,-2,2)
                errors+=1
        if not errors:break
    return w
load=functools.lru_cache(None)(load)
@functools.lru_cache(None)
def generate(e,p,phase,q):
    return say(load(e,p,phase),q)
def sha(e,p,phase):
    return hashlib.sha256(path(e,p,phase).read_bytes()).hexdigest()
def transition(tier,phase,event):
    if tier==3:return phase
    if event=='delete':return 'erase'
    if event=='contradict' and tier<2 and phase!='erase':return 'edit'
    return phase
def execute(e,r,stage):
    file=Path('runs')/(e+str(r)+stage+'.npz')
    tiers=(np.arange(4)+r)%4
    if sys.argv[1]=='write':
        phases=['initial']*4
        if stage!='base':
            phases=[transition(t,u,'contradict') for t,u in zip(tiers,phases)]
        if stage=='deleted':
            phases=[transition(t,u,'delete') for t,u in zip(tiers,phases)]
        removed={2*p for p,u in enumerate(phases) if u=='erase'}
        w=classifier(removed)
        age={'base':0,'conflict':0,'t15':15,'t30':30,'t60':60,'deleted':60}[stage]
        np.savez_compressed(file,tiers=tiers,w=w,phases=phases,age=age,hashes=[sha(e,p,u) for p,u in enumerate(phases)])
    with np.load(file,allow_pickle=False) as snap:
        tiers,w,phases,age=snap['tiers'],snap['w'],snap['phases'],int(snap['age'])
        assert list(snap['hashes'])==[sha(e,p,u) for p,u in enumerate(phases)]
    gain=np.where(tiers==1,max(8,10-age//15)/10,1.)
    for i,f in enumerate(facts):
        p=i//2
        tier=int(tiers[p])
        for kind,index in [('exact',0),('near',2),('question',3)]:
            q=f[index]
            s=(w@features(q)).astype(float)
            s[:4]*=gain
            picked=int(s.argmax()) if s.max()>0 else 4
            out=None if picked==4 else generate(e,picked,phases[picked],q)
            forced=generate(e,p,phases[p],q)
            expected=f[1]
            if i%2==0 and stage!='base' and tier<2:expected=alts[i]
            if i%2==0 and stage=='deleted' and tier!=3:expected=None
            print(json.dumps(dict(engine=e,rotation=r,stage=stage,tier=tier,index=i,kind=kind,
                owner=p,selected=picked,gain=float(gain[p]),signal=float(s[p]),out=out,forced=forced,
                phase=str(phases[p]),expected=expected,ok=out==expected,prior=f[1],alternate=alts[i])))
if __name__=='__main__':
    for e in ['gdn','mamba']:
        for r in range(4):
            for stage in ['base','conflict','t15','t30','t60','deleted']:execute(e,r,stage)

