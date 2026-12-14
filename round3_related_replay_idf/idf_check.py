from mamba3_lutgtlm_ingest import load_or_init,enc,ITOS
import brick_cluster_charlm as router
import torch
torch.set_num_threads(1)
pairs=[('The capital of '+c+' is',' '+a+'.') for c,a in zip(['England','France','Germany','Italy','Japan','Spain'],['London','Paris','Berlin','Rome','Tokyo','Madrid'])]
def ask(c):
    scores=[c.generate(enc(q),ITOS,q,n=len(a),temp=0) for q,a in pairs]
    print('bricks',len(c.bricks),'answers',ascii(scores),'matches',[q for (q,a),s in zip(pairs,scores) if a==s])
for threshold in [20,2]:
    router.IDF_MIN_DOCS=threshold
    c,steps,events=load_or_init('idf/idf%d.npz'%threshold)
    assert steps==1800 and events==12
    print('IDF',threshold,steps,events)
    ask(c)
    print('merged',c.consolidate())
    ask(c)

