import torch,time,os
torch.set_num_threads(1)
import mamba3_lutgtlm_ingest as mi
import numpy as np
start=time.perf_counter()
pairs=[('The capital of '+c+' is',' '+a+'.') for c,a in zip(['England','France','Germany','Italy','Japan','Spain'],['London','Paris','Berlin','Rome','Tokyo','Madrid'])]
c,_,_=mi.load_or_init('results/fresh-unused.npz')
def probe():
    return [(c.route(c.tfidf_sparse(q),False),ascii(c.generate(mi.enc(q),mi.ITOS,q,n=len(a),temp=0))) for q,a in pairs]
def snap():
    return {k:np.array(v).copy() for k,v in c.export_state().items()}
for i,(q,a) in enumerate(pairs*2):
    old=[b.Win for b in c.bricks]
    idx,loss=c.learn_line(mi._line_batches(q+a)*150,q,1.)
    assert all(np.array_equal(x,c.bricks[j].Win) for j,x in enumerate(old) if j!=idx)
    print(i,idx,len(c.bricks),round(loss,3),probe(),round(time.perf_counter()-start,2),flush=True)
    path='results/stream.npz'
    prev=snap()
    mi.save(c,(i+1)*150,i+1,path)
    c,_,_=mi.load_or_init(path)
    now=snap()
    assert prev.keys()==now.keys() and all(np.array_equal(x,now[k]) for k,x in prev.items())
    print('restart ok',os.path.getsize(path))
print('sleep',c.consolidate(),probe())