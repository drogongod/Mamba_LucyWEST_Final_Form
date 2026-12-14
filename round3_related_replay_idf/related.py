import sys,copy,json
from pathlib import Path
from guarded import Guard,mark
from mamba3_lutgtlm_ingest import enc,ITOS
from mamba3_brick_lm import Mamba3QuinaryBrickLM as LM
import torch
torch.set_num_threads(1)
facts=[
('The expedition ship is named',' Iris.','Our expedition ship is named','What is the name of the expedition ship?'),
('The captain of Iris is',' Mira.','The skipper of Iris is','Who commands Iris?'),
('Mira sails from',' Lima.','Captain Mira sails from','Where does Mira depart from?'),
('Iris carries a cargo of',' jade.','The ship carries a cargo of','What cargo is aboard Iris?'),
('Mira delivers the jade to',' Oren.','The captain delivers the jade to','Who receives the jade from Mira?'),
('Oren lives on the island of',' Nilo.','The recipient lives on the island of','Which island is home to Oren?'),
('The beacon on Nilo glows',' blue.','The island beacon glows','What color is the light on Nilo?'),
('Iris reaches Nilo at',' dawn.','The ship reaches Nilo at','When does Iris arrive at Nilo?')]
assert all(len(enc(a))==6 for _,a,*_ in facts)
def say(b,q):return b.generate(enc(q),ITOS,n=6,temp=0)
def attempt(c,j,fresh,replay):
    q,a,*_=facts[j]
    t=copy.deepcopy(c)
    if fresh:
        i=t._spawn()
        t.bricks[i]=LM(256,64,5)
    else:i=t.locate(q)
    t.records[q]=[i,*mark(a)]
    f=t.tfidf_sparse(q)
    t.brick_pos[i].update(f)
    t.neg.update(f)
    t._update_doc_freq(q)
    lessons=[j]
    if replay:lessons += [k for k,(p,*_) in enumerate(facts) if p in c.records]
    for step in range(150):
        p,v,*_=facts[lessons[step%len(lessons)]]
        t.bricks[i].learn_batch([enc(p+v)])
    outputs={k:t.ask(p,6) for k,(p,*_) in enumerate(facts) if p in t.records}
    broken=[k for k,y in outputs.items() if y!=facts[k][1] and k!=j]
    ok=outputs[j]==a and not broken
    print(json.dumps(dict(j=j,fresh=fresh,brick=i,broken=broken,new_ok=outputs[j]==a,outputs=outputs,accept=ok)),flush=True)
    return (t if ok else None),broken
def train(mode):
    c=Guard(256,64,5)
    for j in range(len(facts)):
        trial,lost=attempt(c,j,not c.bricks,mode=='replay')
        if lost and mode=='growth':
            trial,_=attempt(c,j,True,False)
        if trial is not None:c=trial
        print(json.dumps(dict(stage=j,bricks=len(c.bricks),retained=len(c.records))),flush=True)
    c.write('results/'+mode+'.npz')
if __name__=='__main__':train(sys.argv[1])

