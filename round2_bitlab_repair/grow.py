from transfer import *
from guarded import Guard,mark
def attempt(c,q,a,fresh):
    t=copy.deepcopy(c)
    if fresh:
        i=t._spawn()
        t.bricks[i]=new('base')
    else:i=t.locate(q)
    learn(t.bricks[i],q,a)
    t.records[q]=[i,*mark(a)]
    f=t.tfidf_sparse(q)
    t.brick_pos[i].update(f)
    t.neg.update(f)
    t._update_doc_freq(q)
    failed=[p for p in t.records if not t.correct(p)]
    return (None if failed else t),failed

def grow(limit):
    c=Guard(256,64,5)
    count=0
    for q,a in pairs:
        trial=None
        lost=[]
        if c.bricks:
            trial,lost=attempt(c,q,a,False)
            count+=150
        if trial is None and len(c.bricks)<limit:
            trial,fail=attempt(c,q,a,True)
            count+=150
        if trial is not None:c=trial
        print(limit,q,'shared failures',lost,'accepted',trial is not None,len(c.bricks),count,flush=True)
    path='results/grow%d.npz'%limit
    c.write(path)
    c=Guard.read(path)
    print('final',limit,len(c.bricks),count,[c.ask(q,len(a))==a for q,a in pairs],flush=True)
if __name__=='__main__':
    grow(6)
    grow(3)
