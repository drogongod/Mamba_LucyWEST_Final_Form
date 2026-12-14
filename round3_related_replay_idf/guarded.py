"""CPU guarded routing. A prompt and answer digest are validation metadata."""
import copy,hashlib,json,re,math
from collections import Counter
import numpy as np
from mamba3_brick_cluster import Mamba3BrickCluster
from brick_cluster_charlm import BrickCluster
from mamba3_lutgtlm_ingest import enc,ITOS,_line_batches
def tokens(q):
    return set(re.findall(r'\w+',q.casefold()))
def mark(a):
    return [len(a.encode()),hashlib.sha256(a.encode()).hexdigest()]

class Guard(Mamba3BrickCluster):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.records={}
        self.rejected=0

    def locate(self,q):
        if not self.records:return self.route(self.tfidf_sparse(q),False)
        sets={p:tokens(p) for p in self.records}
        df=Counter(t for s in sets.values() for t in s)
        x=tokens(q)
        def weight(s):
            return sum(math.log1p(len(sets)/df[t]) if df[t] else math.log1p(len(sets)) for t in sorted(s))
        scores=[(weight(x&s)/(weight(x|s) or 1),p) for p,s in sets.items()]
        score,p=max(scores)
        winners={self.records[k][0] for v,k in scores if v==score}
        if score and len(winners)==1:return self.records[p][0]
        return self.route(self.tfidf_sparse(q),False)

    def ask(self,q,n):
        i=self.locate(q)
        if i is None:return ''
        return self.bricks[i].generate(enc(q),ITOS,n=n,temp=0)

    def correct(self,q):
        _,n,d=self.records[q]
        return hashlib.sha256(self.ask(q,n).encode('latin1')).hexdigest()==d

    def teach(self,q,a,steps=150,confirmed=True):
        if confirmed is not True:return None
        batches=_line_batches(q+a)
        if not q or not a or not batches or steps<1:raise ValueError('invalid lesson')
        trial=copy.deepcopy(self)
        i=trial.locate(q)
        if q in self.records:i=self.records[q][0]
        elif i is None or trial.ask(q,len(a.encode()))!=a.encode().decode('latin1'):
            i=trial._spawn()
            # Matched initialization with the isolated control.
            trial.bricks[i]=type(trial.bricks[i])(self.V,self.D_brick,self.seed)
        trial.records[q]=[i,*mark(a)]
        f=trial.tfidf_sparse(q)
        for _ in range(steps):
            for b in batches:trial.bricks[i].learn_batch(b)
        trial.brick_pos[i].update(f)
        trial.neg.update(f)
        trial._update_doc_freq(q)
        if not all(trial.correct(p) for p in trial.records):
            self.rejected+=1
            return None
        self.__dict__.update(trial.__dict__)
        return i

    def consolidate(self):
        if not self.records:return 0
        trial=copy.deepcopy(self)
        old=list(trial.bricks)
        count=BrickCluster.consolidate(trial)
        if not count:return 0
        for p,r in trial.records.items():
            brick=old[r[0]]
            r[0]=trial.bricks.index(brick) if brick in trial.bricks else trial.route(trial.tfidf_sparse(p),False)
        if not all(trial.correct(p) for p in trial.records):return 0
        self.__dict__.update(trial.__dict__)
        return count

    def export_state(self):
        return dict(super().export_state(),guard=np.array(json.dumps(self.records)),rejected=np.int64(self.rejected))

    @classmethod
    def load_state(cls,state):
        obj=super().load_state(state)
        obj.records=json.loads(str(state['guard']))
        obj.rejected=int(state['rejected'])
        return obj

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as z:return cls.load_state(z)
    def write(self,path):
        import os,tempfile
        from pathlib import Path
        path=Path(path)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if 'guard' not in z:raise ValueError('unrelated file')
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            np.savez_compressed(f,**self.export_state())
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,path)

