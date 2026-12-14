"""Bounded routing experiment. No answer strings in the index."""
import collections,hashlib,re,json
import numpy as np
from curriculum import facts,forms,reserved,tests
from eval7 import router,features, classifier,crossings
def words(q):
    return set(re.findall('[a-z0-9]+',q.lower()))-set('a the does do to of is what which me tell who name in at from on and for where when how'.split())
class Node:
    def __init__(self):
        self.children={}
    def add(self,n,depth=0):
        if -1 in self.children:raise ValueError
        if self.children and isinstance(next(iter(self.children.values())),Node):
            self.children.setdefault((n//12**depth)%12,Node()).add(n,depth+1)
        elif len(self.children)<12 or n in self.children:self.children[n]=True
        else:
            old=list(self.children)
            self.children={i:Node() for i in range(12)}
            for k in old+[n]:self.add(k,depth)
    def walk(self):
        for n,v in self.children.items():
            if v is True:yield n
            else:yield from v.walk()
    def nodes(self,level=0):
        yield len(self.children),level
        for v in self.children.values():
            if v is not True:yield from v.nodes(level+1)
class Branch:
    def __init__(self):
        self.access=collections.Counter()
        self.cues=collections.defaultdict(set)
        self.contexts=collections.defaultdict(set)
        self.live=set()
        self.roots={}
        self.back={}
    def event(self,i,q,context,significant=False):
        self.access[i]+=1
        self.cues[i].update(words(q))
        self.contexts[i].add(context)
        if significant or (self.access[i]>=3 and len(self.contexts[i])>=2 and len(self.cues[i])>=2):
            self.live.add(i)
        if i in self.live:
            # Each promoted endpoint records up to 12 reverse links.
            back=self.back.setdefault(i,[])
            for cue in sorted(self.cues[i]):
                if cue in back or len(back)==12:continue
                self.roots.setdefault(cue,Node()).add(i)
                back.append(cue)
    def vote(self,q):
        votes=collections.Counter()
        for cue in sorted(words(q)&self.roots.keys()):
            owners=list(self.roots[cue].walk())
            for i in owners:votes[i]+=1/len(owners)
        a=np.zeros(5)
        for i,v in votes.items():
            if v>=1:a[i//2]+=v
        return a
def build():
    b=Branch()
    for col in range(6):
        for i,f in enumerate(facts):b.event(i,(f[0],*forms[i])[col],col)
    return b
def signature(q):return ' '.join(q.lower().split())
def pick(s):return int(s.argmax()) if s.max()>0 else 4
def trials():
    b=build()
    for method in ['original','votes','branch','guard','scoped']:
        counts=collections.Counter()
        for rotation in range(4):
            t=(np.arange(4)+rotation)%4
            gains=np.r_[np.where(t==1,.8,1.),1.]
            removed={i for i in range(0,8,2) if t[i//2]!=3}
            protected=[q for i,f in enumerate(facts) if t[i//2]==3 for q in (f[0],f[2],f[3])]
            def scores(q,deleted):
                s=classifier(set() if method=='scoped' else deleted)@features(q)*gains
                if method=='votes':s+=4*crossings(q)
                if method=='branch':s+=4*b.vote(q)
                if method=='scoped' and any(signature(facts[i][0])==signature(q) for i in deleted):s[4]=max(s)+1
                return s
            before=np.array([scores(q,set()) for q in protected])
            after=np.array([scores(q,removed) for q in protected])
            veto=method in ('guard','scoped') and not np.array_equal(before,after)
            if veto:after=before
            counts['vetoed_batches']+=int(veto)
            counts['protected_vectors_changed']+=int(np.any(before!=after,axis=1).sum())
            counts['choice_changes']+=sum(pick(x)!=pick(y) for x,y in zip(before,after))
            counts['new_abstain']+=sum(pick(x)!=4 and pick(y)==4 for x,y in zip(before,after))
            counts['correct_after']+=sum(pick(y)==int(np.argmax(t)) for y in after)
            for idx in [0,2,3]:
                counts['abstain_'+str(idx)]+=sum(pick(scores(facts[i][idx],set() if veto else removed))==4 for i in removed)
            if method=='scoped':
                for i in removed:
                    assert all(np.array_equal(scores(q,{i}),z) for q,z in zip(protected,before))
        print(method,dict(counts))
    toy=Branch()
    for i in range(4096):
        for _ in range(3):toy.event(i,'common left'+str(i),'same')
        assert i not in toy.live
        toy.event(i,'common right'+str(i),'other')
    toy.event(4096,'alarm','one',True)
    assert 4096 in toy.live
    nodes=list(toy.roots['common'].nodes())
    assert set(toy.roots['common'].walk())==set(range(4096))
    assert max(x for x,y in nodes)<=12 and max(map(len,toy.back.values()))<=12
    print('common index',len(nodes),'nodes, width',max(x for x,y in nodes),'depth',max(y for x,y in nodes),'postings examined',len(list(toy.roots['common'].walk())))
if __name__=='__main__':trials()
