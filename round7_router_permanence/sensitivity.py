from branch import *
from itertools import product
from pathlib import Path
# Generic bounded adjacency tree. Route by base-width digits of int key.
class Index:
    def __init__(self,width,depth=0):
        self.width=width
        self.depth=depth
        self.routes={}
        self.leaf=True
    def digit(self,k):return (k//self.width**self.depth)%self.width
    def add(self,k):
        if self.leaf:
            if k in self.routes:return
            if len(self.routes)<self.width:
                self.routes[k]=True
                return
            prev=list(self.routes)
            self.routes={}
            self.leaf=False
            for i in prev:self.add(i)
        j=self.digit(k)
        if j not in self.routes:self.routes[j]=Index(self.width,self.depth+1)
        self.routes[j].add(k)
    def lookup(self,k):
        if self.leaf:return k in self.routes
        j=self.digit(k)
        return j in self.routes and self.routes[j].lookup(k)
    def walk(self):
        if self.leaf:yield from self.routes
        else:
            for x in self.routes.values():yield from x.walk()
    def sizes(self):
        yield self.depth,len(self.routes)
        if not self.leaf:
            for y in self.routes.values():yield from y.sizes()
class Branches(Branch):
    def __init__(self,width,threshold):
        super().__init__()
        self.width=width
        self.threshold=threshold
    def event(self,i,q,context,significant=False):
        self.access[i]+=1
        self.contexts[i].add(context)
        for cue in sorted(words(q)):
            if len(self.cues[i])<self.width:self.cues[i].add(cue)
        if significant or (self.access[i]>=self.threshold and len(self.contexts[i])>=2 and len(self.cues[i])>=2):
            self.live.add(i)
        if i in self.live:
            for cue in sorted(self.cues[i]):
                self.roots.setdefault(cue,Index(self.width)).add(i)
def run():
    W=router(5)
    questions=[(i,q) for qs in reserved.values() for i,q in enumerate(qs)]
    for width in [4,8,12,16,24]:
        root=Index(width)
        for i in range(4096):root.add(i)
        assert all(root.lookup(i) for i in range(4096)) and not root.lookup(4096)
        nodes=list(root.sizes())
        assert max(s for d,s in nodes)<=width
        for threshold in (2,3,5,7):
            b=Branches(width,threshold)
            for col in range(6):
                for i,f in enumerate(facts):b.event(i,(f[0],*forms[i])[col],col)
            hits=sum(pick(W@features(q)+4*b.vote(q))==i//2 for i,q in questions)
            print('width threshold active correct nodes depth',width,threshold,len(b.live),hits,len(nodes),max(d for d,n in nodes))
    # Positive associations + scoped abstention. Only pre-registered forms.
    released=0
    for r in range(4):
        tiers=(np.arange(4)+r)%4
        gain=np.r_[np.where(tiers==1,.8,1.),1.]
        w=classifier(set())
        def score(q,gone):
            s=w@features(q)*gain+4*crossings(q)
            if signature(q) in gone:s[4]=max(s)+1
            return s
        protected=[q for i,f in enumerate(facts) if tiers[i//2]==3 for q in (f[0],f[2],f[3])]
        baseline=[score(q,set()) for q in protected]
        gone=set()
        for j in range(0,8,2):
            if tiers[j//2]==3:continue
            proposed=gone|{signature(q) for q in (facts[j][0],*forms[j])}
            if not all(np.array_equal(score(q,proposed),s) for q,s in zip(protected,baseline)):
                raise RuntimeError('protected route drift')
            gone=proposed
            released+=1
            assert all(pick(score(q,gone))==4 for q in (facts[j][0],*forms[j]))
        for kind,qs in [('exact',tests['original']),('near',tests['near']),('direct',tests['direct'])]:
            print(r,kind,'protected correct',sum(pick(score(q,gone))==i//2 for i,q in enumerate(qs) if tiers[i//2]==3),
              'deleted abstentions',sum(pick(score(q,gone))==4 for i,q in enumerate(qs) if i%2==0 and tiers[i//2]!=3))
    print('deletes committed',released)
if __name__=='__main__':run()
