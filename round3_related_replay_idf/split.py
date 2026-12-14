from related import *
import numpy as np
extra=[('Oren stores the jade in a',' cave.','Oren keeps the jade in a','Where does Oren store the jade?'),
('The cave is guarded by',' Luna.','The storage cave is guarded by','Who guards the cave?')]
items=facts+extra
c=Guard(256,64,5)
c._spawn()
with np.load('results/verified9.npz',allow_pickle=False) as z:c.bricks[0].load_state(z)
for q,a,*_ in items[:9]:
    c.records[q]=[0,*mark(a)]
    f=c.tfidf_sparse(q)
    c.brick_pos[0].update(f)
    c.neg.update(f)
    c._update_doc_freq(q)
    assert c.correct(q)
q,a,*_=items[9]
assert c.teach(q,a)==1
c.write('results/split.npz')
c=Guard.read('results/split.npz')
for j in (0,2,3):
    ys=[c.ask(f[j],6) for f in items]
    routes=[c.locate(f[j]) for f in items]
    direct=[say(c.bricks[int(k==9)],f[j]) for k,f in enumerate(items)]
    print(json.dumps(dict(field=j,outputs=ys,routes=routes,forced=direct,correct=[k for k,f in enumerate(items) if ys[k]==f[1]])))

