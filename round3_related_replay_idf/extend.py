from related import *
import numpy as np
extra=[
('Oren stores the jade in a',' cave.','Oren keeps the jade in a','Where does Oren store the jade?'),
('The cave is guarded by',' Luna.','The storage cave is guarded by','Who guards the cave?'),
('Luna signals Iris with a',' bell.','Luna alerts Iris with a','What does Luna use to signal Iris?'),
('The bell is made of',' iron.','The signal bell is made of','What metal forms the bell?')]
items=facts+extra
def restore(path):
    b=LM(256,64,5)
    with np.load(path,allow_pickle=False) as f:b.load_state(f)
    return b
b=restore('results/best.npz')
assert all(say(b,q)==a for q,a,*_ in facts)
n=8
print(json.dumps(dict(verified=n,steps=b.state.steps)),flush=True)
for k in range(9,13):
    for block in range(1,6):
        for i in range(k*10):
            q,a=items[(k-1+i)%k][:2]
            b.learn_batch([enc(q+a)])
        out=[say(b,f[0]) for f in items[:k]]
        correct=[i for i,y in enumerate(out) if y==items[i][1]]
        print(json.dumps(dict(k=k,block=block,steps=b.state.steps,outputs=out,correct=correct)),flush=True)
        if len(correct)==k:
            n=k
            path='results/verified%d.npz'%n
            np.savez_compressed(path,**b.export_state())
            b=restore(path)
            assert out==[say(b,f[0]) for f in items[:k]]
            for j in (2,3):
                y=[say(b,f[j]) for f in items[:k]]
                print(json.dumps(dict(n=n,field=j,outputs=y,correct=[i for i,w in enumerate(y) if w==items[i][1]])),flush=True)
            break
    else:break
print(json.dumps(dict(final_verified=n)))
