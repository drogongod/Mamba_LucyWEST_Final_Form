from related import *
# Examine six-byte answers after every update. Check each required
# next byte for each prompt. Teacher forcing an exact prefix gives the same
# greedy match criterion as generation, with a single forward pass per prompt.
def exact(b,q,a):
    import numpy as np
    y=b.forward_logits(enc(q+a)[:-1])
    return np.array_equal(y[-6:].argmax(-1),enc(a))
def test(reverse):
    order=list(range(len(facts)))
    if reverse:order.reverse()
    m=LM(256,64,5)
    keep=[]
    for j in order:
        q,a=facts[j][:2]
        b=copy.deepcopy(m)
        first_new=None
        accepted=False
        for step in range(1,151):
            b.learn_batch([enc(q+a)])
            if not exact(b,q,a):continue
            if first_new is None:first_new=step
            if not all(exact(b,*facts[k][:2]) for k in keep):continue
            if not all(say(b,facts[k][0])==facts[k][1] for k in keep+[j]):continue
            accepted=True
            m=b
            keep.append(j)
            break
        print(json.dumps(dict(reverse=reverse,j=j,first_new=first_new,steps=step,accepted=accepted,keep=keep)),flush=True)
    print(json.dumps(dict(reverse=reverse,final=keep,near=[say(m,facts[k][2]) for k in keep],questions=[say(m,facts[k][3]) for k in keep])),flush=True)
if __name__=='__main__':
    test(False)
    test(True)

