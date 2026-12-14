from cores import model
import sys,numpy as np,torch,json,hashlib
from pathlib import Path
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
assert all(len(a.encode())==6 for _,a,*_ in facts)
enc=lambda s:list(s.encode())
ITOS=dict(enumerate(map(chr,range(256))))
def say(b,q):return b.generate(enc(q),ITOS,n=6,temp=0)

alts=[' Nova.',' Kira.',' Rome.',' gold.',' Ezra.',' Bali.',' pink.',' dusk.']
def path(e,p,phase):return Path('models')/(e+str(p)+phase+'.npz')
def save(b,e,p,phase):
    np.savez_compressed(path(e,p,phase),**b.export_state())
def load(e,p,phase):
    m=model(e)
    with np.load(path(e,p,phase),allow_pickle=False) as z:m.load_state(z)
    return m
def train(e,p,phase):
    a=2*p
    b=load(e,p,'initial') if phase=='edit' else model(e)
    before=b.Win
    targets={a:alts[a] if phase=='edit' else facts[a][1],a+1:facts[a+1][1]}
    if phase=='erase':del targets[a]
    cycle=list(targets)
    best=-1
    for block in range(1,9):
        for s in range(50):
            j=cycle[s%len(cycle)]
            b.learn_batch([enc(facts[j][0]+targets[j])])
        outputs={j:say(b,facts[j][0]) for j in targets}
        score=sum(outputs[j]==v for j,v in targets.items())
        print(json.dumps(dict(engine=e,pair=p,phase=phase,updates=block*50,score=score,out=outputs,changed=int(np.sum(before!=b.Win)))),flush=True)
        if score>best:
            best=score
            save(b,e,p,phase)
        if best==len(targets):break
if __name__=='__main__':
    for phase in ('initial','edit','erase'):
        for p in range(4):train(sys.argv[1],p,phase)

