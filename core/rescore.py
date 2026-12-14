"""Run from the review folder. Does not train or save."""
import sys,os,hashlib,ast
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'restored'/'WampYr-Mamba3-Native5-CPU'
def check(folder,name):
    for row in (root/name).read_text().splitlines():
        expected,key=row.split('  ',1)
        if hashlib.sha256((folder/key).read_bytes()).hexdigest()!=expected:raise ValueError(key)
check(root,'ARCHIVE.sha256')
check(base,'SOURCE.sha256')
print('backup and extracted hashes OK')
sys.path.insert(0,str(base))
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(1)
import mamba3_lutgtlm_ingest as io
queries=['The capital of '+s+' is' for s in ['England','France','Germany','Italy','Japan','Spain']]
answers=[' London.',' Paris.',' Berlin.',' Rome.',' Tokyo.',' Madrid.']
folder=base/'results'
rows=[s for s in (folder/'stream.log').read_text().splitlines() if s[:1].isdigit()]
hits=[]
for i,row in enumerate(rows):
    probe=ast.literal_eval(row[row.index('['):row.rindex(']')+1])
    hits.append(ast.literal_eval(probe[i%6][1])==answers[i%6])
print('immediate from recorded generations',sum(hits),len(rows))
def ask(c,q,n):
    return c.generate(io.enc(q),io.ITOS,q,n=n,temp=0)
def score(c):
    out=[ask(c,q,len(a)) for q,a in zip(queries,answers)]
    print(len(c.bricks),'bricks',ascii(out),sum(a==v for a,v in zip(answers,out)),'/6')
c,seen,ingests=io.load_or_init(folder/'stream.npz')
print('steps and lessons',seen,ingests)
score(c)
print('in-memory merges',c.consolidate())
score(c)
out=[]
for q,a in zip(queries,[' Oslo.']+answers[1:]):
    path=folder/'pinned'/(hashlib.sha256(q.encode()).hexdigest()+'.npz')
    out.append(ask(io.load_or_init(path)[0],q,len(a)))
print('pinned AFTER synthetic correction',ascii(out))
print('matches edited targets',sum(x==y for x,y in zip(out,[' Oslo.']+answers[1:])), '/6')
