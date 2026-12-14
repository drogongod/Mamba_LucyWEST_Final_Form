"""Host-free local byte learning. Use one writer at a time."""
import argparse,hashlib
from pathlib import Path
import torch
import mamba3_lutgtlm_ingest as mi
torch.set_num_threads(1)

def run(root,prompt,answer=None,steps=150,n=8,pinned=False):
    if not prompt or steps<1 or n<1:raise ValueError('empty prompt or invalid count')
    key=hashlib.sha256(prompt.encode()).hexdigest() if pinned else 'router'
    path=Path(root)/(key+'.npz')
    c,seen,ingests=mi.load_or_init(path)
    if answer is not None:
        batches=mi._line_batches(prompt+answer)
        if not batches or not answer:raise ValueError('lesson too short')
        if pinned:
            if not c.bricks:c._spawn()
            if len(c.bricks)!=1:raise ValueError('expected dedicated brick')
            for _ in range(steps):
                for b in batches:c.bricks[0].learn_batch(b)
        else:c.learn_line(batches*steps,prompt,1.)
        mi.save(c,seen+steps*len(batches),ingests+1,path)
    if not c.bricks:return None
    return mi.bytes_to_text(c.generate(mi.enc(prompt),mi.ITOS,prompt,n=n,temp=0))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prompt')
    p.add_argument('--teach')
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--bytes',type=int,default=8)
    p.add_argument('--pinned',action='store_true')
    a=p.parse_args()
    out=run(Path(__file__).resolve().parent/'data'/'local',a.prompt,a.teach,a.steps,a.bytes,a.pinned)
    print(ascii(out))