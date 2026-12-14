import torch,time
torch.set_num_threads(1)
from mamba3_brick_lm import Mamba3QuinaryBrickLM
import mamba3_lutgtlm_ingest as mi
q='The capital of England is'
b=mi._line_batches(q+' London.')[0]
for div in [32,64,16,128,8,1]:
 m=Mamba3QuinaryBrickLM(256,64,0,div)
 start=time.perf_counter()
 for i in range(151):
    if i in [0,20,50,100,150]:
        out=m.generate(mi.enc(q),mi.ITOS,n=8,temp=0)
        print(div,i,repr(out),round(time.perf_counter()-start,2),flush=True)
    if i<150:m.learn_batch(b)
