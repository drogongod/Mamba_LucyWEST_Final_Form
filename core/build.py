from pathlib import Path
import ast
def put(path,s):
 with open(path,'x',encoding='utf8',newline='\n') as f:f.write(s)
def read(path):return Path(path).read_text(encoding='utf8')
source=read('reference/byte_mamba.py')
step=next(n for n in ast.parse(source).body if getattr(n,'name','')=='recurrent_step')
put('mamba3_quinary_brick.py',read('cpu.template').replace('STEP_FUNCTION',ast.get_source_segment(source,step)))
src=read('reference/brick_cluster_charlm.py')
src='"""Local copy of WampYr LSL router. Native CPU subclass supplies the brick."""\nimport numpy as np\n'+src[src.index('#',src.index('return new_level')):]
src=src[:src.index('    @classmethod\n    def load_state')]
src=src[:src.index('    def _spawn(self):')]+'    def _spawn(self):\n        raise NotImplementedError\n\n'+src[src.index('    def route(self,'):]
put('brick_cluster_charlm.py',src)
src=read('original/mamba3_brick_cluster.py')
src='"""WampYr router backed by native five-level SISO bricks."""\n'+src[src.index('from brick_cluster_charlm import BrickCluster'):]
src=src.replace('cluster = cls(V, D_brick, seed)','cluster = cls(V, D_brick, seed)\n        from brick_cluster_charlm import NEG_FREEZE_AT_N\n        cluster.neg = _OnlineGaussian(freeze_at_n=NEG_FREEZE_AT_N)')
src=src.replace('        for i in range(n_bricks):','        fields=list(state.keys())\n        for i in range(n_bricks):').replace('v for k, v in state.items() if k.startswith(prefix)','state[k] for k in fields if k.startswith(prefix)')
put('mamba3_brick_cluster.py',src)
src=read('original/mamba3_lutgtlm_ingest.py')
src=src.replace('wampyr_mamba3_quinary_v1_byte256','native5-siso-local-v1').replace('mamba3_mind.npz','native5_mind.npz')
src=src[:src.index('def load_or_init')]+read('persistence.template')
put('mamba3_lutgtlm_ingest.py',src)
