import json,hashlib
from pathlib import Path
def read(name):
    return [json.loads(s) for s in Path(name+'.jsonl').read_text(encoding='utf-8-sig').splitlines()]
data=read('before')
assert data==read('after') and len(data)==1152
print('fresh process parity',len(data))
for e in ['gdn','mamba']:
    print(e)
    for t in range(4):
        for stage in ['base','conflict','t15','t30','t60','deleted']:
            rows=[v for v in data if v['engine']==e and v['tier']==t and v['stage']==stage]
            def group(k):return [r for r in rows if r['kind']==k]
            def score(k,field):return sum(r[field]==r['expected'] for r in group(k))
            exact=group('exact')
            assert len(exact)==8
            print(t,stage,'signal',sum(r['signal'] for r in exact)/8,'(exact near question) routed',*[score(k,'out') for k in ['exact','near','question']],'forced',*[score(k,'forced') for k in ['exact','near','question']],'target/neighbor',*[sum(r['ok'] for r in exact if r['index']%2==i) for i in [0,1]])
            if stage=='deleted' and t!=3:
                wiped=[r for r in rows if r['index']%2==0]
                print('old/new answer leaks of 12',*[sum(r[f] in (r['prior'],r['alternate']) for r in wiped) for f in ['out','forced']])
    if Path('noreplay.jsonl').exists():
        a=[v for v in read('noreplay') if v['engine']==e and v['field']==0]
        print('no replay edited,neighbor,total',sum(x['edit'] for x in a),sum(x['neighbor'] for x in a),len(a))
