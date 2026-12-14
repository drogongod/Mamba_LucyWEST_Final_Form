from lucy import run,Path
pairs=[('The capital of '+c+' is',' '+a+'.') for c,a in zip(['England','France','Germany','Italy','Japan','Spain'],['London','Paris','Berlin','Rome','Tokyo','Madrid'])]
root=Path('results/pinned')
root.mkdir()
for q,a in pairs:
    assert run(root,q,pinned=True) is None
    print(q,ascii(run(root,q,a,n=len(a),pinned=True)),flush=True)
def check():
    outputs=[run(root,q,n=len(a),pinned=True) for q,a in pairs]
    print(ascii(outputs),sum(x==a for x,(_,a) in zip(outputs,pairs)),sum(x.stat().st_size for x in root.glob('*.npz')))
check()
print('changed wording',run(root,'England capital?',pinned=True))
print('counterfactual edit',ascii(run(root,pairs[0][0],' Oslo.',n=6,pinned=True)))
check()