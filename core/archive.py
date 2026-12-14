from pathlib import Path
import hashlib,zipfile,sys,platform,subprocess
root=Path(__file__).resolve().parent
source=root.parent/'WampYr-Mamba3-Native5-CPU'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(d):
    return {p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file()}
def write(name,txt):
    with (root/name).open('x',encoding='utf8') as f:f.write(txt)
before=inventory(source)
z=root/'WampYr-Mamba3-Native5-CPU.zip'
with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
    for p in source.rglob('*'):
        if p.is_symlink():raise RuntimeError(p)
        archive.write(p,p.relative_to(source.parent))
dest=root/'restored'
dest.mkdir()
with zipfile.ZipFile(z) as archive:
    assert archive.testzip() is None
    archive.extractall(dest)
copy=dest/source.name
assert before==inventory(copy)==inventory(source)
write('SOURCE.sha256',''.join(f'{v}  {k}\n' for k,v in before.items()))
write('ARCHIVE.sha256',digest(z)+'  '+z.name+'\n')
print(len(before),z.stat().st_size,digest(z),flush=True)
import numpy,torch
log=[sys.version,platform.platform(),numpy.__version__,torch.__version__,str(len(before))+' files CRC and SHA256 passed']
for script in ('verify.py',):
    out=subprocess.run([sys.executable,'-B',script],cwd=copy,capture_output=True,text=True,check=True)
    log.append(out.stdout)
assert inventory(copy)==before
write('RESTORE_TEST.txt','\n'.join(log))
print(log[-1])