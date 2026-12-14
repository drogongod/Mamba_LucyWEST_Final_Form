#!/usr/bin/env python3
"""Mamba3 equivalent of lutgtlm_ingest.py -- same constants/enc/bytes_to_text convention (true
byte-level, V=256), load_or_init/save adapted for Mamba3BrickCluster instead of BrickCluster."""
import os
from collections import defaultdict
import numpy as np

from mamba3_brick_cluster import Mamba3BrickCluster

ARCH = "native5-siso-local-v1"
D_BRICK = 64          # d_model for each Mamba3QuinaryBrickLM
STATE = os.path.join(os.path.dirname(__file__), "data", "checkpoints", "native5_mind.npz")
V = 256
BATCH_SIZE = 128
ITOS = {i: chr(i) for i in range(256)}
enc = lambda s: list(s.encode("utf-8"))


def _line_batches(ln):
    ids = enc(ln)
    if len(ids) < 3:
        return []
    buckets = defaultdict(list)
    for i in range(0, len(ids), 120):
        w = ids[i:i + 121]
        if len(w) >= 3:
            buckets[len(w)].append(w)
    batches = []
    for wlen, windows in buckets.items():
        for i in range(0, len(windows), BATCH_SIZE):
            batches.append(windows[i:i + BATCH_SIZE])
    return batches


def bytes_to_text(s: str) -> str:
    return bytes(ord(c) for c in s).decode("utf-8", errors="replace")


def load_or_init(path=None):
    path=path or STATE
    if not os.path.exists(path):return Mamba3BrickCluster(V,D_BRICK,seed=5),0,0
    with np.load(path,allow_pickle=False) as z:
        if str(z.get('ARCH',''))!=ARCH:raise ValueError('Wrong checkpoint. Original STE state is not native Base 5.')
        return Mamba3BrickCluster.load_state(z),int(z['seen']),int(z['ingests'])

def save(cluster,seen,ingests,path=None):
    import tempfile
    path=os.path.abspath(path or STATE)
    folder=os.path.dirname(path)
    os.makedirs(folder,exist_ok=True)
    if os.path.exists(path):
        with np.load(path,allow_pickle=False) as old:
            if str(old.get('ARCH',''))!=ARCH:raise ValueError('Refusing to replace unrelated state')
    tmp=tempfile.NamedTemporaryFile(dir=folder,delete=False)
    try:
        with tmp:
            np.savez_compressed(tmp,ARCH=ARCH,seen=seen,ingests=ingests,**cluster.export_state())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,path)
    finally:
        if os.path.exists(tmp.name):os.unlink(tmp.name)
