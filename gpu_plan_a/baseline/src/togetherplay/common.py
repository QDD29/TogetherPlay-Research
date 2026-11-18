from __future__ import annotations
import hashlib, json, os, platform, random, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def dump_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def conv(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=conv), encoding="utf-8")

def read_json(path): return json.loads(Path(path).read_text())

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def seed_everything(seed=17, threads=4):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed); torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)

def environment():
    import torch, scipy, sklearn, pandas
    import resource
    return dict(python=sys.version, platform=platform.platform(), cpu=platform.processor(),
        logical_cpus=os.cpu_count(), torch=torch.__version__, numpy=np.__version__,
        scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pandas.__version__,
        cuda_available=torch.cuda.is_available(), device="cpu", threads=torch.get_num_threads(),
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

def softmax(x,axis=-1):
    v=np.exp(x-np.max(x,axis=axis,keepdims=True));return v/v.sum(axis=axis,keepdims=True)

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
