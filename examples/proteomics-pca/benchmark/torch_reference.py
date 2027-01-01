"""Independent PyTorch CPU reference; private JSONL output for comparison."""
import json
import struct
import sys
import time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def read_matrix(path):
    with Path(path).open('rb') as f:
        magic,n,p=struct.unpack('<8sQQ',f.read(24))
        if magic!=b'PCAOMICS' or n<2 or p<n or n*p>20_000_000:
            raise ValueError('invalid matrix header')
        raw=f.read()
    if len(raw)!=n*p*8:
        raise ValueError('invalid matrix length')
    return torch.from_numpy(np.frombuffer(raw,dtype='<f8').copy().reshape((n,p),order='F'))

def results(x, floor, gram):
    n,p=x.shape
    eps=torch.finfo(x.dtype).eps
    if not gram:
        u,s,vh=torch.linalg.svd(x,full_matrices=False)
        cutoff=max(eps*max(n,p)*float(s[0]),floor)
        rank=int((s>cutoff).sum())
        return u[:,:rank].contiguous(),s,vh[:rank,:].T.contiguous(),rank,cutoff
    lam,u=torch.linalg.eigh(x@x.T)
    lam,u=lam.flip([0]),u.flip([1])
    eigen_cutoff=max(eps*max(n,p)*max(float(lam[0]),0.),floor**2)
    if bool((lam<-eigen_cutoff).any()):
        raise ValueError('significantly negative Gram eigenvalue')
    rank=int((lam>eigen_cutoff).sum())
    singular=lam.clamp_min(0).sqrt()
    left=u[:,:rank].contiguous()
    right=(x.T@left)/singular[:rank] if rank else torch.empty((p,0),dtype=x.dtype)
    return left,singular,right.contiguous(),rank,eigen_cutoff**.5

def run(path,repeats):
    raw=read_matrix(path)
    if not torch.isfinite(raw).all():raise ValueError('non-finite matrix')
    n,p=raw.shape
    floor=torch.finfo(raw.dtype).eps*max(n,p)*float(torch.linalg.vector_norm(raw))
    d=raw-raw[0,:]; x=d-d.mean(dim=0)
    # Keep column-major input layout; CPU allocation happens before timings.
    x=x.T.contiguous().T
    saved=[results(x,floor,gram) for gram in [False,True]]
    for gram in (False,True):
        start=time.perf_counter()
        while time.perf_counter()-start<2.0: results(x,floor,gram)
    times=[[],[]]
    for i in range(repeats+5):
        for idx in ([0,1] if i%2==0 else [1,0]):
            t=time.perf_counter_ns()
            result=results(x,floor,bool(idx))
            elapsed=(time.perf_counter_ns()-t)/1e6
            if i>=5:times[idx].append(elapsed)
    for idx,(u,s,v,rank,cutoff) in enumerate(saved):
        err=float(torch.linalg.vector_norm((u*s[:rank])@v.T-x)/torch.linalg.vector_norm(x))
        ortho=max(float((u.T@u-torch.eye(rank,dtype=x.dtype)).abs().max()),
                  float((v.T@v-torch.eye(rank,dtype=x.dtype)).abs().max())) if rank else 0.
        print(json.dumps(dict(backend='pytorch',version=torch.__version__,route=['svd','gram'][idx],
             n=n,p=p,rank=rank,cutoff=cutoff,singular=s.tolist(),leading_left_colmajor=u[:,:5].T.contiguous().flatten().tolist(),
             reconstruction=err,orthogonality=ortho,times_ms=times[idx])))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 15)
