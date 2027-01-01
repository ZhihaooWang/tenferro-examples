"""Run private cross-runtime comparisons, printing only aggregate metrics.

All backends are executed sequentially on one selected CPU. Five warmup runs
per route are excluded. Each backend alternates route order. Timings include
decomposition and retained loading-vector recovery/selection; not I/O,
centering, correctness checks or logging.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np

def records(command,env):
    result=subprocess.run(command,env=env,text=True,check=True,capture_output=True)
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',required=True)
    p.add_argument('--tenferro',required=True)
    p.add_argument('--julia',required=True)
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--repeats',type=int,default=15)
    p.add_argument('--cpu',type=int,default=None)
    a=p.parse_args()
    if a.repeats<1:raise ValueError('repeats must be positive')
    if a.cpu is not None:
        os.sched_setaffinity(0,{a.cpu})
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',JULIA_NUM_THREADS='1')
    scripts=Path(__file__).resolve().parent
    args=[str(Path(a.matrix).resolve()),str(a.repeats)]
    rows=records([a.tenferro,'--matrix',*args],env)+records([a.python,str(scripts/'torch_reference.py'),*args],env)+records([a.julia,'--startup-file=no',str(scripts/'julia_reference.jl'),*args],env)
    if len(rows)!=6:raise RuntimeError('expected six backend/route reports')
    ref=next(r for r in rows if (r['backend'],r['route'])==('pytorch','svd'))
    s0=np.array(ref['singular'])
    # Leading subspace compare only where there is a real spectral gap.
    n=ref['n'];k=min(5,ref['rank'])
    if k==0 or (k<len(s0) and s0[k-1]-s0[k] < 1e-8*s0[0]):
        raise RuntimeError('top-k subspace not identifiable at this cutoff')
    u0=np.array(ref['leading_left_colmajor']).reshape((n,k),order='F')
    print(json.dumps({'matrix_sha256':hashlib.sha256(Path(a.matrix).read_bytes()).hexdigest(),
        'host':platform.machine()+' '+platform.system(),'affinity':sorted(os.sched_getaffinity(0)),
        'samples':n,'features':ref['p'],'repeats':a.repeats,
        'reference':'PyTorch economy SVD','top5_variance_fraction':float(np.sum(s0[:k]**2)/np.sum(s0**2))}))
    for r in rows:
        if (r['n'],r['p'])!=(n,ref['p']) or r['rank']!=ref['rank']:
            raise RuntimeError('unexpected rank or shape discrepancy')
        s=np.array(r['singular']);u=np.array(r['leading_left_colmajor']).reshape((n,k),order='F')
        err=np.linalg.norm(s*s-s0*s0)/np.linalg.norm(s0*s0)
        projector=np.linalg.norm(u@u.T-u0@u0.T)/np.linalg.norm(u0@u0.T)
        timings=np.array(r['times_ms'])
        if len(timings)!=a.repeats or not np.isfinite(timings).all():
            raise RuntimeError('invalid timing output')
        if not all(np.isfinite(v) and v<1e-9 for v in [err,projector,r['reconstruction'],r['orthogonality']]):
            raise RuntimeError(f"numerical check failed for {r['backend']} {r['route']}")
        # All individual timing samples are safe aggregate numerical results,
        # never sample-level abundances, loadings, or singular spectra.
        print(json.dumps({key:r[key] for key in ['backend','route','rank','reconstruction','orthogonality'] }|
          {'version':r.get('version','workspace lockfile'),'squared_spectrum_relative_error':float(err),
           'top5_projector_relative_error':float(projector),'median_ms':float(np.median(timings)),
           'p10_ms':float(np.quantile(timings,.1)),'p90_ms':float(np.quantile(timings,.9)),
           'paired_times_ms':timings.tolist()}))
    for backend in ("tenferro","pytorch","julia"):
        svd=next(r for r in rows if r["backend"]==backend and r["route"]=="svd")
        gram=next(r for r in rows if r["backend"]==backend and r["route"]=="gram")
        ratios=np.array(svd["times_ms"])/np.array(gram["times_ms"])
        print(json.dumps({"backend":backend,"paired_svd_over_gram_median":float(np.median(ratios)),
            "paired_ratio_p10":float(np.quantile(ratios,.1)),"paired_ratio_p90":float(np.quantile(ratios,.9))}))
if __name__=='__main__':main()
