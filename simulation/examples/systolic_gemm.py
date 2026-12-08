"""Run/export a completely streamed systolic GEMM; no board access."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from cereals import FabricConfig
from cereals.systolic import export_gemm, run_gemm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shape',type=int,nargs=3,metavar=('M','N','K'),default=(16,16,8))
    p.add_argument('--transport',choices=('full','edge'),default='edge')
    p.add_argument('--seed',type=int,default=3009)
    p.add_argument('--mhz',type=float,default=200)
    p.add_argument('--export',type=Path)
    args = p.parse_args()
    m,n,k = args.shape
    rng = np.random.default_rng(args.seed)
    a = rng.integers(-8,9,(m,k),dtype=np.int8)
    b = rng.integers(-8,9,(k,n),dtype=np.int8)
    # Explicit study profile, not a change to deployed_kv260() defaults.
    cfg = replace(FabricConfig.release_20260930(),clock_hz=args.mhz*1e6,issue_register=True)
    result = run_gemm(a,b,transport=args.transport,config=cfg)
    print(json.dumps(result.summary(),indent=2))
    if args.export:
        export_gemm(result,args.export)
        np.save(args.export/'a.npy',a); np.save(args.export/'b.npy',b)
        print(f'Exported {args.export}; no board execution performed.')


if __name__ == '__main__': main()
