"""Replay numerical checks in a separate directory; never overwrite the snapshot."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STUDY=HERE.relative_to(ROOT)
AUX=[
    'requirements.txt', 'docs/novelty/compare.py','docs/novelty/comparison.json',
    'studies/environment_bound/calibrate.py','studies/path_exchange/model.py',
    'studies/sigma_zero/physics.py','studies/sigma_zero/estimate.py',
    'studies/sigma_zero/results/geometry.csv','studies/sigma_zero/results/settings.csv',
    'studies/path_prediction/freeze.py','studies/path_prediction/model.py',
    'studies/path_prediction/validate.py','studies/path_prediction/results/locked.json',
    'studies/path_prediction/results/locked.sha256','studies/path_prediction/results/thresholds.csv']


def run(root, script, *flags):
    print("Running",script,*flags,flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    result=subprocess.run([sys.executable,'-X','utf8','-B',str(script),*flags],cwd=root,
                env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                stdout=subprocess.PIPE,encoding='utf-8',check=True)
    print(result.stdout.splitlines()[0] if result.stdout else 'OK',flush=True)
    return result.stdout


def replay():
    with tempfile.TemporaryDirectory(prefix='kernel-replay-') as tmp:
        root=Path(tmp)
        work=root/STUDY
        for name in AUX:
            (root/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,root/name)
        shutil.copytree(HERE,work,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        saved=HERE/'results'
        out=work/'results'
        run(root,'docs/novelty/compare.py')
        run(root,STUDY/'near.py')
        run(root,STUDY/'refit.py','--check')
        phase=json.loads(run(root,STUDY/'phase.py'))
        expected=json.loads((saved/'phase.json').read_text(encoding='utf-8'))
        for a,b in zip(phase['sites'],expected['sites'],strict=True):
            for key in ('L_um','D_um','dp_a','dp_u','three_a','three_u','smeared_rad'):
                if abs(a[key]-b[key])>1e-11:
                    raise ValueError(('phase',key))
        run(root,STUDY/'width_bound.py')
        if (work/'common.py').exists():
            run(root,STUDY/'common.py')
        # The following scripts generate all their own inputs except the baseline
        # code above. Start without saved design, new fits or simulation counts.
        new=['design.json','vibration.csv','search.csv','distance.csv','budget.csv',
             'confirmation.csv','fixed.csv','stress.csv','drift.csv','independent.json',
             'independent_budget.csv','independent_mc.csv','mimic.json','refitted_mc.csv',
             'adaptive.json','adaptive.csv']
        for name in new:
            (out/name).unlink()
        for script in ['design','validate','independent','mimic','adaptive','test_discrimination']:
            run(root,STUDY/(script+'.py'))
        if not all((out/name).stat().st_size for name in new):
            raise ValueError("missing regenerated output")
        for name,cols in [('confirmation.csv','plan truth case N correct wrong undecided'),
              ('drift.csv','plan model sd N correct wrong undecided'),
              ('independent_mc.csv','model case DP G3 undecided'),
              ('refitted_mc.csv','case reject_G3 undecided'),
              ('adaptive.csv','case sigma dc sensor_bias N_test reject_G3 undecided')]:
            def counts(folder):
                with (folder/name).open(encoding='utf-8') as f:
                    return [tuple(row[c] for c in cols.split()) for row in csv.DictReader(f)]
            a,b=counts(saved),counts(out)
            if a!=b:
                raise ValueError(('different seeded counts',name))
            print(name,len(a),"rows match",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='also regenerate and compare numerical results')
    args=parser.parse_args()
    run(ROOT,STUDY/'test_discrimination.py')
    if args.full:
        replay()
    print("All requested checks passed.")
