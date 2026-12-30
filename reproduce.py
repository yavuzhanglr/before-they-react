"""Verify archived weights or refit all models in a fresh output folder."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference'
TASKS = ('reply','audited','strict')

def run(cwd,*args):
    print('Running', *args, flush=True)
    subprocess.run([sys.executable,'-u',*args], cwd=cwd, check=True)

def compare(dest):
    differences=[]
    for name in ('benchmark','without_disputed',*TASKS):
        expected=json.loads((REF/(name+'.json')).read_text())
        if name in TASKS:
            actual=json.loads((dest/'results'/name/'metrics.json').read_text())
            groups=[(name, expected['metrics'], actual['metrics'])]
        else:
            path=dest/'benchmark.json' if name=='benchmark' else dest/'results/without_disputed.json'
            actual=json.loads(path.read_text())
            groups=[(name+' '+gap,expected[gap],actual[gap]) for gap in expected]
        for label,ref,got in groups:
            print(label,'macro F1:', '  '.join(f"{m} {got[m]['macro_f1']:.3f}" for m in ref))
            for method,target in ref.items():
                new=got[method]
                for key in ('confusion','predictions','n','timed'):
                    if key in target and target[key]!=new[key]:
                        differences.append(f'{label} {method} {key} differs')
                for key in ('macro_f1','accuracy','mae_s'):
                    if target[key] is not None and round(target[key],3)!=round(new[key],3):
                        differences.append(f'{label} {method} {key}: {new[key]} vs {target[key]}')
    if differences:
        raise SystemExit('Differences from archived results:\n'+'\n'.join(differences))
    print('All confusion matrices and three-decimal aggregate scores match the archive.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true',help='Refit all heads and baselines on CPU')
    args=parser.parse_args()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    mode='train' if args.train else 'verify'
    dest=ROOT/'runs'/(mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    print('Output:',dest,flush=True)
    dest.mkdir(parents=True)
    for name in ('btr','data','tests'):
        shutil.copytree(ROOT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__'))
    for f in [*ROOT.glob('*.py'),ROOT/'npc_visual.npy',ROOT/'npc_labels.csv']:
        if f.name!='reproduce.py':
            shutil.copy2(f,dest/f.name)
    if args.train:
        for script in ('reply.py','corrected.py','strict.py','benchmark.py'):
            run(dest,script)
    else:
        for name in ('dialogue','movement'):
            with ZipFile(REF/(name+'.zip')) as z:
                z.extractall(dest)
        for name in TASKS:
            shutil.copyfile(REF/(name+'.json'),dest/'results'/name/'metrics.json')
        shutil.copyfile(REF/'benchmark.json',dest/'benchmark.json')
        shutil.copyfile(REF/'without_disputed.json',dest/'results/without_disputed.json')
        run(dest,'-c','from corrected import corrected; corrected()')
    run(dest,'figures.py')
    run(dest,'-m','unittest','discover','-s','tests','-v')
    if args.train:
        compare(dest)
    else:
        print('Checkpoint verification only. Use --train to refit the models.')
    print('Outputs:',dest/'results')

if __name__=='__main__':
    main()
