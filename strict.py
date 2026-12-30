"""Reproduce the conservative speech-screened comparison."""
from btr import data,experiment
import csv,numpy as np,json
from pathlib import Path

def run():
    from corrected import corrected
    rows,v,a,length=corrected()
    labels=list(csv.DictReader(open('data/speech.csv')))
    assert [r['id'] for r in rows]==[r['id'] for r in labels]
    clean=np.array([r['earlier_speech']=='no_detected' for r in labels])
    keep=[r for r,c in zip(rows,clean) if c]
    data.validate(keep,'reply')
    duplicates=len(rows)-len(np.unique(np.concatenate((v,a),axis=2),axis=0))
    assert duplicates==0
    out=Path('results/strict')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):experiment.evaluate(keep,v[clean],a[clean],length,'reply',out)
    for name in ['reply','strict']:
        d=json.loads(Path('results',name,'metrics.json').read_text())
        for m in ['majority','video','audio','av']:
            q=d['metrics'][m]
            print(name,m,q['n'],q['timed'],q['confusion'],*(round(q[k],3) for k in ['accuracy','macro_f1','mae_s']))
if __name__=='__main__':run()
